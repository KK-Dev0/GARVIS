"""Comprehensive Phase 4 FastAPI backend, security, webhook, SSRF, audit & fallback tests."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from triage.api.app import create_app
from triage.config import PROJECT_ROOT, AppSettings
from triage.models.inference import FALLBACK_BANNER, TriageInferenceEngine
from triage.security.errors import DryRunViolationError
from triage.security.webhook import compute_github_signature


@pytest.fixture(scope="module")
def shared_engine() -> TriageInferenceEngine:
    """Load the real C5-verified Phase 3 inference engine once per module for fast API tests."""
    return TriageInferenceEngine.from_manifest(
        manifest_path=PROJECT_ROOT / "results" / "manifest.json",
        base_dir=PROJECT_ROOT,
    )


def _make_client(
    tmp_path: Path,
    engine: TriageInferenceEngine,
    *,
    webhook_secret: str = "",
    rate_limit_requests: int = 200,
    github_transport: httpx.BaseTransport | None = None,
) -> TestClient:
    effective_secret = webhook_secret or ("hmac-key-" + "test")
    settings = AppSettings(
        triage_env="test",
        triage_dry_run=True,
        triage_db_path=tmp_path / "api_test.db",
        github_webhook_secret=effective_secret,
    )
    app = create_app(
        settings=settings,
        db_path=tmp_path / "api_test.db",
        inference_engine=engine,
        rate_limit_requests=rate_limit_requests,
        github_transport=github_transport,
    )
    return TestClient(app)


@pytest.mark.api
def test_dry_run_fail_closed_at_app_startup(
    tmp_path: Path, shared_engine: TriageInferenceEngine
) -> None:
    bad_settings = AppSettings(
        triage_env="test",
        triage_dry_run=False,
        triage_db_path=tmp_path / "bad.db",
    )
    with pytest.raises(DryRunViolationError):
        create_app(settings=bad_settings, inference_engine=shared_engine)


@pytest.mark.api
def test_health_metrics_csp_headers_and_wal(
    tmp_path: Path, shared_engine: TriageInferenceEngine
) -> None:
    client = _make_client(tmp_path, shared_engine)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "default-src 'self'" in resp.headers["content-security-policy"]
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["x-content-type-options"] == "nosniff"
    data = resp.json()
    assert data["dry_run_enforced"] is True
    assert data["zero_llm_verified"] is True
    assert data["database"]["journal_mode"] == "wal"
    assert data["database"]["foreign_keys"] == 1
    assert data["manifest"]["verified"] is True
    assert data["engine"]["fallback_active"] is False

    m_resp = client.get("/api/v1/metrics")
    assert m_resp.status_code == 200
    assert m_resp.json()["runtime"]["total_issues"] == 0


@pytest.mark.api
def test_triage_pii_scrub_xss_duplicate_detection_and_413_limit(
    tmp_path: Path, shared_engine: TriageInferenceEngine
) -> None:
    client = _make_client(tmp_path, shared_engine)

    # 1. Oversized payload rejected with RFC 7807 HTTP 413
    too_big = client.post(
        "/api/v1/triage",
        json={
            "repo_full_name": "garvis-demo/core",
            "title": "A" * 305,
            "body": "Valid body",
        },
    )
    assert too_big.status_code == 413
    assert too_big.headers["content-type"].startswith("application/problem+json")

    # 2. First issue with XSS + secret token -> scrubbed & sanitized before DB persistence
    r1 = client.post(
        "/api/v1/triage",
        json={
            "repo_full_name": "garvis-demo/core",
            "title": "Segfault crash loading safetensors shard on Linux v2.4.1",
            "body": (
                "<script>alert(1)</script> Token ghp_1234567890abcdefghij1234567890abcd leaked.\n"
                "Traceback (most recent call last):\n  File 'loader.py', line 42\n"
                "RuntimeError: Segmentation fault"
            ),
            "issue_number": 10,
        },
    )
    assert r1.status_code == 200
    iss1 = r1.json()["issue"]
    assert "ghp_1234567890" not in iss1["body_sanitized"]
    assert "<script>" not in iss1["body_html_safe"].lower()
    assert iss1["pii_redaction_count"] >= 1
    assert iss1["prediction"]["primary_class"] in {"bug", "feature", "documentation", "question"}

    # 3. Near-duplicate second issue in same repo -> surfaces first issue in duplicates (> 0.82)
    r2 = client.post(
        "/api/v1/triage",
        json={
            "repo_full_name": "garvis-demo/core",
            "title": "Segfault crash loading safetensors shard on Linux v2.4.1",
            "body": (
                "Traceback (most recent call last):\n  File 'loader.py', line 42\n"
                "RuntimeError: Segmentation fault when mapping shard"
            ),
            "issue_number": 11,
        },
    )
    assert r2.status_code == 200
    dups = r2.json()["issue"]["prediction"]["duplicates"]
    assert len(dups) >= 1
    assert dups[0]["similarity"] > 0.82

    # 4. On-demand linear explanation works cleanly
    exp = client.post(f"/api/v1/issues/{iss1['id']}/explain", json={"mode": "linear"})
    assert exp.status_code == 200
    assert exp.json()["method"] == "tfidf_linear"


@pytest.mark.api
@pytest.mark.adversarial
def test_webhook_hmac_verification_and_persistent_replay_protection(
    tmp_path: Path, shared_engine: TriageInferenceEngine
) -> None:
    secret = "super-secret-hmac-key"
    client = _make_client(tmp_path, shared_engine, webhook_secret=secret)

    payload = {
        "action": "opened",
        "repository": {"full_name": "garvis-demo/webhooks"},
        "issue": {
            "number": 77,
            "title": "Crash on empty config file in v1.0.2",
            "body": "Steps to reproduce:\n1. Pass empty YAML.\nRuntimeError: crash",
            "created_at": "2026-06-01T12:00:00Z",
        },
    }
    raw = json.dumps(payload).encode("utf-8")
    delivery_id = str(uuid.uuid4())
    valid_sig = compute_github_signature(secret, raw)

    # Missing signature -> 401
    r_no_sig = client.post(
        "/webhooks/github",
        content=raw,
        headers={"X-GitHub-Delivery": delivery_id, "X-GitHub-Event": "issues"},
    )
    assert r_no_sig.status_code == 401

    # Bad signature -> 401
    r_bad_sig = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "X-Hub-Signature-256": "sha256=" + ("0" * 64),
            "X-GitHub-Delivery": delivery_id,
            "X-GitHub-Event": "issues",
        },
    )
    assert r_bad_sig.status_code == 401

    # Malformed delivery UUID -> 400
    r_bad_uuid = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "X-Hub-Signature-256": valid_sig,
            "X-GitHub-Delivery": "not-a-uuid",
            "X-GitHub-Event": "issues",
        },
    )
    assert r_bad_uuid.status_code == 400

    # Valid signed delivery -> 200 triaged
    r_ok = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "X-Hub-Signature-256": valid_sig,
            "X-GitHub-Delivery": delivery_id,
            "X-GitHub-Event": "issues",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "triaged"
    assert r_ok.json()["dry_run_enforced"] is True

    # Replay exact same delivery UUID -> 409 Conflict!
    r_replay = client.post(
        "/webhooks/github",
        content=raw,
        headers={
            "X-Hub-Signature-256": valid_sig,
            "X-GitHub-Delivery": delivery_id,
            "X-GitHub-Event": "issues",
        },
    )
    assert r_replay.status_code == 409


@pytest.mark.api
@pytest.mark.adversarial
def test_ssrf_blocked_and_read_only_github_import_excludes_prs(
    tmp_path: Path, shared_engine: TriageInferenceEngine
) -> None:
    def _mock_github(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.host == "api.github.com"
        return httpx.Response(
            200,
            json=[
                {
                    "number": 1,
                    "title": "Documentation typo in README install command",
                    "body": "The install guide has a typo in the pip flag.",
                    "created_at": "2026-05-15T10:00:00Z",
                },
                {
                    "number": 2,
                    "title": "PR: fix typo",
                    "body": "Pull request must be skipped.",
                    "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/2"},
                },
            ],
        )

    client = _make_client(
        tmp_path,
        shared_engine,
        github_transport=httpx.MockTransport(_mock_github),
    )

    # SSRF attempts rejected with 422
    for bad_repo in (
        "http://169.254.169.254/latest",
        "../etc/passwd",
        "owner/repo?evil=1",
    ):
        r_bad = client.post("/api/v1/import/github", json={"repo_full_name": bad_repo})
        assert r_bad.status_code == 422

    r_ok = client.post("/api/v1/import/github", json={"repo_full_name": "octocat/hello-world"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["imported_new"] == 1
    assert body["skipped_pull_requests"] == 1
    assert body["dry_run_enforced"] is True


@pytest.mark.api
def test_human_review_override_audit_queue_export_sandbox_and_rate_limit(
    tmp_path: Path, shared_engine: TriageInferenceEngine
) -> None:
    client = _make_client(tmp_path, shared_engine)

    # Sandbox adversarial probe (keyword stuffed P0 -> capped)
    sb = client.post("/api/v1/sandbox/run", json={"scenario": "keyword_stuffed_p0"})
    assert sb.status_code == 200
    iss_id = sb.json()["issue"]["id"]
    assert sb.json()["issue"]["keyword_stuffing_flagged"] is True
    assert sb.json()["issue"]["prediction"]["priority_level"] != "P0"

    # Human override -> appends audit record and updates review_status
    fb = client.post(
        "/api/v1/feedback",
        json={
            "issue_id": iss_id,
            "action": "override_both",
            "new_class": "bug",
            "new_priority": "P3",
            "reviewer_note": "Cosmetic 2px alignment issue; downgraded after review.",
        },
    )
    assert fb.status_code == 200
    assert fb.json()["issue"]["review_status"] == "overridden"
    assert fb.json()["issue"]["effective_priority"] == "P3"

    audit = client.get("/api/v1/audit")
    assert audit.status_code == 200
    assert audit.json()["total"] == 1

    # Batch upload (.jsonl) + CSV export formula-injection neutralization
    jsonl_payload = (
        json.dumps(
            {
                "repo_full_name": "garvis-demo/upload",
                "title": "=CMD|' /C calc'!A0 formula injection title",
                "body": "Normal bug description with formula prefix in title.",
            }
        )
        + "\n"
    ).encode("utf-8")
    up = client.post(
        "/api/v1/batch/upload",
        files={"file": ("issues.jsonl", jsonl_payload, "application/jsonl")},
    )
    assert up.status_code == 200
    assert up.json()["processed"] == 1

    csv_resp = client.get("/api/v1/queue/export?format=csv")
    assert csv_resp.status_code == 200
    assert "'=CMD|" in csv_resp.text  # Formula injection neutralized!

    # Repositories summary & offline demo import (first load + idempotent repeat)
    demo1 = client.post("/api/v1/import/demo")
    assert demo1.status_code == 200
    assert demo1.json()["loaded_new"] == 20
    demo2 = client.post("/api/v1/import/demo")
    assert demo2.status_code == 200
    assert demo2.json()["skipped_existing"] == 20

    repos = client.get("/api/v1/repositories")
    assert repos.status_code == 200
    assert repos.json()["count"] >= 2

    # Rate limit enforcement (HTTP 429)
    tight_client = _make_client(tmp_path / "rl", shared_engine, rate_limit_requests=2)
    assert (
        tight_client.post(
            "/api/v1/sandbox/run", json={"scenario": "ambiguous_two_word"}
        ).status_code
        == 200
    )
    assert (
        tight_client.post(
            "/api/v1/sandbox/run", json={"scenario": "ambiguous_two_word"}
        ).status_code
        == 200
    )
    r429 = tight_client.post("/api/v1/sandbox/run", json={"scenario": "ambiguous_two_word"})
    assert r429.status_code == 429
    assert r429.headers["content-type"].startswith("application/problem+json")


@pytest.mark.api
def test_api_fallback_banner_when_onnx_unavailable(tmp_path: Path) -> None:
    fallback_eng = TriageInferenceEngine.from_manifest(
        manifest_path=PROJECT_ROOT / "results" / "manifest.json",
        base_dir=PROJECT_ROOT,
        force_fallback=True,
    )
    client = _make_client(tmp_path, fallback_eng)
    h = client.get("/health").json()
    assert h["engine"]["fallback_active"] is True
    assert h["engine"]["status_banner"] == FALLBACK_BANNER
