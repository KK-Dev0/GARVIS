"""Phase 5 server-rendered Atelier Tactical Console UI, HTMX, XSS & WCAG landmark tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from triage.api.app import create_app
from triage.config import PROJECT_ROOT, AppSettings
from triage.models.inference import TriageInferenceEngine


@pytest.fixture(scope="module")
def shared_engine() -> TriageInferenceEngine:
    return TriageInferenceEngine.from_manifest(
        manifest_path=PROJECT_ROOT / "results" / "manifest.json",
        base_dir=PROJECT_ROOT,
    )


def _ui_client(tmp_path: Path, engine: TriageInferenceEngine) -> TestClient:
    settings = AppSettings(
        triage_env="test",
        triage_dry_run=True,
        triage_db_path=tmp_path / "ui_test.db",
    )
    app = create_app(
        settings=settings,
        db_path=tmp_path / "ui_test.db",
        inference_engine=engine,
    )
    return TestClient(app)


@pytest.mark.api
def test_all_five_atelier_views_render_with_strict_csp_and_semantic_landmarks(
    tmp_path: Path, shared_engine: TriageInferenceEngine
) -> None:
    client = _ui_client(tmp_path, shared_engine)

    # Static assets served cleanly
    for asset in (
        "/static/tokens.css",
        "/static/app.css",
        "/static/shortcuts.js",
        "/static/vendor/htmx.min.js",
        "/static/vendor/alpine-csp.min.js",
    ):
        r = client.get(asset)
        assert r.status_code == 200, f"Missing static asset {asset}"

    # All primary console views pass semantic landmark + CSP + zero inline-script checks
    for route in ("/", "/queue", "/import", "/eval", "/about"):
        resp = client.get(route)
        assert resp.status_code == 200
        assert "default-src 'self'" in resp.headers["content-security-policy"]
        html = resp.text
        assert 'class="skip-link"' in html
        assert "<header" in html
        assert "<nav" in html
        assert '<main id="main-content"' in html
        assert "MODE: DRY-RUN (SAFE)" in html
        # Zero inline <script> blocks (strict CSP compliance)
        assert "<script>" not in html.lower()

    # Evaluation vault shows real verified numbers from results/
    eval_html = client.get("/eval").text
    assert "M4_OOF_Stacker_M1_M2" in eval_html
    assert "91.85" in eval_html or "91.9%" in eval_html
    assert "WAIVED_BY_PROJECT_OWNER_INSTRUCTION" in eval_html

    # About page shows live verified C5 manifest entries
    about_html = client.get("/about").text
    assert "bge_small_int8_onnx" in about_html
    assert "ZERO PICKLE/JOBLIB" in about_html


@pytest.mark.api
def test_htmx_queue_demo_load_detail_xss_explain_and_override_flow(
    tmp_path: Path, shared_engine: TriageInferenceEngine
) -> None:
    client = _ui_client(tmp_path, shared_engine)

    # Empty state renders clean 1-click offline demo CTA
    r_empty = client.get("/")
    assert "Load 20 Offline Demo Issues" in r_empty.text

    # HTMX demo load returns populated semantic table rows
    r_demo = client.post("/ui/actions/load-demo")
    assert r_demo.status_code == 200
    assert "garvis-demo/core-engine" in r_demo.text
    assert 'scope="col"' in r_demo.text

    # HTMX filtered partial works cleanly
    r_filt = client.get("/ui/partials/queue-rows?status_filter=security_flagged")
    assert r_filt.status_code == 200

    # Adversarial XSS sandbox via UI form -> sanitized HTML has zero <script> / onerror
    r_xss = client.post("/ui/sandbox/run", data={"scenario": "xss_markdown_attack"})
    assert r_xss.status_code == 200
    assert "Sandbox &#39;xss_markdown_attack&#39; Executed Safely" in r_xss.text

    # Inspect latest issue detail + HTMX phrase explain + maintainer override form
    q = client.get("/api/v1/queue?repo=garvis-demo/adversarial-sandbox").json()
    iss_id = q["items"][0]["id"]
    r_det = client.get(f"/issues/{iss_id}")
    assert r_det.status_code == 200
    low_html = r_det.text.lower()
    assert "<script>" not in low_html
    md_slice = low_html.split('class="markdown-body"', 1)[1].split("</section>", 1)[0]
    assert "<script" not in md_slice
    assert "<img" not in md_slice
    assert "<iframe" not in md_slice
    assert 'href="javascript:' not in md_slice
    assert "<strong>bold</strong>" in r_det.text

    r_exp = client.post(f"/ui/partials/explain/{iss_id}?mode=linear")
    assert r_exp.status_code == 200
    assert "tfidf_linear" in r_exp.text

    r_fb = client.post(
        f"/ui/issues/{iss_id}/feedback",
        data={
            "action": "override_priority",
            "new_priority": "P2",
            "reviewer_note": "Verified XSS neutralized cleanly.",
        },
        follow_redirects=False,
    )
    assert r_fb.status_code == 303
    assert r_fb.headers["location"] == f"/issues/{iss_id}"

    r_det_after = client.get(f"/issues/{iss_id}")
    assert "Verified XSS neutralized cleanly." in r_det_after.text
