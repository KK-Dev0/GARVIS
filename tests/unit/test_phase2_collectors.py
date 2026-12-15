"""Unit tests for S1 OpenGitHub Parquet auditor/cleaner and S2 GraphQL v4 collector."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from triage.collect import (
    FORBIDDEN_POST_CREATION_COLUMNS,
    ISSUES_GRAPHQL_QUERY,
    CollectorAuthDisabledError,
    CollectorRateLimitPauseError,
    GitHubGraphQLCollector,
    audit_and_clean_s1,
    build_default_s2_collector,
    download_s1_issues_parquet,
    load_checkpoint,
    map_labels_strict,
)
from triage.config import AppSettings, load_all_configs
from triage.security import is_read_only_graphql_query

pytestmark = pytest.mark.unit


def _make_sample_s1_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("number", pa.int32()),
            ("node_id", pa.string()),
            ("is_pull_request", pa.bool_()),
            ("title", pa.string()),
            ("body", pa.string()),
            ("state", pa.string()),
            ("state_reason", pa.string()),
            ("author", pa.string()),
            ("created_at", pa.timestamp("us", tz="UTC")),
            ("updated_at", pa.timestamp("us", tz="UTC")),
            ("closed_at", pa.timestamp("us", tz="UTC")),
            ("labels", pa.string()),
            ("assignees", pa.string()),
            ("milestone_title", pa.string()),
            ("milestone_number", pa.int32()),
            ("reactions", pa.string()),
            ("comment_count", pa.int32()),
            ("locked", pa.bool_()),
            ("lock_reason", pa.string()),
        ]
    )
    cols: dict[str, list[object]] = {f.name: [] for f in schema}
    for row in rows:
        for f in schema:
            cols[f.name].append(row.get(f.name))
    pq.write_table(pa.Table.from_pydict(cols, schema=schema), path)


def test_s1_strict_label_mapping_enforces_approved_scenario4_taxonomy() -> None:
    label_map = load_all_configs().label_map
    assert label_map.precedence == ["bug", "documentation", "feature", "question"]

    # Baseline canonical aliases
    assert map_labels_strict(["bug"], label_map) == ("bug", ["bug"])
    assert map_labels_strict(["Enhancement"], label_map) == ("feature", ["feature"])
    assert map_labels_strict(["docs"], label_map) == ("documentation", ["documentation"])
    assert map_labels_strict(["question"], label_map) == ("question", ["question"])
    assert map_labels_strict(["support"], label_map) == ("question", ["question"])
    assert map_labels_strict(["usage"], label_map) == ("question", ["question"])

    # Precedence order: bug > documentation > feature > question
    assert map_labels_strict(["enhancement", "bug"], label_map) == ("bug", ["bug", "feature"])
    assert map_labels_strict(["type-feature", "docs"], label_map) == (
        "documentation",
        ["documentation", "feature"],
    )
    assert map_labels_strict(["docs", "type-bug"], label_map) == ("bug", ["bug", "documentation"])

    # All 19 approved Tier A1 portable aliases must map deterministically (case-insensitive)
    expected_tier_a1 = {
        # bug (8)
        "type-bug": "bug",
        "C-bug": "bug",
        "c-bug": "bug",
        "type/bug": "bug",
        "type-crash": "bug",
        "BugReport": "bug",
        "type/regression": "bug",
        "crash report": "bug",
        "class:bug": "bug",
        # feature (8)
        "type-feature": "feature",
        "kind/enhancement": "feature",
        "FeatureRequest": "feature",
        "C-feature-request": "feature",
        "type/feature-request": "feature",
        "Type: Feature Request": "feature",
        "new feature": "feature",
        "class:feature": "feature",
        # question (3)
        "type/question": "question",
        "kind/question": "question",
        "class:question": "question",
    }
    for raw_alias, canonical in expected_tier_a1.items():
        assert map_labels_strict([raw_alias], label_map) == (canonical, [canonical])

    # `help wanted` MUST NOT map to question (removed under approved Scenario 4)
    assert map_labels_strict(["help wanted"], label_map) == (None, [])
    assert map_labels_strict(["Help Wanted"], label_map) == (None, [])

    # Excluded Tier A2 (3), Tier B (ambiguous), and Tier C (rejected) labels MUST stay unmapped
    excluded_labels = [
        # Tier A2 (3)
        ":lady_beetle:  bug",
        ":sparkles: feature request",
        "function request",
        # Tier B representative sample (component, workflow, chore, mixed support/discussion)
        "kind/support",
        "module: docs",
        "area/documentation",
        "area/docs",
        "comp-documentation",
        "A-docs",
        "document not written",
        "type: enhancement",
        "type/enhancement",
        "type/feature",
        "type/new-feature",
        "C-enhancement",
        "Proposal",
        "Suggestion",
        "Experience Enhancement",
        "module: crash",
        "module: regression",
        "unexpected behaviour",
        "potential bug",
        "I-ICE",
        "I-crash",
        "I-unsound",
        "kind/flake",
        "kind/failing-test",
        "Type: Discussion",
        "C-discussion",
        # Tier C (9)
        "needs documentation",
        "T-rustdoc",
        "sig/docs",
        "type: documentation",
        "type-documentation",
        "type/documentation",
        "question-answered",
        "closed: question",
        "Resolution: Support Redirect",
    ]
    assert map_labels_strict(excluded_labels, label_map) == (None, [])


def test_s1_audit_filters_prs_bots_strips_post_creation_and_scrubs_secrets(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    old = now - timedelta(days=90)

    _make_sample_s1_parquet(
        raw_dir / "data" / "issues" / "org" / "repo1" / "0.parquet",
        [
            # Valid bug (with PII/secret + bidi)
            {
                "number": 1,
                "node_id": "I_1",
                "is_pull_request": False,
                "title": "Crash on\u202e startup",
                "body": "Token ghp_1234567890abcdefghij1234567890abcd fails on 10.0.0.1",
                "state": "closed",
                "author": "alice",
                "created_at": now,
                "updated_at": now,
                "closed_at": now,
                "labels": json.dumps(["bug"]),
                "reactions": '{"+1": 10}',
                "comment_count": 42,
                "locked": False,
            },
            # Pull request -> MUST be dropped
            {
                "number": 2,
                "node_id": "PR_2",
                "is_pull_request": True,
                "title": "Fix bug in parser",
                "body": "This is a pull request body with many words.",
                "state": "closed",
                "author": "bob",
                "created_at": now,
                "labels": json.dumps(["bug"]),
                "comment_count": 3,
                "locked": False,
            },
            # Bot issue -> MUST be dropped
            {
                "number": 3,
                "node_id": "I_3",
                "is_pull_request": False,
                "title": "Bump dependency version",
                "body": "Automated dependency update by dependabot bot.",
                "state": "open",
                "author": "dependabot[bot]",
                "created_at": now,
                "labels": json.dumps(["bug"]),
                "comment_count": 0,
                "locked": False,
            },
            # Valid older documentation issue
            {
                "number": 4,
                "node_id": "I_4",
                "is_pull_request": False,
                "title": "Typo in installation guide",
                "body": "The installation guide has a broken command flag example.",
                "state": "open",
                "author": "carol",
                "created_at": old,
                "labels": json.dumps(["docs"]),
                "comment_count": 1,
                "locked": False,
            },
            # Unmapped label -> MUST be dropped and counted
            {
                "number": 5,
                "node_id": "I_5",
                "is_pull_request": False,
                "title": "Custom repo label issue",
                "body": "Body with sufficient words for testing unmapped labels.",
                "state": "open",
                "author": "dave",
                "created_at": now,
                "labels": json.dumps(["module: docs", "help wanted"]),
                "comment_count": 0,
                "locked": False,
            },
        ],
    )

    cleaned_path = tmp_path / "processed" / "s1_cleaned.parquet"
    report_path = tmp_path / "processed" / "s1_audit.json"
    report = audit_and_clean_s1(
        raw_dir,
        cleaned_parquet_path=cleaned_path,
        audit_report_path=report_path,
    )

    assert report["funnel"]["total_raw_rows"] == 5
    assert report["funnel"]["dropped_pull_requests"] == 1
    assert report["funnel"]["dropped_bots"] == 1
    assert report["funnel"]["dropped_unmapped_labels"] == 1
    assert report["funnel"]["cleaned_mapped_issues"] == 2
    assert report["overall_class_distribution"]["bug"]["count"] == 1
    assert report["overall_class_distribution"]["documentation"]["count"] == 1
    assert report["temporal_coverage"]["issues_in_last_60d"] == 1
    assert report["forbidden_post_creation_columns_present"] == []

    # Verify written Parquet schema contains ZERO forbidden t>0 columns and ZERO raw secrets
    tbl = pq.read_table(cleaned_path)
    assert not (set(tbl.schema.names) & FORBIDDEN_POST_CREATION_COLUMNS)
    rows = tbl.to_pylist()
    assert len(rows) == 2
    bug_row = [r for r in rows if r["issue_number"] == 1][0]
    assert "ghp_" not in bug_row["body_sanitized"]
    assert "10.0.0.1" not in bug_row["body_sanitized"]
    assert "\u202e" not in bug_row["title_sanitized"]
    assert bug_row["pii_redaction_count"] == 2
    assert bug_row["had_bidi_or_zw"] is True


def test_s1_downloader_verifies_sha256_and_rejects_tampering(tmp_path: Path) -> None:
    payload = b"mock-parquet-bytes-123456"
    good_sha = hashlib.sha256(payload).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/api/datasets/open-index/open-github-issues"):
            return httpx.Response(200, json={"sha": "abc123commit"})
        if "tree/main/data/issues" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "type": "file",
                        "path": "data/issues/org/repo/0.parquet",
                        "size": len(payload),
                        "lfs": {"oid": good_sha, "size": len(payload)},
                    }
                ],
            )
        if request.url.path.endswith("0.parquet"):
            return httpx.Response(200, content=payload)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        prov = download_s1_issues_parquet(tmp_path / "raw", client=client)
        assert prov["file_count"] == 1
        assert prov["files"][0]["sha256"] == good_sha
        assert prov["files"][0]["sha256_verified"] is True

    # Tampered response bytes must fail SHA-256 verification and leave no corrupt file
    def bad_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("0.parquet"):
            return httpx.Response(200, content=b"tampered-parquet-bytes-99")
        return handler(request)

    with (
        httpx.Client(transport=httpx.MockTransport(bad_handler)) as client,
        pytest.raises(ValueError, match="SHA-256 mismatch"),
    ):
        download_s1_issues_parquet(tmp_path / "raw_bad", client=client)
    assert not (tmp_path / "raw_bad" / "data" / "issues" / "org" / "repo" / "0.parquet").exists()


def test_s2_graphql_collector_query_is_strictly_read_only_and_disabled_by_default(
    tmp_path: Path,
) -> None:
    # C7 invariant: S2 GraphQL query must pass read-only query check
    assert is_read_only_graphql_query(ISSUES_GRAPHQL_QUERY) is True
    for forbidden_field in ("comments", "reactions", "closedAt", "authorAssociation"):
        assert forbidden_field not in ISSUES_GRAPHQL_QUERY

    # Default collector keeps authenticated collection DISABLED
    default_collector = build_default_s2_collector(
        AppSettings(_env_file=None, github_token="fake-token-unused")
    )
    with pytest.raises(CollectorAuthDisabledError, match="disabled by default"):
        default_collector.collect_repository("tiangolo/fastapi")

    # Even if enabled, empty token fails closed without requesting or assuming a token
    no_token_collector = GitHubGraphQLCollector(
        checkpoint_dir=tmp_path / "cp",
        output_dir=tmp_path / "out",
        token="",
        allow_authenticated_collection=True,
    )
    with pytest.raises(CollectorAuthDisabledError, match="GITHUB_TOKEN is unset"):
        no_token_collector.collect_repository("tiangolo/fastapi")


def test_s2_graphql_collector_checkpoint_resume_filtering_and_rate_limit(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        cursor = body["variables"]["cursor"]
        calls.append({"cursor": cursor})
        if cursor is None:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "rateLimit": {
                            "remaining": 50,
                            "cost": 1,
                            "resetAt": "2026-12-16T00:00:00Z",
                        },
                        "repository": {
                            "issues": {
                                "pageInfo": {"hasNextPage": True, "endCursor": "CUR_1"},
                                "nodes": [
                                    {
                                        "__typename": "Issue",
                                        "databaseId": 101,
                                        "number": 10,
                                        "title": "Real bug report",
                                        "body": "Fails with traceback on startup",
                                        "createdAt": "2026-05-20T10:00:00Z",
                                        "author": {"login": "alice"},
                                        "labels": {"nodes": [{"name": "bug"}]},
                                    },
                                    {
                                        "__typename": "PullRequest",
                                        "databaseId": 102,
                                        "number": 11,
                                        "title": "PR leaked node",
                                        "body": "Should be skipped",
                                        "createdAt": "2026-05-20T10:00:00Z",
                                        "author": {"login": "bob"},
                                        "labels": {"nodes": [{"name": "bug"}]},
                                    },
                                    {
                                        "__typename": "Issue",
                                        "databaseId": 103,
                                        "number": 12,
                                        "title": "Bot noise",
                                        "body": "Automated check",
                                        "createdAt": "2026-05-20T10:00:00Z",
                                        "author": {"login": "renovate[bot]"},
                                        "labels": {"nodes": [{"name": "bug"}]},
                                    },
                                ],
                            }
                        },
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "rateLimit": {"remaining": 4900, "cost": 1, "resetAt": "2026-12-16T01:00:00Z"},
                    "repository": {
                        "issues": {
                            "pageInfo": {"hasNextPage": False, "endCursor": "CUR_2"},
                            "nodes": [
                                {
                                    "__typename": "Issue",
                                    "databaseId": 104,
                                    "number": 13,
                                    "title": "Second page issue",
                                    "body": "Resumed cleanly from CUR_1",
                                    "createdAt": "2026-05-19T10:00:00Z",
                                    "author": {"login": "carol"},
                                    "labels": {"nodes": [{"name": "docs"}]},
                                }
                            ],
                        }
                    },
                }
            },
        )

    collector = GitHubGraphQLCollector(
        checkpoint_dir=tmp_path / "cp",
        output_dir=tmp_path / "out",
        token="mock-test-token",
        allow_authenticated_collection=True,
        min_rate_limit_remaining=100,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )

    # First run pauses cleanly on low rateLimit.remaining=50 AFTER saving CUR_1 checkpoint
    with pytest.raises(CollectorRateLimitPauseError, match="rateLimit.remaining=50"):
        collector.collect_repository("tiangolo/fastapi")

    cp_mid = load_checkpoint(tmp_path / "cp", "tiangolo", "fastapi")
    assert cp_mid.cursor == "CUR_1"
    assert cp_mid.completed is False
    assert cp_mid.issues_collected == 1
    assert cp_mid.skipped_non_issues == 1
    assert cp_mid.skipped_bots == 1

    # Second run resumes seamlessly from CUR_1 and completes
    cp_done = collector.collect_repository("tiangolo/fastapi")
    assert cp_done.completed is True
    assert cp_done.cursor == "CUR_2"
    assert cp_done.issues_collected == 2
    assert [c["cursor"] for c in calls] == [None, "CUR_1"]

    lines = (tmp_path / "out" / "tiangolo__fastapi.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first_rec = json.loads(lines[0])
    assert "author" not in first_rec
    assert first_rec["issue_number"] == 10
