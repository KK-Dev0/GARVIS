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
    PROTOCOL_T1_END_PRIMARY_UTC,
    PROTOCOL_T1_SPLIT_PRIMARY_UTC,
    CollectorAuthDisabledError,
    CollectorRateLimitPauseError,
    GitHubGraphQLCollector,
    audit_and_clean_s1,
    build_default_s2_collector,
    classify_protocol_t1_partition,
    download_s1_issues_parquet,
    load_checkpoint,
    map_labels_strict,
    provenance_path_for_s2,
)
from triage.config import AppSettings, load_all_configs
from triage.security import compute_file_sha256, is_read_only_graphql_query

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
    for forbidden_field in (
        "comments",
        "reactions",
        "closedAt",
        "updatedAt",
        "stateReason",
        "authorAssociation",
        "assignees",
        "milestone",
        "locked",
    ):
        assert forbidden_field not in ISSUES_GRAPHQL_QUERY
    # Creation-time node_id and label truncation pageInfo must be requested
    assert "id\n" in ISSUES_GRAPHQL_QUERY
    assert "labels(first: 20)" in ISSUES_GRAPHQL_QUERY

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
    assert first_rec["protocol_t1_partition"] == "primary_temporal_window"
    assert first_rec["collected_at_utc"]


def test_s2_collector_resumable_deduplication_prevents_duplicates_across_retries(
    tmp_path: Path,
) -> None:
    """Enhancement 1: Retrying an overlapping page must never write duplicate JSONL rows."""
    out_dir = tmp_path / "out"
    cp_dir = tmp_path / "cp"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Simulate an interrupted previous run that persisted issue #10 (db=101, node=I_10)
    # before crashing prior to saving the checkpoint cursor.
    existing_file = out_dir / "org__repo.jsonl"
    existing_file.write_text(
        json.dumps(
            {
                "repo_full_name": "org/repo",
                "node_id": "I_10",
                "database_id": 101,
                "issue_number": 10,
                "title": "Existing issue",
                "body": "Already persisted before crash",
                "created_at": "2026-05-15T10:00:00Z",
                "labels": ["bug"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {
                    "rateLimit": {"remaining": 4800, "cost": 1, "resetAt": "2026-12-16T01:00:00Z"},
                    "repository": {
                        "issues": {
                            "pageInfo": {"hasNextPage": False, "endCursor": "END"},
                            "nodes": [
                                # Duplicate by node_id / database_id / number -> MUST skip
                                {
                                    "__typename": "Issue",
                                    "id": "I_10",
                                    "databaseId": 101,
                                    "number": 10,
                                    "title": "Existing issue",
                                    "body": "Already persisted before crash",
                                    "createdAt": "2026-05-15T10:00:00Z",
                                    "author": {"login": "alice"},
                                    "labels": {
                                        "pageInfo": {"hasNextPage": False},
                                        "nodes": [{"name": "bug"}],
                                    },
                                },
                                # Duplicate within same GraphQL response -> MUST skip
                                {
                                    "__typename": "Issue",
                                    "id": "I_11",
                                    "databaseId": 102,
                                    "number": 11,
                                    "title": "New unique issue",
                                    "body": "Unique body text here",
                                    "createdAt": "2026-05-14T10:00:00Z",
                                    "author": {"login": "bob"},
                                    "labels": {
                                        "pageInfo": {"hasNextPage": False},
                                        "nodes": [{"name": "docs"}],
                                    },
                                },
                                {
                                    "__typename": "Issue",
                                    "id": "I_11",
                                    "databaseId": 102,
                                    "number": 11,
                                    "title": "New unique issue",
                                    "body": "Unique body text here",
                                    "createdAt": "2026-05-14T10:00:00Z",
                                    "author": {"login": "bob"},
                                    "labels": {
                                        "pageInfo": {"hasNextPage": False},
                                        "nodes": [{"name": "docs"}],
                                    },
                                },
                            ],
                        }
                    },
                }
            },
        )

    collector = GitHubGraphQLCollector(
        checkpoint_dir=cp_dir,
        output_dir=out_dir,
        token="mock-test-token",
        allow_authenticated_collection=True,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )
    cp = collector.collect_repository("org/repo")
    assert cp.completed is True
    assert cp.incomplete_pagination is False
    assert cp.issues_collected == 1
    assert cp.skipped_duplicates == 2

    lines = existing_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    numbers = [json.loads(ln)["issue_number"] for ln in lines]
    assert numbers == [10, 11]


def test_s2_collector_provenance_truncation_missing_fields_and_sha256(tmp_path: Path) -> None:
    """Enhancement 2: Track label truncation, missing fields, transient API errors, and SHA-256."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, text="Upstream service temporarily unavailable")
        return httpx.Response(
            200,
            json={
                "data": {
                    "rateLimit": {"remaining": 4700, "cost": 1, "resetAt": "2026-12-16T02:00:00Z"},
                    "repository": {
                        "issues": {
                            "pageInfo": {"hasNextPage": True, "endCursor": "CUR_1"},
                            "nodes": [
                                {
                                    "__typename": "Issue",
                                    "id": "I_TRUNC",
                                    "databaseId": 201,
                                    "number": 21,
                                    "title": "Issue with >20 labels",
                                    "body": "Valid body content",
                                    "createdAt": "2026-05-10T12:00:00Z",
                                    "author": {"login": "alice"},
                                    "labels": {
                                        "pageInfo": {"hasNextPage": True},
                                        "nodes": [{"name": "bug"}],
                                    },
                                },
                                {
                                    "__typename": "Issue",
                                    "id": None,
                                    "databaseId": 202,
                                    "number": 22,
                                    "title": "Issue with missing body and timestamp",
                                    "body": None,
                                    "createdAt": None,
                                    "author": {"login": "bob"},
                                    "labels": {
                                        "pageInfo": {"hasNextPage": False},
                                        "nodes": [{"name": "question"}],
                                    },
                                },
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
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )
    cp = collector.collect_repository("org/repo", max_pages=1)
    # Stopped due to max_pages while hasNextPage=True -> incomplete_pagination=True
    assert cp.completed is False
    assert cp.incomplete_pagination is True
    assert cp.stopped_reason == "max_pages_reached"
    assert cp.labels_truncated_count == 1
    assert cp.missing_fields_records == 1
    assert cp.missing_fields_breakdown == {"node_id": 1, "created_at": 1, "body": 1}
    assert cp.unknown_timestamp_issues == 1
    assert len(cp.api_errors) == 1
    assert cp.api_errors[0]["status_code"] == 503
    assert cp.api_errors[0]["kind"] == "http_transient"

    out_jsonl = tmp_path / "out" / "org__repo.jsonl"
    recs = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 2
    assert recs[0]["labels_truncated"] is True
    assert recs[0]["missing_fields"] == []
    assert recs[1]["missing_fields"] == ["node_id", "created_at", "body"]
    assert recs[1]["protocol_t1_partition"] == "unknown_timestamp"

    prov_path = provenance_path_for_s2(tmp_path / "out")
    assert prov_path.is_file()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    entry = prov["repositories"]["org/repo"]
    assert entry["raw_jsonl_sha256"] == compute_file_sha256(out_jsonl)
    assert entry["incomplete_pagination"] is True
    assert entry["labels_truncated_count"] == 1
    assert entry["api_error_count"] == 1


def test_s2_collector_protocol_t1_horizon_tagging_and_stop_before_boundary(
    tmp_path: Path,
) -> None:
    """Enhancement 3: Tag primary vs future-drift partitions and stop cleanly at stop_before_utc."""
    assert (
        classify_protocol_t1_partition(datetime(2026, 7, 1, 0, 0, tzinfo=UTC))
        == "future_drift_post_horizon"
    )
    assert classify_protocol_t1_partition(PROTOCOL_T1_END_PRIMARY_UTC) == "primary_temporal_window"
    assert (
        classify_protocol_t1_partition(PROTOCOL_T1_SPLIT_PRIMARY_UTC) == "primary_temporal_window"
    )
    assert (
        classify_protocol_t1_partition(datetime(2026, 4, 4, 20, 1, 14, tzinfo=UTC))
        == "primary_historical"
    )
    assert classify_protocol_t1_partition(None) == "unknown_timestamp"

    calls = {"pages": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["pages"] += 1
        return httpx.Response(
            200,
            json={
                "data": {
                    "rateLimit": {"remaining": 4900, "cost": 1, "resetAt": "2026-12-16T02:00:00Z"},
                    "repository": {
                        "issues": {
                            "pageInfo": {"hasNextPage": True, "endCursor": "OLDER_PAGE"},
                            "nodes": [
                                {
                                    "__typename": "Issue",
                                    "id": "I_FUTURE",
                                    "databaseId": 301,
                                    "number": 31,
                                    "title": "Post-June future drift issue",
                                    "body": "Created after 2026-06-03",
                                    "createdAt": "2026-08-15T10:00:00Z",
                                    "author": {"login": "alice"},
                                    "labels": {
                                        "pageInfo": {"hasNextPage": False},
                                        "nodes": [{"name": "bug"}],
                                    },
                                },
                                {
                                    "__typename": "Issue",
                                    "id": "I_T1_WIN",
                                    "databaseId": 302,
                                    "number": 32,
                                    "title": "Primary 60d temporal issue",
                                    "body": "Inside synchronized window",
                                    "createdAt": "2026-05-01T10:00:00Z",
                                    "author": {"login": "bob"},
                                    "labels": {
                                        "pageInfo": {"hasNextPage": False},
                                        "nodes": [{"name": "docs"}],
                                    },
                                },
                                {
                                    "__typename": "Issue",
                                    "id": "I_HIST",
                                    "databaseId": 303,
                                    "number": 33,
                                    "title": "Historical issue crossing stop_before",
                                    "body": "Retained cleanly without silent drop",
                                    "createdAt": "2024-12-15T10:00:00Z",
                                    "author": {"login": "carol"},
                                    "labels": {
                                        "pageInfo": {"hasNextPage": False},
                                        "nodes": [{"name": "question"}],
                                    },
                                },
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
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: None,
    )

    # Misconfigured stop_before_utc inside the mandatory 60d window MUST fail closed
    with pytest.raises(ValueError, match="truncate the mandatory Protocol T1"):
        collector.collect_repository(
            "org/repo",
            stop_before_utc=datetime(2026, 5, 1, 0, 0, tzinfo=UTC),
        )

    cp = collector.collect_repository(
        "org/repo",
        max_pages=10,
        stop_before_utc=datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
    )
    # Must stop cleanly after page 1 because oldest timestamp (2024-12-15) < 2025-01-01
    assert calls["pages"] == 1
    assert cp.completed is True
    assert cp.incomplete_pagination is False
    assert cp.stopped_reason == "reached_stop_before_utc"
    assert cp.future_drift_issues == 1
    assert cp.primary_temporal_window_issues == 1
    assert cp.primary_historical_issues == 1

    recs = [
        json.loads(ln)
        for ln in (tmp_path / "out" / "org__repo.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["protocol_t1_partition"] for r in recs] == [
        "future_drift_post_horizon",
        "primary_temporal_window",
        "primary_historical",
    ]
