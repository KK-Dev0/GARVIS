"""S2 Checkpointed GitHub GraphQL API v4 Issue Collector (Blueprint D2 + Protocol T1).

Authenticated collection is DISABLED by default unless an explicit user-supplied
`GITHUB_TOKEN` and `allow_authenticated_collection=True` are passed. Never
requests, generates, prints, logs, or assumes credentials, and never performs
GitHub writes (enforced via `HardenedGitHubClient` C4 SSRF + C7 read-only guard).

Step 3 Data-Integrity & Protocol T1 Features:
1. Resumable deduplication across retries and interrupted runs using persisted
   `node_id`, `database_id`, and `issue_number` identifiers.
2. Complete provenance, pagination completeness, label-truncation (`>20` labels),
   missing-field, sanitized API-error, and raw JSONL SHA-256 integrity tracking.
3. Protocol T1 horizon-aware pagination preserving the synchronized primary window
   (`<= 2026-06-03T23:59:59Z`, 60d window `>= 2026-04-04T20:01:15Z`) while tagging
   post-horizon issues (`future_drift_post_horizon`) separately.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from triage.collect.s1_open_github import is_bot_author
from triage.config import AppSettings, DataPipelineConfig, get_settings, load_all_configs
from triage.security.manifest import compute_file_sha256
from triage.security.pii import scrub_pii_and_secrets
from triage.security.ssrf import create_hardened_github_client, parse_github_repo

GITHUB_GRAPHQL_ENDPOINT = "https://api.github.com/graphql"

# Approved Protocol T1 primary horizon constants (`docs/TEMPORAL_PROTOCOL_T1.md`).
PROTOCOL_T1_END_PRIMARY_UTC = datetime(2026, 6, 3, 23, 59, 59, tzinfo=UTC)
PROTOCOL_T1_SPLIT_PRIMARY_UTC = datetime(2026, 4, 4, 20, 1, 15, tzinfo=UTC)

# Strictly creation-time fields only: ZERO comments, reactions, closedAt, updatedAt,
# state, stateReason, authorAssociation, assignees, milestone, or locked fields.
ISSUES_GRAPHQL_QUERY = """
query FetchRepoIssues($owner: String!, $repo: String!, $cursor: String) {
  rateLimit {
    remaining
    cost
    resetAt
  }
  repository(owner: $owner, name: $repo) {
    issues(
      first: 100
      after: $cursor
      orderBy: { field: CREATED_AT, direction: DESC }
    ) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        __typename
        id
        databaseId
        number
        title
        body
        createdAt
        author {
          login
        }
        labels(first: 20) {
          pageInfo {
            hasNextPage
          }
          nodes {
            name
          }
        }
      }
    }
  }
}
""".strip()


class CollectorAuthDisabledError(RuntimeError):
    """Raised when authenticated S2 GraphQL collection is invoked while disabled or unconfigured."""


class CollectorRateLimitPauseError(RuntimeError):
    """Raised when GitHub GraphQL rateLimit.remaining drops below safety threshold."""


@dataclass
class RepoCheckpoint:
    """Resumable per-repository JSON cursor checkpoint with full integrity telemetry."""

    owner: str
    repo: str
    cursor: str | None = None
    completed: bool = False
    incomplete_pagination: bool = False
    stopped_reason: str = ""
    pages_fetched: int = 0
    issues_collected: int = 0
    primary_historical_issues: int = 0
    primary_temporal_window_issues: int = 0
    future_drift_issues: int = 0
    unknown_timestamp_issues: int = 0
    skipped_non_issues: int = 0
    skipped_bots: int = 0
    skipped_duplicates: int = 0
    labels_truncated_count: int = 0
    missing_fields_records: int = 0
    missing_fields_breakdown: dict[str, int] = field(default_factory=dict)
    corrupted_existing_lines: int = 0
    api_errors: list[dict[str, Any]] = field(default_factory=list)
    min_created_at_utc: str | None = None
    max_created_at_utc: str | None = None
    last_rate_limit_remaining: int | None = None
    last_rate_limit_reset_at: str | None = None
    last_updated_utc: str = ""


def _parse_iso_utc(raw_value: Any) -> datetime | None:
    if not isinstance(raw_value, str) or not raw_value.strip():
        return None
    text = raw_value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def classify_protocol_t1_partition(
    created_at: datetime | None,
    *,
    t_split_primary_utc: datetime = PROTOCOL_T1_SPLIT_PRIMARY_UTC,
    t_end_primary_utc: datetime = PROTOCOL_T1_END_PRIMARY_UTC,
) -> str:
    """Tag an issue strictly by creation timestamp under approved Protocol T1."""
    if created_at is None:
        return "unknown_timestamp"
    dt = created_at.astimezone(UTC) if created_at.tzinfo else created_at.replace(tzinfo=UTC)
    if dt > t_end_primary_utc:
        return "future_drift_post_horizon"
    if dt >= t_split_primary_utc:
        return "primary_temporal_window"
    return "primary_historical"


def checkpoint_path_for_repo(checkpoint_dir: Path, owner: str, repo: str) -> Path:
    """Return deterministic JSON checkpoint file path for `owner/repo`."""
    safe_owner, safe_repo = parse_github_repo(f"{owner}/{repo}")
    return checkpoint_dir / f"{safe_owner}__{safe_repo}.json"


def provenance_path_for_s2(output_dir: Path) -> Path:
    """Return deterministic S2 provenance manifest path under the raw output directory."""
    return output_dir / "provenance.json"


def load_checkpoint(checkpoint_dir: Path, owner: str, repo: str) -> RepoCheckpoint:
    """Load an existing per-repo checkpoint (backwards-compatible) or initialize a fresh one."""
    safe_owner, safe_repo = parse_github_repo(f"{owner}/{repo}")
    path = checkpoint_path_for_repo(checkpoint_dir, safe_owner, safe_repo)
    if not path.is_file():
        return RepoCheckpoint(owner=safe_owner, repo=safe_repo)
    raw = json.loads(path.read_text(encoding="utf-8"))
    valid_keys = set(RepoCheckpoint.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return RepoCheckpoint(**filtered)


def save_checkpoint(checkpoint_dir: Path, checkpoint: RepoCheckpoint) -> Path:
    """Persist per-repo cursor checkpoint atomically."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.last_updated_utc = datetime.now(UTC).isoformat()
    path = checkpoint_path_for_repo(checkpoint_dir, checkpoint.owner, checkpoint.repo)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(asdict(checkpoint), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _load_existing_issue_ids(
    out_jsonl: Path,
) -> tuple[set[str], set[int], set[int], int]:
    """Load persisted issue identifiers for crash-safe resumable deduplication."""
    seen_node_ids: set[str] = set()
    seen_database_ids: set[int] = set()
    seen_issue_numbers: set[int] = set()
    corrupted_lines = 0

    if not out_jsonl.is_file():
        return seen_node_ids, seen_database_ids, seen_issue_numbers, corrupted_lines

    with out_jsonl.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                corrupted_lines += 1
                continue
            if not isinstance(rec, dict):
                corrupted_lines += 1
                continue
            node_id = rec.get("node_id")
            if isinstance(node_id, str) and node_id.strip():
                seen_node_ids.add(node_id.strip())
            db_id = rec.get("database_id")
            if isinstance(db_id, int):
                seen_database_ids.add(db_id)
            issue_num = rec.get("issue_number")
            if isinstance(issue_num, int):
                seen_issue_numbers.add(issue_num)

    return seen_node_ids, seen_database_ids, seen_issue_numbers, corrupted_lines


def _update_provenance_manifest(
    output_dir: Path,
    *,
    out_jsonl: Path,
    checkpoint: RepoCheckpoint,
    t_split_primary_utc: datetime,
    t_end_primary_utc: datetime,
    stop_before_utc: datetime | None,
) -> Path:
    """Atomically upsert repository provenance, integrity hashes, and error telemetry."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prov_path = provenance_path_for_s2(output_dir)
    if prov_path.is_file():
        manifest = json.loads(prov_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            manifest = {}
    else:
        manifest = {}

    repos_map = manifest.get("repositories")
    if not isinstance(repos_map, dict):
        repos_map = {}

    repo_slug = f"{checkpoint.owner}/{checkpoint.repo}"
    file_exists = out_jsonl.is_file()
    file_bytes = out_jsonl.stat().st_size if file_exists else 0
    file_sha256 = compute_file_sha256(out_jsonl) if file_exists else None

    repos_map[repo_slug] = {
        "repo_full_name": repo_slug,
        "graphql_endpoint": GITHUB_GRAPHQL_ENDPOINT,
        "protocol": "T1",
        "t_split_primary_utc": t_split_primary_utc.isoformat(),
        "t_end_primary_utc": t_end_primary_utc.isoformat(),
        "stop_before_utc": stop_before_utc.isoformat() if stop_before_utc is not None else None,
        "raw_jsonl_filename": out_jsonl.name,
        "raw_jsonl_bytes": file_bytes,
        "raw_jsonl_sha256": file_sha256,
        "completed": checkpoint.completed,
        "incomplete_pagination": checkpoint.incomplete_pagination,
        "stopped_reason": checkpoint.stopped_reason,
        "pages_fetched": checkpoint.pages_fetched,
        "issues_collected": checkpoint.issues_collected,
        "primary_historical_issues": checkpoint.primary_historical_issues,
        "primary_temporal_window_issues": checkpoint.primary_temporal_window_issues,
        "future_drift_issues": checkpoint.future_drift_issues,
        "unknown_timestamp_issues": checkpoint.unknown_timestamp_issues,
        "skipped_non_issues": checkpoint.skipped_non_issues,
        "skipped_bots": checkpoint.skipped_bots,
        "skipped_duplicates": checkpoint.skipped_duplicates,
        "labels_truncated_count": checkpoint.labels_truncated_count,
        "missing_fields_records": checkpoint.missing_fields_records,
        "missing_fields_breakdown": dict(checkpoint.missing_fields_breakdown),
        "corrupted_existing_lines": checkpoint.corrupted_existing_lines,
        "api_error_count": len(checkpoint.api_errors),
        "api_errors": list(checkpoint.api_errors),
        "min_created_at_utc": checkpoint.min_created_at_utc,
        "max_created_at_utc": checkpoint.max_created_at_utc,
        "last_rate_limit_remaining": checkpoint.last_rate_limit_remaining,
        "last_rate_limit_reset_at": checkpoint.last_rate_limit_reset_at,
        "last_updated_utc": checkpoint.last_updated_utc,
    }

    manifest["schema_version"] = "1.0"
    manifest["source"] = "github_graphql_v4"
    manifest["protocol"] = "T1"
    manifest["updated_at_utc"] = datetime.now(UTC).isoformat()
    manifest["repository_count"] = len(repos_map)
    manifest["repositories"] = {k: repos_map[k] for k in sorted(repos_map.keys())}

    tmp = prov_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(prov_path)
    return prov_path


class GitHubGraphQLCollector:
    """Checkpointed, deduplicated, Protocol-T1-aware read-only GitHub GraphQL v4 collector."""

    def __init__(
        self,
        *,
        checkpoint_dir: Path,
        output_dir: Path,
        token: str = "",
        allow_authenticated_collection: bool = False,
        min_rate_limit_remaining: int = 100,
        max_retries: int = 4,
        base_backoff_seconds: float = 1.0,
        data_cfg: DataPipelineConfig | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.output_dir = output_dir
        self._token = token.strip()
        self.allow_authenticated_collection = allow_authenticated_collection
        self.min_rate_limit_remaining = min_rate_limit_remaining
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.data_cfg = data_cfg or load_all_configs().data_pipeline
        self._transport = transport
        self._sleep = sleep_fn

    def _assert_collection_authorized(self) -> None:
        if not self.allow_authenticated_collection:
            raise CollectorAuthDisabledError(
                "S2 authenticated GraphQL collection is disabled by default. "
                "Enable explicitly with allow_authenticated_collection=True and a GITHUB_TOKEN."
            )
        if not self._token:
            raise CollectorAuthDisabledError(
                "GITHUB_TOKEN is unset. Provide a token explicitly before running S2 collection."
            )

    def _sanitize_error_message(self, raw_message: str) -> str:
        """Scrub secrets/PII and explicitly strip the active token before recording errors."""
        text = raw_message
        if self._token and self._token in text:
            text = text.replace(self._token, "[REDACTED_TOKEN]")
        return scrub_pii_and_secrets(text).text[:500]

    def _record_api_error(
        self,
        checkpoint: RepoCheckpoint,
        *,
        kind: str,
        attempt: int,
        cursor: str | None,
        detail: str,
        status_code: int | None = None,
    ) -> None:
        checkpoint.api_errors.append(
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "kind": kind,
                "status_code": status_code,
                "attempt": attempt,
                "cursor": cursor,
                "detail": self._sanitize_error_message(detail),
            }
        )

    def _post_graphql_with_backoff(
        self,
        client: httpx.Client,
        variables: dict[str, Any],
        checkpoint: RepoCheckpoint,
    ) -> dict[str, Any]:
        cursor = variables.get("cursor")
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(
                    "/graphql",
                    json={"query": ISSUES_GRAPHQL_QUERY, "variables": variables},
                )
                if resp.status_code in {429, 500, 502, 503, 504}:
                    self._record_api_error(
                        checkpoint,
                        kind="http_transient",
                        attempt=attempt,
                        cursor=cursor,
                        status_code=resp.status_code,
                        detail=f"HTTP {resp.status_code}: {resp.text[:200]}",
                    )
                    if attempt == self.max_retries:
                        resp.raise_for_status()
                    self._sleep(self.base_backoff_seconds * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    self._record_api_error(
                        checkpoint,
                        kind="http_error",
                        attempt=attempt,
                        cursor=cursor,
                        status_code=resp.status_code,
                        detail=f"HTTP {resp.status_code}: {resp.text[:200]}",
                    )
                    resp.raise_for_status()
                payload = resp.json()
                if payload.get("errors"):
                    err_text = json.dumps(payload["errors"], ensure_ascii=False)
                    self._record_api_error(
                        checkpoint,
                        kind="graphql_error",
                        attempt=attempt,
                        cursor=cursor,
                        status_code=resp.status_code,
                        detail=err_text,
                    )
                    raise RuntimeError(
                        f"GitHub GraphQL returned errors: {self._sanitize_error_message(err_text)}"
                    )
                return payload
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                self._record_api_error(
                    checkpoint,
                    kind="transport_error",
                    attempt=attempt,
                    cursor=cursor,
                    detail=f"{type(exc).__name__}: {exc}",
                )
                if attempt == self.max_retries:
                    raise
                self._sleep(self.base_backoff_seconds * (2**attempt))
        raise RuntimeError(f"GraphQL request exhausted retries: {last_exc}")

    def collect_repository(
        self,
        repo_slug: str,
        *,
        max_pages: int = 20,
        stop_before_utc: datetime | None = None,
        t_split_primary_utc: datetime = PROTOCOL_T1_SPLIT_PRIMARY_UTC,
        t_end_primary_utc: datetime = PROTOCOL_T1_END_PRIMARY_UTC,
    ) -> RepoCheckpoint:
        """Collect creation-time issues for a validated `owner/repo` with Protocol T1 awareness.

        Args:
            repo_slug: Validated `owner/repo` slug.
            max_pages: Maximum GraphQL pages (100 nodes/page) to fetch in this invocation.
            stop_before_utc: Optional historical stop boundary (`<= t_split_primary_utc`).
                Because GraphQL paginates `CREATED_AT DESC`, collection stops cleanly once
                a fetched page's oldest timestamp crosses `< stop_before_utc`, without
                silently discarding records already fetched on that boundary page.
            t_split_primary_utc: Start of the Protocol T1 60-day temporal window.
            t_end_primary_utc: End of the Protocol T1 synchronized primary horizon.
        """
        self._assert_collection_authorized()
        if max_pages < 1:
            raise ValueError(f"max_pages must be >= 1, got {max_pages}")

        t_split = (
            t_split_primary_utc.astimezone(UTC)
            if t_split_primary_utc.tzinfo
            else t_split_primary_utc.replace(tzinfo=UTC)
        )
        t_end = (
            t_end_primary_utc.astimezone(UTC)
            if t_end_primary_utc.tzinfo
            else t_end_primary_utc.replace(tzinfo=UTC)
        )
        if t_split >= t_end:
            raise ValueError("t_split_primary_utc must be strictly earlier than t_end_primary_utc")

        stop_before: datetime | None = None
        if stop_before_utc is not None:
            stop_before = (
                stop_before_utc.astimezone(UTC)
                if stop_before_utc.tzinfo
                else stop_before_utc.replace(tzinfo=UTC)
            )
            if stop_before > t_split:
                raise ValueError(
                    "stop_before_utc cannot be later than t_split_primary_utc; "
                    "doing so would truncate the mandatory Protocol T1 60-day temporal window."
                )

        owner, repo = parse_github_repo(repo_slug)
        checkpoint = load_checkpoint(self.checkpoint_dir, owner, repo)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = self.output_dir / f"{owner}__{repo}.jsonl"

        if checkpoint.completed:
            _update_provenance_manifest(
                self.output_dir,
                out_jsonl=out_jsonl,
                checkpoint=checkpoint,
                t_split_primary_utc=t_split,
                t_end_primary_utc=t_end,
                stop_before_utc=stop_before,
            )
            return checkpoint

        (
            seen_node_ids,
            seen_database_ids,
            seen_issue_numbers,
            corrupted_lines,
        ) = _load_existing_issue_ids(out_jsonl)
        checkpoint.corrupted_existing_lines = corrupted_lines

        bot_patterns = self.data_cfg.ingestion.bot_login_patterns
        min_dt = _parse_iso_utc(checkpoint.min_created_at_utc)
        max_dt = _parse_iso_utc(checkpoint.max_created_at_utc)

        with create_hardened_github_client(
            token=self._token,
            transport=self._transport,
        ) as client:
            for page_idx in range(max_pages):
                try:
                    payload = self._post_graphql_with_backoff(
                        client,
                        {"owner": owner, "repo": repo, "cursor": checkpoint.cursor},
                        checkpoint,
                    )
                except Exception:
                    checkpoint.completed = False
                    checkpoint.incomplete_pagination = True
                    checkpoint.stopped_reason = "api_error"
                    save_checkpoint(self.checkpoint_dir, checkpoint)
                    _update_provenance_manifest(
                        self.output_dir,
                        out_jsonl=out_jsonl,
                        checkpoint=checkpoint,
                        t_split_primary_utc=t_split,
                        t_end_primary_utc=t_end,
                        stop_before_utc=stop_before,
                    )
                    raise

                collected_at = datetime.now(UTC).isoformat()
                data = payload.get("data") or {}
                rate_limit = data.get("rateLimit") or {}
                remaining = rate_limit.get("remaining")
                if remaining is not None:
                    checkpoint.last_rate_limit_remaining = int(remaining)
                if rate_limit.get("resetAt"):
                    checkpoint.last_rate_limit_reset_at = str(rate_limit["resetAt"])

                repo_data = data.get("repository") or {}
                issues_conn = repo_data.get("issues") or {}
                nodes = issues_conn.get("nodes") or []
                page_info = issues_conn.get("pageInfo") or {}

                accepted_lines: list[str] = []
                page_oldest_dt: datetime | None = None

                for node in nodes:
                    if not isinstance(node, dict):
                        continue

                    node_dt = _parse_iso_utc(node.get("createdAt"))
                    if node_dt is not None and (page_oldest_dt is None or node_dt < page_oldest_dt):
                        page_oldest_dt = node_dt

                    # Blueprint Leakage Control #5: strictly Issue nodes only (zero PRs)
                    if node.get("__typename") != self.data_cfg.ingestion.allowed_graphql_typename:
                        checkpoint.skipped_non_issues += 1
                        continue

                    author_login = (node.get("author") or {}).get("login")
                    if is_bot_author(author_login, bot_patterns):
                        checkpoint.skipped_bots += 1
                        continue

                    raw_node_id = node.get("id")
                    node_id = (
                        raw_node_id.strip()
                        if isinstance(raw_node_id, str) and raw_node_id.strip()
                        else None
                    )
                    raw_db_id = node.get("databaseId")
                    database_id = raw_db_id if isinstance(raw_db_id, int) else None
                    raw_num = node.get("number")
                    issue_number = raw_num if isinstance(raw_num, int) else None

                    # Enhancement 1: Crash-safe resumable deduplication across retries
                    is_duplicate = (
                        (node_id is not None and node_id in seen_node_ids)
                        or (database_id is not None and database_id in seen_database_ids)
                        or (issue_number is not None and issue_number in seen_issue_numbers)
                    )
                    if is_duplicate:
                        checkpoint.skipped_duplicates += 1
                        continue

                    if node_id is not None:
                        seen_node_ids.add(node_id)
                    if database_id is not None:
                        seen_database_ids.add(database_id)
                    if issue_number is not None:
                        seen_issue_numbers.add(issue_number)

                    raw_title = node.get("title")
                    raw_body = node.get("body")
                    title_str = raw_title if isinstance(raw_title, str) else ""
                    body_str = raw_body if isinstance(raw_body, str) else ""

                    # Enhancement 2: Track missing creation-time fields without silent drops
                    missing_fields: list[str] = []
                    if node_id is None:
                        missing_fields.append("node_id")
                    if database_id is None:
                        missing_fields.append("database_id")
                    if issue_number is None:
                        missing_fields.append("issue_number")
                    if node_dt is None:
                        missing_fields.append("created_at")
                    if not title_str.strip():
                        missing_fields.append("title")
                    if not body_str.strip():
                        missing_fields.append("body")

                    if missing_fields:
                        checkpoint.missing_fields_records += 1
                        for mf in missing_fields:
                            checkpoint.missing_fields_breakdown[mf] = (
                                checkpoint.missing_fields_breakdown.get(mf, 0) + 1
                            )

                    labels_conn = node.get("labels") or {}
                    label_nodes = labels_conn.get("nodes") or []
                    labels_truncated = bool(
                        (labels_conn.get("pageInfo") or {}).get("hasNextPage", False)
                    )
                    if labels_truncated:
                        checkpoint.labels_truncated_count += 1
                    labels = [
                        str(lbl["name"]).strip()
                        for lbl in label_nodes
                        if isinstance(lbl, dict) and lbl.get("name")
                    ]

                    # Enhancement 3: Protocol T1 partition tagging
                    partition = classify_protocol_t1_partition(
                        node_dt,
                        t_split_primary_utc=t_split,
                        t_end_primary_utc=t_end,
                    )
                    if partition == "primary_historical":
                        checkpoint.primary_historical_issues += 1
                    elif partition == "primary_temporal_window":
                        checkpoint.primary_temporal_window_issues += 1
                    elif partition == "future_drift_post_horizon":
                        checkpoint.future_drift_issues += 1
                    else:
                        checkpoint.unknown_timestamp_issues += 1

                    if node_dt is not None:
                        if min_dt is None or node_dt < min_dt:
                            min_dt = node_dt
                        if max_dt is None or node_dt > max_dt:
                            max_dt = node_dt

                    # Strictly creation-time + provenance fields (`author` discarded)
                    record = {
                        "repo_full_name": f"{owner}/{repo}",
                        "node_id": node_id,
                        "database_id": database_id,
                        "issue_number": issue_number,
                        "title": title_str,
                        "body": body_str,
                        "created_at": node.get("createdAt"),
                        "labels": labels,
                        "labels_truncated": labels_truncated,
                        "missing_fields": missing_fields,
                        "collected_at_utc": collected_at,
                        "protocol_t1_partition": partition,
                    }
                    accepted_lines.append(json.dumps(record, ensure_ascii=False))
                    checkpoint.issues_collected += 1

                if accepted_lines:
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write("\n".join(accepted_lines) + "\n")

                checkpoint.pages_fetched += 1
                checkpoint.min_created_at_utc = min_dt.isoformat() if min_dt else None
                checkpoint.max_created_at_utc = max_dt.isoformat() if max_dt else None

                has_next = bool(page_info.get("hasNextPage"))
                checkpoint.cursor = page_info.get("endCursor")

                reached_stop_before = (
                    stop_before is not None
                    and page_oldest_dt is not None
                    and page_oldest_dt < stop_before
                )

                if not has_next:
                    checkpoint.completed = True
                    checkpoint.incomplete_pagination = False
                    checkpoint.stopped_reason = "exhausted_pages"
                elif reached_stop_before:
                    checkpoint.completed = True
                    checkpoint.incomplete_pagination = False
                    checkpoint.stopped_reason = "reached_stop_before_utc"
                elif (
                    checkpoint.last_rate_limit_remaining is not None
                    and checkpoint.last_rate_limit_remaining < self.min_rate_limit_remaining
                ):
                    checkpoint.completed = False
                    checkpoint.incomplete_pagination = True
                    checkpoint.stopped_reason = "rate_limit_paused"
                elif page_idx == max_pages - 1:
                    checkpoint.completed = False
                    checkpoint.incomplete_pagination = True
                    checkpoint.stopped_reason = "max_pages_reached"
                else:
                    checkpoint.completed = False
                    checkpoint.incomplete_pagination = True
                    checkpoint.stopped_reason = "in_progress"

                save_checkpoint(self.checkpoint_dir, checkpoint)

                if checkpoint.completed:
                    break
                if checkpoint.stopped_reason == "rate_limit_paused":
                    _update_provenance_manifest(
                        self.output_dir,
                        out_jsonl=out_jsonl,
                        checkpoint=checkpoint,
                        t_split_primary_utc=t_split,
                        t_end_primary_utc=t_end,
                        stop_before_utc=stop_before,
                    )
                    raise CollectorRateLimitPauseError(
                        f"Paused S2 collection for {owner}/{repo}: "
                        f"rateLimit.remaining={checkpoint.last_rate_limit_remaining} "
                        f"< {self.min_rate_limit_remaining} (cursor saved safely)."
                    )

        _update_provenance_manifest(
            self.output_dir,
            out_jsonl=out_jsonl,
            checkpoint=checkpoint,
            t_split_primary_utc=t_split,
            t_end_primary_utc=t_end,
            stop_before_utc=stop_before,
        )
        return checkpoint


def build_default_s2_collector(settings: AppSettings | None = None) -> GitHubGraphQLCollector:
    """Instantiate S2 collector with authenticated collection DISABLED by default."""
    cfg = settings or get_settings()
    data_dir = cfg.resolve_path(cfg.triage_data_dir)
    return GitHubGraphQLCollector(
        checkpoint_dir=data_dir / "checkpoints",
        output_dir=data_dir / "raw" / "s2_graphql",
        token=cfg.github_token,
        allow_authenticated_collection=False,
    )
