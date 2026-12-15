"""S2 Checkpointed GitHub GraphQL API v4 Issue Collector (Blueprint D2).

Authenticated collection is DISABLED by default unless an explicit user-supplied
`GITHUB_TOKEN` and `allow_authenticated_collection=True` are passed. Never
requests, generates, or assumes credentials, and never performs GitHub writes
(enforced via `HardenedGitHubClient` C4 SSRF + C7 read-only GraphQL guard).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from triage.collect.s1_open_github import is_bot_author
from triage.config import AppSettings, DataPipelineConfig, get_settings, load_all_configs
from triage.security.ssrf import create_hardened_github_client, parse_github_repo

# Strictly creation-time fields only: ZERO comments, reactions, closedAt,
# authorAssociation, assignees, or milestone fields are queried.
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
        databaseId
        number
        title
        body
        createdAt
        author {
          login
        }
        labels(first: 20) {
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
    """Resumable per-repository JSON cursor checkpoint."""

    owner: str
    repo: str
    cursor: str | None = None
    completed: bool = False
    pages_fetched: int = 0
    issues_collected: int = 0
    skipped_non_issues: int = 0
    skipped_bots: int = 0
    last_rate_limit_remaining: int | None = None
    last_updated_utc: str = ""


def checkpoint_path_for_repo(checkpoint_dir: Path, owner: str, repo: str) -> Path:
    """Return deterministic JSON checkpoint file path for `owner/repo`."""
    safe_owner, safe_repo = parse_github_repo(f"{owner}/{repo}")
    return checkpoint_dir / f"{safe_owner}__{safe_repo}.json"


def load_checkpoint(checkpoint_dir: Path, owner: str, repo: str) -> RepoCheckpoint:
    """Load an existing per-repo checkpoint or initialize a fresh one."""
    safe_owner, safe_repo = parse_github_repo(f"{owner}/{repo}")
    path = checkpoint_path_for_repo(checkpoint_dir, safe_owner, safe_repo)
    if not path.is_file():
        return RepoCheckpoint(owner=safe_owner, repo=safe_repo)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return RepoCheckpoint(**raw)


def save_checkpoint(checkpoint_dir: Path, checkpoint: RepoCheckpoint) -> Path:
    """Persist per-repo cursor checkpoint atomically."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.last_updated_utc = datetime.now(UTC).isoformat()
    path = checkpoint_path_for_repo(checkpoint_dir, checkpoint.owner, checkpoint.repo)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(asdict(checkpoint), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


class GitHubGraphQLCollector:
    """Checkpointed, read-only GitHub GraphQL v4 collector for S2 repositories."""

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

    def _post_graphql_with_backoff(
        self,
        client: httpx.Client,
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(
                    "/graphql",
                    json={"query": ISSUES_GRAPHQL_QUERY, "variables": variables},
                )
                if resp.status_code in {429, 500, 502, 503, 504}:
                    if attempt == self.max_retries:
                        resp.raise_for_status()
                    self._sleep(self.base_backoff_seconds * (2**attempt))
                    continue
                resp.raise_for_status()
                payload = resp.json()
                if payload.get("errors"):
                    raise RuntimeError(f"GitHub GraphQL returned errors: {payload['errors']}")
                return payload
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    raise
                self._sleep(self.base_backoff_seconds * (2**attempt))
        raise RuntimeError(f"GraphQL request exhausted retries: {last_exc}")

    def collect_repository(
        self,
        repo_slug: str,
        *,
        max_pages: int = 20,
    ) -> RepoCheckpoint:
        """Collect creation-time issues for a single validated `owner/repo` with checkpointing."""
        self._assert_collection_authorized()
        owner, repo = parse_github_repo(repo_slug)
        checkpoint = load_checkpoint(self.checkpoint_dir, owner, repo)
        if checkpoint.completed:
            return checkpoint

        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = self.output_dir / f"{owner}__{repo}.jsonl"
        bot_patterns = self.data_cfg.ingestion.bot_login_patterns

        with create_hardened_github_client(
            token=self._token,
            transport=self._transport,
        ) as client:
            for _ in range(max_pages):
                payload = self._post_graphql_with_backoff(
                    client,
                    {"owner": owner, "repo": repo, "cursor": checkpoint.cursor},
                )
                data = payload.get("data") or {}
                rate_limit = data.get("rateLimit") or {}
                remaining = rate_limit.get("remaining")
                if remaining is not None:
                    checkpoint.last_rate_limit_remaining = int(remaining)

                repo_data = data.get("repository") or {}
                issues_conn = repo_data.get("issues") or {}
                nodes = issues_conn.get("nodes") or []
                page_info = issues_conn.get("pageInfo") or {}

                accepted_lines: list[str] = []
                for node in nodes:
                    if not isinstance(node, dict):
                        continue
                    # Blueprint Leakage Control #5: strictly Issue nodes only (zero PRs)
                    if node.get("__typename") != self.data_cfg.ingestion.allowed_graphql_typename:
                        checkpoint.skipped_non_issues += 1
                        continue

                    author_login = (node.get("author") or {}).get("login")
                    if is_bot_author(author_login, bot_patterns):
                        checkpoint.skipped_bots += 1
                        continue

                    label_nodes = (node.get("labels") or {}).get("nodes") or []
                    labels = [
                        str(lbl["name"]).strip()
                        for lbl in label_nodes
                        if isinstance(lbl, dict) and lbl.get("name")
                    ]

                    # Strictly creation-time fields only (`author` discarded after bot check)
                    record = {
                        "repo_full_name": f"{owner}/{repo}",
                        "database_id": node.get("databaseId"),
                        "issue_number": node.get("number"),
                        "title": node.get("title") or "",
                        "body": node.get("body") or "",
                        "created_at": node.get("createdAt"),
                        "labels": labels,
                    }
                    accepted_lines.append(json.dumps(record, ensure_ascii=False))
                    checkpoint.issues_collected += 1

                if accepted_lines:
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write("\n".join(accepted_lines) + "\n")

                checkpoint.pages_fetched += 1
                has_next = bool(page_info.get("hasNextPage"))
                checkpoint.cursor = page_info.get("endCursor")
                checkpoint.completed = not has_next
                save_checkpoint(self.checkpoint_dir, checkpoint)

                if checkpoint.completed:
                    break
                if (
                    checkpoint.last_rate_limit_remaining is not None
                    and checkpoint.last_rate_limit_remaining < self.min_rate_limit_remaining
                ):
                    raise CollectorRateLimitPauseError(
                        f"Paused S2 collection for {owner}/{repo}: "
                        f"rateLimit.remaining={checkpoint.last_rate_limit_remaining} "
                        f"< {self.min_rate_limit_remaining} (cursor saved safely)."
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
