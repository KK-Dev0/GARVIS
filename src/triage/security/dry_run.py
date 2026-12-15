"""C7 Dry-Run Default & Zero GitHub Write Invariant.

Enforces that GARVIS never posts comments, closes issues, edits labels, or
executes GitHub GraphQL mutations.
"""

from __future__ import annotations

import json
import re
from urllib.parse import urlsplit

from triage.config import AppSettings
from triage.security.errors import DryRunViolationError

_GRAPHQL_TRIPLE_STRING_RE = re.compile(r'"""[\s\S]*?"""')
_GRAPHQL_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_GRAPHQL_COMMENT_RE = re.compile(r"#[^\n]*")
_GRAPHQL_WRITE_OP_RE = re.compile(r"\b(?:mutation|subscription)\b", re.IGNORECASE)


def assert_dry_run_enabled(settings: AppSettings) -> None:
    """Fail closed if dry-run mode has been disabled."""
    if not settings.triage_dry_run:
        raise DryRunViolationError(
            "TRIAGE_DRY_RUN must remain enabled. Automated GitHub writes are forbidden."
        )


def is_read_only_graphql_query(query: str) -> bool:
    """Return True iff the GraphQL document contains no mutation/subscription operation."""
    if not isinstance(query, str) or not query.strip():
        return False
    stripped = _GRAPHQL_TRIPLE_STRING_RE.sub('""', query)
    stripped = _GRAPHQL_STRING_RE.sub('""', stripped)
    stripped = _GRAPHQL_COMMENT_RE.sub("", stripped).strip()
    if not stripped:
        return False
    if _GRAPHQL_WRITE_OP_RE.search(stripped):
        return False
    return stripped.startswith("{") or bool(re.match(r"^query\b", stripped, re.IGNORECASE))


def assert_read_only_github_operation(
    method: str,
    url: str,
    body_bytes: bytes | None = None,
) -> None:
    """Permit only read-only GitHub API operations (GET or read-only GraphQL query POST)."""
    upper_method = method.upper().strip()
    parsed = urlsplit(url)

    if upper_method == "GET":
        return

    if upper_method == "POST" and parsed.path.rstrip("/") == "/graphql":
        if not body_bytes:
            raise DryRunViolationError("Empty GraphQL POST payload rejected under dry-run guard.")
        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DryRunViolationError(
                "Malformed GraphQL JSON body rejected under dry-run guard."
            ) from exc
        if not isinstance(payload, dict) or not is_read_only_graphql_query(
            payload.get("query", "")
        ):
            raise DryRunViolationError(
                "GraphQL mutation, subscription, or non-query operation blocked by C7 dry-run."
            )
        return

    raise DryRunViolationError(
        f"Blocked outbound GitHub write attempt: {upper_method} {parsed.path}. "
        "GARVIS operates strictly in read-only dry-run mode."
    )
