"""C4 SSRF Defense: Strict GitHub repository regex and api.github.com-only HTTP client."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

from triage.security.dry_run import assert_read_only_github_operation
from triage.security.errors import SSRFViolationError

# Blueprint C4 exact regex per segment
GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
ALLOWED_GITHUB_HOST = "api.github.com"
ALLOWED_GITHUB_BASE_URL = "https://api.github.com"
_UNSAFE_RAW_URL_CHARS_RE = re.compile(r"[\x00-\x20\x7f\\#]")


def validate_github_segment(segment: str, *, label: str) -> str:
    """Validate a GitHub owner or repository name strictly against C4 rules."""
    if not isinstance(segment, str):
        raise SSRFViolationError(f"GitHub {label} must be a string.")
    if not GITHUB_SEGMENT_RE.fullmatch(segment):
        raise SSRFViolationError(
            f"Invalid GitHub {label} '{segment}': must match ^[A-Za-z0-9_.-]{{1,100}}$."
        )
    if segment in {".", ".."} or ".." in segment:
        raise SSRFViolationError(f"Path traversal sequence rejected in GitHub {label}.")
    return segment


def parse_github_repo(repo_slug: str) -> tuple[str, str]:
    """Parse and validate an 'owner/repo' slug cleanly without allowing URLs or traversal."""
    if not isinstance(repo_slug, str):
        raise SSRFViolationError("Repository identifier must be a string in 'owner/repo' format.")
    cleaned = repo_slug.strip()
    if cleaned.count("/") != 1:
        raise SSRFViolationError("Repository identifier must be strictly in 'owner/repo' format.")
    owner_raw, repo_raw = cleaned.split("/", 1)
    owner = validate_github_segment(owner_raw, label="owner")
    repo = validate_github_segment(repo_raw, label="repo")
    return owner, repo


def _iteratively_unquote(value: str, *, passes: int = 3) -> str:
    current = value
    for _ in range(passes):
        decoded = unquote(current)
        if decoded == current:
            break
        current = decoded
    return current


def validate_outbound_github_url(url: str) -> str:
    """Enforce that outbound URLs hit ONLY https://api.github.com with dual-parser agreement.

    Checks raw ASCII/control/backslash/fragment constraints first, then requires
    strict agreement between `urllib.parse.urlsplit` and `httpx.URL`, plus
    multi-pass percent-decoding path-traversal checks.
    """
    if not isinstance(url, str) or not url:
        raise SSRFViolationError("Outbound URL must be a non-empty string.")
    if not url.isascii():
        raise SSRFViolationError("Non-ASCII characters are forbidden in outbound GitHub URLs.")
    if _UNSAFE_RAW_URL_CHARS_RE.search(url):
        raise SSRFViolationError(
            "Control characters, whitespace, backslashes, or fragments are forbidden in URLs."
        )

    parsed = urlsplit(url)
    try:
        hx_url = httpx.URL(url)
    except Exception as exc:
        raise SSRFViolationError(f"Malformed outbound URL rejected: {exc}") from exc

    if parsed.scheme.lower() != "https" or hx_url.scheme.lower() != "https":
        raise SSRFViolationError(f"Disallowed URL scheme '{parsed.scheme}'; only https is allowed.")
    if parsed.username is not None or parsed.password is not None or hx_url.userinfo != b"":
        raise SSRFViolationError("Userinfo credentials in URL authority are forbidden.")
    if parsed.port is not None or hx_url.port is not None:
        raise SSRFViolationError("Explicit ports are forbidden on GitHub API requests.")

    # Exact netloc equality defeats trailing-dot, alternate IP, subdomain, and parser differentials.
    if (
        parsed.netloc.lower() != ALLOWED_GITHUB_HOST
        or (parsed.hostname or "").lower() != ALLOWED_GITHUB_HOST
        or hx_url.host.lower() != ALLOWED_GITHUB_HOST
    ):
        raise SSRFViolationError(
            f"Disallowed outbound host '{parsed.hostname}'; only '{ALLOWED_GITHUB_HOST}' allowed."
        )

    decoded_path = _iteratively_unquote(parsed.path, passes=3)
    if (
        "\\" in decoded_path
        or "\x00" in decoded_path
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in decoded_path)
        or any(part in {".", ".."} for part in decoded_path.split("/"))
    ):
        raise SSRFViolationError("Path traversal or unsafe control char in outbound GitHub URL.")

    return url


def build_github_issues_url(owner: str, repo: str) -> str:
    """Construct a validated GitHub REST API issues endpoint URL."""
    safe_owner = validate_github_segment(owner, label="owner")
    safe_repo = validate_github_segment(repo, label="repo")
    url = f"{ALLOWED_GITHUB_BASE_URL}/repos/{safe_owner}/{safe_repo}/issues"
    return validate_outbound_github_url(url)


def _enforce_outbound_request_policy(request: httpx.Request) -> None:
    """httpx request hook enforcing C4 SSRF allowlist, Host-header match, and C7 read-only mode."""
    validate_outbound_github_url(str(request.url))

    host_headers = request.headers.get_list("host")
    for host_val in host_headers:
        if host_val.strip().lower() != ALLOWED_GITHUB_HOST:
            raise SSRFViolationError(
                f"Disallowed Host header override '{host_val}'; must equal '{ALLOWED_GITHUB_HOST}'."
            )

    assert_read_only_github_operation(request.method, str(request.url), request.content)


class HardenedGitHubClient(httpx.Client):
    """httpx.Client subclass that permanently forbids redirect following on every call."""

    def send(
        self,
        request: httpx.Request,
        *,
        stream: bool = False,
        auth: Any = httpx.USE_CLIENT_DEFAULT,
        follow_redirects: Any = httpx.USE_CLIENT_DEFAULT,
    ) -> httpx.Response:
        if follow_redirects is True:
            raise SSRFViolationError(
                "Redirects are permanently disabled (follow_redirects=False) on GARVIS HTTP client."
            )
        return super().send(
            request,
            stream=stream,
            auth=auth,
            follow_redirects=False,
        )


def create_hardened_github_client(
    *,
    token: str = "",
    timeout_seconds: float = 15.0,
    transport: httpx.BaseTransport | None = None,
) -> HardenedGitHubClient:
    """Create a hardened synchronous HTTP client pinned to https://api.github.com.

    Enforces `follow_redirects=False` (non-overridable), dual-parser C4 URL & Host
    allowlisting, and C7 read-only checks.
    """
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "garvis-issue-triage/0.1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"

    return HardenedGitHubClient(
        base_url=ALLOWED_GITHUB_BASE_URL,
        headers=headers,
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,
        event_hooks={"request": [_enforce_outbound_request_policy]},
        transport=transport,
    )
