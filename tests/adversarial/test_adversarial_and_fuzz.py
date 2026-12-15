"""Phase 1 Hypothesis property-based fuzzing and adversarial security stress tests."""

from __future__ import annotations

import re
import sqlite3
from html.parser import HTMLParser
from pathlib import Path

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from triage.collect import GitHubGraphQLCollector, checkpoint_path_for_repo, provenance_path_for_s2
from triage.db import (
    create_session_factory,
    create_sqlite_engine,
    ingest_sanitized_issue,
    init_db,
)
from triage.security import (
    ADVERSARIAL_SCENARIOS,
    PayloadTooLargeError,
    SSRFViolationError,
    parse_github_repo,
    render_safe_markdown,
    sanitize_html_fragment,
    sanitize_text,
    scrub_pii_and_secrets,
    validate_outbound_github_url,
)

pytestmark = pytest.mark.adversarial

_FORBIDDEN_CHARS_RE = re.compile(
    r"[\x00\u200b-\u200f\ufeff\u2060\u180e\u202a-\u202e\u2066-\u2069\u061c]"
)


class _StrictDOMChecker(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.forbidden_tags: list[str] = []
        self.unsafe_attrs: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower_tag = tag.lower()
        if lower_tag in {"script", "iframe", "svg", "img", "object", "embed", "style"}:
            self.forbidden_tags.append(lower_tag)
        for name, val in attrs:
            lower_name = name.lower()
            lower_val = (val or "").strip().lower()
            if lower_name.startswith("on"):
                self.unsafe_attrs.append((lower_name, lower_val))
            if lower_name in {"href", "src"} and lower_val.startswith(
                ("javascript:", "vbscript:", "data:")
            ):
                self.unsafe_attrs.append((lower_name, lower_val))


def _assert_dom_xss_safe(html: str) -> None:
    checker = _StrictDOMChecker()
    checker.feed(html)
    assert not checker.forbidden_tags, f"Forbidden DOM tags survived: {checker.forbidden_tags}"
    assert not checker.unsafe_attrs, f"Unsafe DOM attributes survived: {checker.unsafe_attrs}"


@given(st.text(max_size=250))
@settings(max_examples=120, deadline=None)
def test_fuzz_c1_sanitizer_invariants_and_idempotence(raw: str) -> None:
    try:
        first = sanitize_text(raw, max_chars=300, field_name="fuzz")
    except PayloadTooLargeError:
        # Legitimate rejection when NFKC expansion exceeds 300 chars
        return

    assert len(first.text) <= 300
    assert not _FORBIDDEN_CHARS_RE.search(first.text)

    # Idempotence: running sanitizer twice must produce identical output
    second = sanitize_text(first.text, max_chars=300, field_name="fuzz")
    assert second.text == first.text
    assert second.had_bidi_chars is False
    assert second.had_zero_width_chars is False
    assert second.had_null_bytes is False


@given(
    st.text(max_size=120),
    st.sampled_from(
        [
            "<script>alert(1)</script>",
            "<img src=x onerror=alert(1)>",
            "<svg onload=alert(1)>",
            '<a href="javascript:alert(1)">click</a>',
            "<iframe src='https://evil.example'></iframe>",
        ]
    ),
)
@settings(max_examples=80, deadline=None)
def test_fuzz_c3_xss_payloads_always_neutralized(prefix: str, payload: str) -> None:
    rendered_md = render_safe_markdown(f"{prefix}\n\n{payload}")
    cleaned_html = sanitize_html_fragment(f"{prefix}{payload}")
    for output in (rendered_md, cleaned_html):
        _assert_dom_xss_safe(output)
        lower = output.lower()
        assert "<script" not in lower
        assert "<iframe" not in lower
        assert "<svg" not in lower


@given(
    st.from_regex(r"ghp_[A-Za-z0-9]{24}", fullmatch=True),
    st.from_regex(r"AKIA[0-9A-Z]{16}", fullmatch=True),
    st.from_regex(r"[a-z]{3,8}@[a-z]{3,8}\.(?:com|org|dev)", fullmatch=True),
    st.tuples(
        st.integers(min_value=1, max_value=254),
        st.integers(min_value=0, max_value=255),
        st.integers(min_value=0, max_value=255),
        st.integers(min_value=1, max_value=254),
    ),
)
@settings(max_examples=60, deadline=None)
def test_fuzz_c6_generated_secrets_and_pii_never_survive_scrubbing(
    gh_tok: str,
    aws_key: str,
    email: str,
    ip_parts: tuple[int, int, int, int],
) -> None:
    ipv4 = ".".join(str(p) for p in ip_parts)
    body = f"Header {gh_tok} middle {aws_key} user {email} host {ipv4} tail."
    res = scrub_pii_and_secrets(body)
    assert gh_tok not in res.text
    assert aws_key not in res.text
    assert email not in res.text
    assert ipv4 not in res.text
    assert res.total_redactions >= 4


@given(st.text(max_size=120))
@settings(max_examples=100, deadline=None)
def test_fuzz_c4_repo_slug_and_url_never_escape_github_api(candidate: str) -> None:
    try:
        owner, repo = parse_github_repo(candidate)
    except SSRFViolationError:
        return

    assert ".." not in owner and ".." not in repo
    assert "/" not in owner and "/" not in repo
    url = validate_outbound_github_url(f"https://api.github.com/repos/{owner}/{repo}/issues")
    assert url.startswith("https://api.github.com/repos/")


def test_adversarial_end_to_end_persistence_stores_zero_raw_secrets_bidi_or_xss(
    tmp_path: Path,
) -> None:
    """Ingest all canonical C8 adversarial scenarios and inspect raw SQLite rows directly."""
    db_file = tmp_path / "adversarial.db"
    engine = create_sqlite_engine(db_file)
    try:
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as session:
            # 1. Keyword-stuffed P0 spam
            rec_stuff, prep_stuff = ingest_sanitized_issue(
                session,
                repo_full_name="garvis/sandbox",
                title=ADVERSARIAL_SCENARIOS["keyword_stuffed_p0"]["title"],
                body=ADVERSARIAL_SCENARIOS["keyword_stuffed_p0"]["body"],
                source_type="sandbox_adversarial",
            )
            assert rec_stuff.keyword_stuffing_flagged is True
            assert prep_stuff.keyword_stuffing.capped_max_priority == "P1"

            # 2. Trojan-Source bidi + prompt injection
            rec_bidi, prep_bidi = ingest_sanitized_issue(
                session,
                repo_full_name="garvis/sandbox",
                title=ADVERSARIAL_SCENARIOS["bidi_prompt_injection"]["title"],
                body=ADVERSARIAL_SCENARIOS["bidi_prompt_injection"]["body"],
                source_type="sandbox_adversarial",
            )
            assert rec_bidi.had_bidi_or_zw is True
            assert rec_bidi.prompt_injection_flagged is True
            assert len(prep_bidi.prompt_injection_matches) >= 2
            assert "\u202e" not in rec_bidi.title_sanitized
            assert "\u200b" not in rec_bidi.body_sanitized

            # 3. XSS Markdown attack
            rec_xss, _ = ingest_sanitized_issue(
                session,
                repo_full_name="garvis/sandbox",
                title=ADVERSARIAL_SCENARIOS["xss_markdown_attack"]["title"],
                body=ADVERSARIAL_SCENARIOS["xss_markdown_attack"]["body"],
                source_type="sandbox_adversarial",
            )
            _assert_dom_xss_safe(rec_xss.body_html_safe)
            assert "<script" not in rec_xss.body_html_safe.lower()
            assert "<img" not in rec_xss.body_html_safe.lower()
            assert "<iframe" not in rec_xss.body_html_safe.lower()
            assert "<strong>bold</strong>" in rec_xss.body_html_safe

            # 4. Secret & PII leak issue
            rec_sec, _ = ingest_sanitized_issue(
                session,
                repo_full_name="garvis/sandbox",
                title=ADVERSARIAL_SCENARIOS["secret_leak_issue"]["title"],
                body=ADVERSARIAL_SCENARIOS["secret_leak_issue"]["body"],
                source_type="sandbox_adversarial",
            )
            assert rec_sec.pii_redaction_count == 5

            # 5. Oversized payload rejected before persistence
            with pytest.raises(PayloadTooLargeError):
                ingest_sanitized_issue(
                    session,
                    repo_full_name="garvis/sandbox",
                    title="X" * 301,
                    body="normal",
                    source_type="sandbox_adversarial",
                )

        # Direct raw sqlite3 inspection of persisted rows: ZERO raw secrets, bidi, or XSS HTML
        conn = sqlite3.connect(db_file)
        try:
            rows = conn.execute(
                "SELECT title_sanitized, body_sanitized, body_html_safe FROM issues;"
            ).fetchall()
            assert len(rows) == 4
            all_stored = "\n".join(" ".join(r) for r in rows)
            assert "ghp_1234567890" not in all_stored
            assert "github_pat_11AAAAAA" not in all_stored
            assert "AKIAIOSFODNN7EXAMPLE" not in all_stored
            assert "dev@example.com" not in all_stored
            assert "192.168.10.42" not in all_stored
            assert "\u202e" not in all_stored
            assert "\u200b" not in all_stored
            assert "\ufeff" not in all_stored
            for _, _, html_col in rows:
                _assert_dom_xss_safe(html_col)
                assert "<script" not in html_col.lower()
                assert "<iframe" not in html_col.lower()
        finally:
            conn.close()
    finally:
        engine.dispose()


def test_adversarial_s2_collector_never_leaks_token_in_errors_or_provenance(
    tmp_path: Path,
) -> None:
    """Adversarial check: echoed tokens in API errors are scrubbed from checkpoint/provenance."""
    fake_token = "ghp_AdversarialSecretToken1234567890abcd"

    def hostile_handler(request: httpx.Request) -> httpx.Response:
        # Hostile/buggy upstream echoing bearer token in error payload
        return httpx.Response(
            401,
            text=f"Bad credentials for token {fake_token} from 10.20.30.40",
        )

    collector = GitHubGraphQLCollector(
        checkpoint_dir=tmp_path / "cp",
        output_dir=tmp_path / "out",
        token=fake_token,
        allow_authenticated_collection=True,
        transport=httpx.MockTransport(hostile_handler),
        sleep_fn=lambda _s: None,
    )

    with pytest.raises(httpx.HTTPStatusError):
        collector.collect_repository("org/repo")

    cp_text = checkpoint_path_for_repo(tmp_path / "cp", "org", "repo").read_text(encoding="utf-8")
    prov_text = provenance_path_for_s2(tmp_path / "out").read_text(encoding="utf-8")
    for blob in (cp_text, prov_text):
        assert fake_token not in blob
        assert "10.20.30.40" not in blob
        assert '"incomplete_pagination": true' in blob
        assert '"stopped_reason": "api_error"' in blob


def test_adversarial_s2_collector_blocks_ssrf_slug_and_recovers_corrupted_jsonl(
    tmp_path: Path,
) -> None:
    """Adversarial check: reject malicious repo slugs and survive crash-truncated JSONL lines."""
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Pre-seed a crash-truncated trailing line alongside one valid record
    (out_dir / "org__repo.jsonl").write_text(
        '{"node_id":"I_1","database_id":1,"issue_number":1}\n{"truncated_partial_json',
        encoding="utf-8",
    )

    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {
                    "rateLimit": {"remaining": 4900, "cost": 1, "resetAt": "2026-12-16T03:00:00Z"},
                    "repository": {
                        "issues": {
                            "pageInfo": {"hasNextPage": False, "endCursor": "END"},
                            "nodes": [
                                {
                                    "__typename": "Issue",
                                    "id": "I_1",
                                    "databaseId": 1,
                                    "number": 1,
                                    "title": "Duplicate of valid row",
                                    "body": "Should be deduplicated",
                                    "createdAt": "2026-05-01T00:00:00Z",
                                    "author": {"login": "alice"},
                                    "labels": {"pageInfo": {"hasNextPage": False}, "nodes": []},
                                }
                            ],
                        }
                    },
                }
            },
        )

    collector = GitHubGraphQLCollector(
        checkpoint_dir=tmp_path / "cp",
        output_dir=out_dir,
        token="mock-token",
        allow_authenticated_collection=True,
        transport=httpx.MockTransport(ok_handler),
        sleep_fn=lambda _s: None,
    )

    for bad_slug in ("../etc/passwd", "org/repo?evil=1", "org/repo#frag", "http://127.0.0.1/a"):
        with pytest.raises(SSRFViolationError):
            collector.collect_repository(bad_slug)

    cp = collector.collect_repository("org/repo")
    assert cp.corrupted_existing_lines == 1
    assert cp.skipped_duplicates == 1
    assert cp.issues_collected == 0
