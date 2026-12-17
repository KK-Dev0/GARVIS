"""Regression, adversarial, and property-based tests for Stage C (BP-09/BP-10) remediation.

Verifies:
- CPython BPO migration tables, `<details>` post-creation dumps (`closed_at`, `updated_at`,
  `assignee`, `PRs`, `Superseder`), `<!-- gh-linked-prs -->`, and malformed/unclosed variants
  are stripped while preserving legitimate prose and non-BPO `<details>`.
- HTML comments (multiline, nested, unclosed template prompts, mid-line malformed markers)
  are removed outside fenced code blocks while preserving visible prose and code examples.
- Swift Jira migration tables, `Additional Detail from JIRA`, and post-creation link lists
  are removed while preserving `<summary>Environment</summary>`, descriptions, and code.
- Rust automated `mergebot` CI notices are filtered without discarding legitimate human issues.
- Existing C1/C6 PII, secret, Unicode, and deterministic repeatability guarantees remain intact.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from triage.clean.text_features import (
    clean_issue_record,
    strip_cpython_bpo_migration_metadata,
    strip_html_comments,
    strip_swift_jira_migration_metadata,
)
from triage.collect.hygiene import detect_automated_bot_body


def test_cpython_bpo_standard_and_linked_prs_removed_while_preserving_prose() -> None:
    title = "datetime.strptime without a year fails on Feb 29"
    body = (
        "BPO | [39970](https://bugs.python.org/issue39970)\n"
        "--- | :---\n"
        "Nosy | @alice, @bob\n"
        "PRs | <li>python/cpython#2731</li>\n"
        "Superseder | <li>bpo-33293: Using datetime.utcnow()</li>\n\n"
        "<sup>*Note: these values reflect the state of the issue at the time it was migrated "
        "and might not reflect the current state.*</sup>\n\n"
        "<details><summary>Show more details</summary><p>\n\n"
        "GitHub fields:\n"
        "```python\n"
        "assignee = 'https://github.com/alice'\n"
        "closed_at = <Date 2020-03-17.09:12:56.655>\n"
        "updated_at = <Date 2020-03-17.09:12:56.655>\n"
        "```\n\n"
        "bugs.python.org fields:\n"
        "```python\n"
        "activity = <Date 2020-03-17.09:12:56.655>\n"
        "closer = 'terry.reedy'\n"
        "pr_nums = ['2731']\n"
        "```\n"
        "</p></details>\n\n"
        "Parsing February 29 fails when year is omitted in strptime.\n\n"
        "<!-- gh-linked-prs -->\n"
        "### Linked PRs\n"
        "* gh-146505\n"
        "* gh-150013\n"
        "<!-- /gh-linked-prs -->\n"
        "<!-- gh-pr-number: gh-99233 -->\n"
        "* PR: gh-99233\n"
        "<!-- /gh-pr-number -->\n"
    )
    rec, drop_reason = clean_issue_record(title, body)
    assert drop_reason is None
    assert rec is not None
    assert rec.bpo_blocks_stripped_count >= 4
    assert not rec.body_empty_after_migration_strip

    for txt in (rec.text_raw, rec.text_stripped):
        assert "closed_at" not in txt
        assert "updated_at" not in txt
        assert "assignee" not in txt
        assert "BPO |" not in txt
        assert "Superseder" not in txt
        assert "gh-146505" not in txt
        assert "gh-99233" not in txt
        assert "Show more details" not in txt
        assert "Parsing February 29 fails when year is omitted in strptime." in txt


def test_cpython_bpo_malformed_unclosed_details_and_standalone_fields_removed() -> None:
    title = "Malformatted BPO migration edge case in multiprocessing"
    body = (
        "BPO | [40860](https://bugs.python.org/issue40860)\n"
        "Nosy | @alice\n\n"
        "GitHub fields:\n"
        "assignee = None\n"
        "closed_at = <Date 2021-01-01.00:00:00.000>\n"
        "updated_at = <Date 2021-01-02.00:00:00.000>\n\n"
        "<details><summary>Show more details</summary>\n"
        "bugs.python.org fields:\n"
        "closer = 'maintainer'\n"
        "pr_nums = ['12345']\n"
    )
    rec, drop_reason = clean_issue_record(title, body)
    assert drop_reason is None
    assert rec is not None
    assert rec.body_empty_after_migration_strip is True
    for txt in (rec.text_raw, rec.text_stripped):
        assert "closed_at" not in txt
        assert "updated_at" not in txt
        assert "pr_nums" not in txt
        assert "closer" not in txt
        assert "BPO |" not in txt
    assert rec.text_stripped == title


def test_non_bpo_legitimate_details_block_preserved() -> None:
    body = (
        "Crash when running CLI.\n\n"
        "<details><summary>Show more details</summary>\n"
        "Traceback (most recent call last):\n"
        "RuntimeError: socket reset\n"
        "</details>"
    )
    cleaned, removed = strip_cpython_bpo_migration_metadata(body)
    assert removed == 0
    assert "RuntimeError: socket reset" in cleaned


def test_html_comments_multiline_nested_unclosed_and_code_block_preservation() -> None:
    # Mirrors TypeScript#49822 (unclosed leading comment + real user prose + later comment),
    # nested comments, malformed mid-line comments, and HTML comments inside fenced code blocks.
    body = (
        "<!-- When did you start seeing this bug occur?\n\n"
        "This happens on every release of TypeScript 5.4.\n\n"
        "<!--\n"
        "  Multiline template prompt\n"
        "  <!-- nested inner prompt -->\n"
        "  trailing comment text\n"
        "-->\n\n"
        "<!-- Please post the relevant code -->\n"
        "The `<!--` htmlSig parser behaves unexpectedly.\n\n"
        "```html\n"
        "<!-- Keep this legitimate HTML code example comment -->\n"
        "<div id='app'></div>\n"
        "```\n"
        "-->\n"
    )
    cleaned, count = strip_html_comments(body)
    assert count >= 4
    # Legitimate user prose and code fence comment survive
    assert "This happens on every release of TypeScript 5.4." in cleaned
    assert "htmlSig parser behaves unexpectedly." in cleaned
    assert "<!-- Keep this legitimate HTML code example comment -->" in cleaned
    # Template comments removed
    assert "When did you start seeing this bug occur?" not in cleaned
    assert "Multiline template prompt" not in cleaned
    assert "nested inner prompt" not in cleaned
    assert "Please post the relevant code" not in cleaned


def test_swift_jira_table_details_and_links_removed_but_environment_and_description_preserved() -> (
    None
):
    title = "[SR-14666] Protocol conformance crash with constrained associated type"
    body = (
        "|                  |                 |\n"
        "   |------------------|-----------------|\n"
        "   |Previous ID       | SR-14666      |\n"
        "   |Radar             | rdar://problem/78594698         |\n"
        "   |Original Reporter | @reid      |\n"
        "   |Type              | Bug    |\n"
        "   |Status            | In Progress    |\n"
        "   |Resolution        |     |\n\n"
        "<details>\n"
        "  <summary>Environment</summary>\n\n"
        "Xcode 12.5, Swift 5.4, macOS M1\n\n"
        "</details>\n\n"
        "   <details>\n"
        "  <summary>Additional Detail from JIRA</summary>\n\n"
        "   |                  |                 |\n"
        "   |------------------|-----------------|\n"
        "   |Votes             | 10         |\n"
        "   |Component/s       | Compiler    |\n"
        "   |Labels            | Bug, StarterBug        |\n"
        "   |Assignee          | @dev      |\n"
        "   |Priority          | Medium      |\n\n"
        "   md5: abcdef1234567890abcdef1234567890\n\n"
        "  </details>\n\n"
        "**is duplicated by**:\n"
        "* [SR-5695](https://bugs.swift.org/browse/SR-5695) Duplicate ticket\n\n"
        "**relates to**:\n"
        "* [SR-3639](https://bugs.swift.org/browse/SR-3639) Related ticket\n\n"
        "**Issue Description:**\n\n"
        "Compiler segfaults when conforming a protocol with constrained associated types.\n\n"
        "```swift\n"
        "protocol P { associatedtype A: Equatable }\n"
        "```\n"
    )
    cleaned_body, count = strip_swift_jira_migration_metadata(body)
    assert count >= 3
    assert "Previous ID" not in cleaned_body
    assert "Additional Detail from JIRA" not in cleaned_body
    assert "StarterBug" not in cleaned_body
    assert "SR-5695" not in cleaned_body
    assert "SR-3639" not in cleaned_body
    # Environment and actual issue description + code survive
    assert "Xcode 12.5, Swift 5.4, macOS M1" in cleaned_body
    assert "Compiler segfaults when conforming a protocol" in cleaned_body
    assert "protocol P { associatedtype A: Equatable }" in cleaned_body

    rec, drop = clean_issue_record(title, body)
    assert drop is None
    assert rec is not None
    assert rec.swift_jira_blocks_stripped_count >= 3
    assert "**Issue Description:**" not in rec.text_stripped
    assert "Compiler segfaults" in rec.text_stripped
    assert "Xcode 12.5, Swift 5.4" in rec.text_stripped


def test_rust_mergebot_filtered_without_affecting_human_rust_issues() -> None:
    bot_body = (
        "Hello, this is your friendly neighborhood mergebot.\n"
        "After merging PR rust-lang/rust#84310, I observed that the tool rustfmt no longer builds."
    )
    human_body = "After mergebot landed PR #84310, I noticed rustc panics on my crate with SIGSEGV."
    bot_res = detect_automated_bot_body(bot_body)
    human_res = detect_automated_bot_body(human_body)
    assert bot_res.is_automated_tracker is True
    assert "rust_mergebot_ci_notice" in bot_res.matched_rules
    assert human_res.is_automated_tracker is False


def test_stage_c_remediation_preserves_c1_c6_security_and_drops_too_short_after_strip() -> None:
    # 1. C6 secrets & C1 bidi still scrubbed alongside HTML comments & BPO blocks
    title = "Crash\u202e when authenticating client"
    body = (
        "<!-- template comment -->\n"
        "Token ghp_abcdefghijklmnopqrstuvwxyz1234567890 failed for user@example.com\n"
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEF\n"
    )
    rec, drop = clean_issue_record(title, body)
    assert drop is None
    assert rec is not None
    assert rec.had_bidi_or_zw is True
    assert rec.pii_redaction_count >= 3
    assert "ghp_" not in rec.text_stripped
    assert "user@example.com" not in rec.text_stripped
    assert "BEGIN PRIVATE KEY" not in rec.text_stripped
    assert "template comment" not in rec.text_stripped

    # 2. Title-only 2-word BPO issue drops cleanly as too short after BPO strip
    bpo_only = (
        "BPO | [409242](https://bugs.python.org/issue409242)\n"
        "--- | :---\n"
        "Nosy | @alice\n\n"
        "<sup>*Note: these values reflect the state of the issue at the time "
        "it was migrated.*</sup>\n"
        "<details><summary>Show more details</summary>GitHub fields:\n"
        "closed_at = <Date 2001-01-01>\n</details>"
    )
    rec2, drop2 = clean_issue_record("User blocks", bpo_only)
    assert rec2 is None
    assert drop2 == "dropped_too_short_after_hygiene_strip"


@settings(max_examples=40, deadline=None)
@given(
    title=st.lists(
        st.text(
            alphabet=st.characters(
                min_codepoint=33, max_codepoint=122, blacklist_characters="<>`~"
            ),
            min_size=3,
            max_size=12,
        ),
        min_size=3,
        max_size=8,
    ).map(" ".join),
    prose=st.lists(
        st.text(
            alphabet=st.characters(
                min_codepoint=33, max_codepoint=122, blacklist_characters="<>`~"
            ),
            min_size=3,
            max_size=14,
        ),
        min_size=4,
        max_size=16,
    ).map(" ".join),
    comment_inner=st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=122, blacklist_characters="<>"),
        min_size=1,
        max_size=60,
    ),
)
def test_cleaning_deterministic_and_zero_post_creation_or_comment_survival(
    title: str,
    prose: str,
    comment_inner: str,
) -> None:
    body = (
        f"<!-- {comment_inner} -->\n"
        f"{prose}\n\n"
        "BPO | [12345](https://bugs.python.org/issue12345)\n"
        "--- | :---\n"
        "Nosy | @u\n"
        "<details><summary>Show more details</summary>\n"
        "GitHub fields:\n"
        "closed_at = <Date 2022-01-01.00:00:00.000>\n"
        "</details>"
    )
    rec1, drop1 = clean_issue_record(title, body)
    rec2, drop2 = clean_issue_record(title, body)
    assert drop1 == drop2
    assert rec1 == rec2
    if rec1 is not None:
        assert "closed_at = <Date" not in rec1.text_stripped
        assert "closed_at = <Date" not in rec1.text_raw
        assert "<!--" not in rec1.text_stripped
