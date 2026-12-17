"""Stage C (BP-10) structural features, language detection, masking, and trace collapse.

Follows Blueprint v4.0 §6 Step 2 and §3 B8/B9/C1/C6 strictly:
1. C1 Unicode NFKC + zero-width/bidi/null stripping + payload length enforcement.
2. C6 PII and secret scrubbing prior to feature extraction or persistence.
3. Creation-time (`t=0`) structural feature extraction BEFORE any text modification:
   `has_traceback`, `has_code_block`, `log_line_count`, `char_len`, `lang_code`.
4. Code-fence collapse (`[CODE]` retaining top-2 and bottom-2 error/meaningful lines)
   and masking of URLs (`<URL>`), GitHub mentions (`<USER>`), and hex hashes (`<HASH>`).
5. Paired `text_raw` and `text_stripped` generation (preserving raw form prefixes &
   markdown template headers in `text_raw`; stripping both in `text_stripped`), with
   explicit flagging of blank prefix-only titles (`left_empty_after_strip`).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from triage.collect.hygiene import (
    FORM_PREFIX_RULES,
    RegexPolicyRule,
    normalize_issue_form_title_prefix,
)
from triage.config import DataPipelineConfig, load_all_configs
from triage.security.errors import PayloadTooLargeError
from triage.security.pii import scrub_pii_and_secrets
from triage.security.sanitizer import sanitize_issue_fields

# --- Creation-Time Structural Feature Patterns (ReDoS-safe, bounded) ---
_TRACEBACK_RE = re.compile(
    r"(?:"
    r"Traceback \(most recent call last\):|"
    r"File \"[^\n\"]{1,260}\", line \d+|"
    r"^\s*at [A-Za-z0-9_$.<>]{1,120}\s*\([^\n()]{1,220}:\d+(?::\d+)?\)|"
    r"^\s*goroutine \d+ \[|"
    r"thread '[^\n']{1,120}' panicked at|"
    r"\b(?:panic:|SIGSEGV|SIGABRT|Segmentation fault|core dumped|stack backtrace:)|"
    r"\b(?:RuntimeError|ValueError|TypeError|AttributeError|KeyError|IndexError|"
    r"ImportError|ModuleNotFoundError|AssertionError|ZeroDivisionError|OSError|"
    r"PermissionError|FileNotFoundError|MemoryError|NullPointerException|"
    r"IllegalArgumentException|ReferenceError|SyntaxError|CUDA out of memory)\b"
    r")",
    re.MULTILINE,
)

_ERROR_LINE_RE = re.compile(
    r"(?:error|exception|traceback|panic|fatal|failed|segfault|assert|caused by|stack|line \d+)",
    re.IGNORECASE,
)

_LOG_LINE_RE = re.compile(
    r"^\s*(?:"
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}|"
    r"\[?(?:ERROR|WARN|WARNING|INFO|DEBUG|FATAL|CRITICAL|TRACE)\]?[:\s]|"
    r"Traceback \(most recent call last\):|"
    r"File \"[^\n\"]{1,260}\", line \d+|"
    r"at \S+\([^)]+:\d+\)|"
    r"Caused by:"
    r")",
    re.IGNORECASE,
)

_INDENTED_CODE_RE = re.compile(r"(?:^|\n)(?: {4}|\t)\S[^\n]*(?:\n(?: {4}|\t)\S[^\n]*)+")
_HTML_CODE_TAG_RE = re.compile(r"<(?:pre|code)\b", re.IGNORECASE)

# --- Masking Patterns (ReDoS-safe) ---
_URL_RE = re.compile(r"https?://[^\s<>\"'`\)\]]+", re.IGNORECASE)
_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_./\-\\])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))(?![A-Za-z0-9_/-])"
)
# Commit / object hex hash: 7-40 hex chars with >=1 digit and >=1 hex letter, or 40-char SHA-1.
_HEX_TOKEN_RE = re.compile(r"\b[0-9a-fA-F]{7,40}\b")
_HAS_DIGIT_RE = re.compile(r"[0-9]")
_HAS_HEX_ALPHA_RE = re.compile(r"[a-fA-F]")

# --- Body Markdown Template Header Patterns (applied ONLY to `text_stripped`) ---
_BODY_TEMPLATE_HEADER_RE = re.compile(
    r"(?im)^(?:"
    r"#{1,6}\s*(?:"
    r"describe the bug|bug description|bug report|description|summary|"
    r"to reproduce|steps to reproduce|reproduction(?: steps)?|minimal reproducible example|"
    r"expected behavior|expected behaviour|actual behavior|actual behaviour|current behavior|"
    r"observed behavior|screenshots|logs|stack ?trace|error output|"
    r"environment|system info(?:rmation)?|version(?: info)?|desktop|smartphone|os|"
    r"is your feature request related to a problem\??|describe the solution you'?d like|"
    r"describe alternatives you'?ve considered|feature request|feature description|"
    r"motivation|proposal|proposed solution|use case|"
    r"documentation issue|docs issue|documentation request|page url|"
    r"question|your question|usage question|additional context|checklist|before submitting"
    r")\s*:?\s*$|"
    r"\*\*(?:"
    r"describe the bug|bug description|issue description|to reproduce|steps to reproduce|"
    r"expected behavior|expected behaviour|actual behavior|environment|additional context|"
    r"is your feature request related to a problem\??|describe the solution you'?d like"
    r")\s*:?\*\*\s*:?\s*$"
    r")"
)

# --- Stage C Remediation: Post-Creation Migration Metadata & Boilerplate Patterns ---
# CPython post-creation PR link blocks injected after issue creation
_CPYTHON_GH_LINKED_PRS_RE = re.compile(
    r"<!--\s*gh-linked-prs\s*-->[\s\S]*?<!--\s*/gh-linked-prs\s*-->",
    re.IGNORECASE,
)
_CPYTHON_GH_PR_NUMBER_RE = re.compile(
    r"<!--\s*gh-pr-number\s*:[^\n]*-->[\s\S]*?<!--\s*/gh-pr-number\s*-->",
    re.IGNORECASE,
)
# CPython BPO migration Markdown table (`BPO | [NNNN](...)` + separator + metadata rows)
_CPYTHON_BPO_TABLE_RE = re.compile(
    r"(?im)^[ \t]*BPO[ \t]*\|[^\n]*\n"
    r"(?:[ \t]*:?-{2,}:?[ \t]*\|[ \t]*:?-{2,}:?[^\n]*\n)?"
    r"(?:[ \t]*(?:Nosy|Files|PRs|Superseder|Dependencies|Components|Versions|"
    r"Stage|Resolution|Status|Type|Keywords|Assignee|Creator|Title)[ \t]*\|[^\n]*(?:\n|$))*",
)
# CPython BPO migration disclaimer note
_CPYTHON_BPO_NOTE_RE = re.compile(
    r"<sup>\s*\*?Note:\s*these values reflect the state of the issue at the time it was migrated"
    r"[\s\S]*?</sup>",
    re.IGNORECASE,
)
# CPython BPO `<details><summary>Show more details</summary>...</details>` (well-formed or unclosed)
_CPYTHON_BPO_DETAILS_RE = re.compile(
    r"<details>\s*<summary>\s*Show more details\s*</summary>[\s\S]*?(?:</details>|\Z)",
    re.IGNORECASE,
)
_CPYTHON_BPO_MARKER_RE = re.compile(
    r"(?:GitHub fields:|bugs\.python\.org fields:|closed_at\s*=|updated_at\s*=|"
    r"nosy_names\s*=|pr_nums\s*=|superseder\s*=|issue_num\s*=)",
    re.IGNORECASE,
)
# Malformed / standalone CPython BPO key-value blocks without `<details>` wrapper
_CPYTHON_BPO_STANDALONE_FIELDS_RE = re.compile(
    r"(?im)^[ \t]*(?:GitHub fields:|bugs\.python\.org fields:)[ \t]*\n"
    r"(?:[ \t]*(?:```[^\n]*|[a-z_]{2,24}[ \t]*=[^\n]*|</p></details>|<p>)[ \t]*(?:\n|$))+",
)
_CPYTHON_BPO_RESIDUAL_KV_RE = re.compile(
    r"(?im)^[ \t]*(?:closed_at|updated_at|closed_date|closer|nosy_names|nosy_count|"
    r"pr_nums|hgrepos|message_count|superseder)[ \t]*=[ \t]*"
    r"(?:<Date\b[^\n]*|None|\[[^\n]*|'[^'\n]*'|\d+)[ \t]*$"
)

# Swift Jira migration top metadata table (contains `|Previous ID` + Jira fields)
_SWIFT_JIRA_TABLE_RE = re.compile(
    r"(?im)(?:^[ \t]*\|[ \t]*\|[ \t]*\|[ \t]*\n)?"
    r"(?:^[ \t]*\|[ \t]*:?-{2,}:?[ \t]*\|[ \t]*:?-{2,}:?[ \t]*\|[ \t]*\n)?"
    r"^[ \t]*\|[ \t]*Previous ID[ \t]*\|[^\n]*\n"
    r"(?:^[ \t]*\|[^\n]*\|[ \t]*(?:\n|$))*",
)
# Swift Jira `<details><summary>Additional Detail from JIRA</summary>...</details>`.
# Deliberately scoped to Jira metadata, preserving `<summary>Environment</summary>`.
_SWIFT_JIRA_DETAILS_RE = re.compile(
    r"<details>\s*<summary>\s*Additional Detail from JIRA\s*</summary>[\s\S]*?(?:</details>|\Z)",
    re.IGNORECASE,
)
# Swift Jira post-creation cross-ticket link lists (`**is duplicated by**:\n* [SR-...]...`)
_SWIFT_JIRA_LINKS_RE = re.compile(
    r"(?im)^[ \t]*\*\*(?:is duplicated by|duplicates|relates to|is blocked by|blocks|"
    r"is cloned by|clones)\*\*[ \t]*:?[ \t]*\n"
    r"(?:[ \t]*\*[ \t]*\[SR-\d+\][^\n]*(?:\n|$))+",
)

# --- Deterministic Zero-Dependency Language Detection (Blueprint §3 B9) ---
_WORD_TOKEN_RE = re.compile(r"[a-zA-Z\u00c0-\u024f]{2,}")
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0900-\u097f]"
)
_LANG_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "the",
            "and",
            "when",
            "with",
            "this",
            "that",
            "from",
            "have",
            "should",
            "would",
            "could",
            "does",
            "not",
            "error",
            "using",
            "after",
            "before",
            "into",
            "only",
            "expected",
            "actual",
            "steps",
            "reproduce",
            "version",
            "issue",
            "cannot",
            "fails",
            "working",
        }
    ),
    "de": frozenset(
        {
            "der",
            "die",
            "das",
            "und",
            "nicht",
            "mit",
            "ist",
            "ein",
            "eine",
            "für",
            "auf",
            "werden",
            "wird",
            "bei",
            "kann",
            "fehler",
            "wenn",
            "auch",
            "nach",
            "oder",
            "über",
        }
    ),
    "fr": frozenset(
        {
            "les",
            "des",
            "est",
            "pour",
            "dans",
            "avec",
            "pas",
            "une",
            "sur",
            "plus",
            "mais",
            "comme",
            "erreur",
            "quand",
            "cette",
            "tout",
            "être",
            "avoir",
            "sans",
            "peut",
        }
    ),
    "es": frozenset(
        {
            "los",
            "las",
            "una",
            "por",
            "para",
            "con",
            "como",
            "pero",
            "cuando",
            "está",
            "desde",
            "puede",
            "este",
            "esta",
            "sobre",
            "también",
            "entre",
            "donde",
            "hacer",
            "solo",
        }
    ),
    "pt": frozenset(
        {
            "para",
            "com",
            "uma",
            "não",
            "por",
            "como",
            "quando",
            "mais",
            "isso",
            "está",
            "pode",
            "também",
            "erro",
            "arquivo",
            "versão",
            "entre",
            "após",
            "sem",
            "mesmo",
        }
    ),
}


@dataclass(frozen=True)
class StructuralFeatures:
    """Creation-time (`t=0`) structural features extracted strictly BEFORE text modification."""

    has_traceback: bool
    has_code_block: bool
    log_line_count: int
    char_len: int
    lang_code: str


@dataclass(frozen=True)
class CleanedIssueRecord:
    """Cleaned, sanitized, masked, and paired (`text_raw`/`text_stripped`) issue record."""

    title_sanitized: str
    title_stripped: str
    body_sanitized: str
    text_raw: str
    text_stripped: str
    content_sha256: str
    features: StructuralFeatures
    pii_redaction_count: int
    had_bidi_or_zw: bool
    title_prefix_rules: tuple[str, ...]
    body_headers_stripped_count: int
    bpo_blocks_stripped_count: int = 0
    swift_jira_blocks_stripped_count: int = 0
    html_comments_stripped_count: int = 0
    body_empty_after_migration_strip: bool = False


def detect_language_code(text: str) -> str:
    """Deterministic zero-network language classifier for non-English slice routing (BP §3 B9).

    Checks non-Latin Unicode scripts first (`zh`, `ja`, `ko`, `ru`, `ar`, `hi`), then scores
    Latin-script stopwords (`en`, `de`, `fr`, `es`, `pt`). Defaults to `en` for short
    technical/ASCII code issues unless a non-English language clearly dominates.
    """
    if not text or not text.strip():
        return "unknown"

    # Fast C-level check: skip character-by-character script scanning on pure-Latin/ASCII text
    if not text.isascii() and _NON_LATIN_SCRIPT_RE.search(text):
        cjk = 0
        kana = 0
        hangul = 0
        cyrillic = 0
        arabic = 0
        devanagari = 0
        latin = 0

        for ch in text:
            cp = ord(ch)
            if 0x3040 <= cp <= 0x30FF:
                kana += 1
            elif 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
                cjk += 1
            elif 0xAC00 <= cp <= 0xD7AF:
                hangul += 1
            elif 0x0400 <= cp <= 0x04FF:
                cyrillic += 1
            elif 0x0600 <= cp <= 0x06FF:
                arabic += 1
            elif 0x0900 <= cp <= 0x097F:
                devanagari += 1
            elif ch.isalpha():
                latin += 1

        non_latin_total = cjk + kana + hangul + cyrillic + arabic + devanagari
        alpha_total = non_latin_total + latin
        if alpha_total == 0:
            return "unknown"

        # Trigger non-Latin language when >= 15% of alphabetic chars OR >= 8 non-Latin chars appear
        if non_latin_total >= 8 or (non_latin_total >= 3 and non_latin_total / alpha_total >= 0.15):
            if kana >= 3:
                return "ja"
            script_counts = {
                "zh": cjk,
                "ko": hangul,
                "ru": cyrillic,
                "ar": arabic,
                "hi": devanagari,
            }
            best_script, best_cnt = max(script_counts.items(), key=lambda kv: kv[1])
            if best_cnt > 0:
                return best_script

    tokens = [tok.lower() for tok in _WORD_TOKEN_RE.findall(text[:4000])]
    if not tokens:
        return "unknown"

    scores: dict[str, int] = {
        lang: sum(1 for tok in tokens if tok in words) for lang, words in _LANG_STOPWORDS.items()
    }
    en_score = scores["en"]
    best_other_lang, best_other_score = max(
        ((lang, sc) for lang, sc in scores.items() if lang != "en"),
        key=lambda kv: kv[1],
    )
    if best_other_score >= 3 and best_other_score >= en_score + 2:
        return best_other_lang
    return "en"


def _parse_fenced_blocks(body: str) -> tuple[bool, int, list[tuple[bool, str]]]:
    """Line-oriented, ReDoS-safe fenced code-block parser (` ``` ` and ` ~~~ `).

    Returns `(has_fence, total_fenced_lines, segments)` where each segment is
    `(is_code_block, text)`. Unclosed trailing fences are treated as fenced blocks.
    """
    lines = body.splitlines()
    segments: list[tuple[bool, str]] = []
    text_buf: list[str] = []
    code_buf: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    has_fence = False
    fenced_lines = 0

    for line in lines:
        stripped = line.lstrip()
        if not in_fence:
            if stripped.startswith("```") or stripped.startswith("~~~"):
                ch = stripped[0]
                run = 0
                while run < len(stripped) and stripped[run] == ch:
                    run += 1
                if run >= 3:
                    if text_buf:
                        segments.append((False, "\n".join(text_buf)))
                        text_buf = []
                    in_fence = True
                    fence_char = ch
                    fence_len = run
                    has_fence = True
                    code_buf = []
                    continue
            text_buf.append(line)
        else:
            if (
                stripped.startswith(fence_char * fence_len)
                and stripped.strip(fence_char).strip() == ""
            ):
                fenced_lines += len(code_buf)
                segments.append((True, "\n".join(code_buf)))
                code_buf = []
                in_fence = False
                fence_char = ""
                fence_len = 0
                continue
            code_buf.append(line)

    if in_fence:
        fenced_lines += len(code_buf)
        segments.append((True, "\n".join(code_buf)))
    elif text_buf:
        segments.append((False, "\n".join(text_buf)))

    return has_fence, fenced_lines, segments


def extract_structural_features(title_c6: str, body_c6: str) -> StructuralFeatures:
    """Extract creation-time (`t=0`) structural features strictly BEFORE text modification."""
    combined = f"{title_c6}\n{body_c6}"
    has_fence, fenced_lines, segments = _parse_fenced_blocks(body_c6)

    has_code_block = (
        has_fence
        or bool(_INDENTED_CODE_RE.search(body_c6))
        or bool(_HTML_CODE_TAG_RE.search(body_c6))
    )
    has_traceback = bool(_TRACEBACK_RE.search(combined))

    outside_log_lines = 0
    for is_code, seg_text in segments:
        if not is_code:
            for line in seg_text.splitlines():
                if _LOG_LINE_RE.search(line):
                    outside_log_lines += 1

    log_line_count = fenced_lines + outside_log_lines
    char_len = len(title_c6) + len(body_c6)

    # Run language detection on title + non-code prose so stack traces don't mask non-English text
    prose_parts = [title_c6] + [seg_text for is_code, seg_text in segments if not is_code]
    prose_text = "\n".join(prose_parts).strip() or combined
    lang_code = detect_language_code(prose_text)

    return StructuralFeatures(
        has_traceback=has_traceback,
        has_code_block=has_code_block,
        log_line_count=log_line_count,
        char_len=char_len,
        lang_code=lang_code,
    )


def collapse_code_fences(
    body: str,
    *,
    placeholder: str = "[CODE]",
    keep_top_error_lines: int = 2,
    keep_bottom_error_lines: int = 2,
) -> str:
    """Collapse fenced code/log blocks into `[CODE]` while retaining top/bottom error lines.

    Blueprint v4.0 §3 B8 / §6 Step 2 #4:
    Retains up to `keep_top_error_lines` (default 2) from the top and
    `keep_bottom_error_lines` (default 2) from the bottom of each fenced block so
    long stack dumps stay compact without losing root exception lines.
    """
    _, _, segments = _parse_fenced_blocks(body)
    rendered: list[str] = []

    for is_code, seg_text in segments:
        if not is_code:
            rendered.append(seg_text)
            continue

        non_empty = [ln.strip() for ln in seg_text.splitlines() if ln.strip()]
        if not non_empty:
            rendered.append(placeholder)
            continue

        # Prefer error-bearing lines when >=2 exist; else keep head/tail non-empty lines
        error_lines = [ln for ln in non_empty if _ERROR_LINE_RE.search(ln)]
        source = error_lines if len(error_lines) >= 2 else non_empty

        if len(source) <= keep_top_error_lines + keep_bottom_error_lines:
            kept = source
            rendered.append(f"{placeholder}\n" + "\n".join(kept))
        else:
            top = source[:keep_top_error_lines]
            bottom = source[-keep_bottom_error_lines:] if keep_bottom_error_lines > 0 else []
            block_parts = [*top, placeholder, *bottom]
            rendered.append("\n".join(block_parts))

    return "\n".join(rendered).strip()


def _replace_hex_hash(match: re.Match[str]) -> str:
    token = match.group(0)
    if len(token) == 40 and token == token.lower():
        return "<HASH>"
    if _HAS_DIGIT_RE.search(token) and _HAS_HEX_ALPHA_RE.search(token):
        return "<HASH>"
    return token


def mask_urls_mentions_hashes(text: str) -> str:
    """Replace URLs -> `<URL>`, GitHub mentions -> `<USER>`, and hex commit hashes -> `<HASH>`."""
    masked = _URL_RE.sub("<URL>", text)
    masked = _MENTION_RE.sub("<USER>", masked)
    masked = _HEX_TOKEN_RE.sub(_replace_hex_hash, masked)
    return masked


def strip_body_template_headers(body: str) -> tuple[str, int]:
    """Remove boilerplate Markdown issue-form section headers strictly for `text_stripped`."""
    count = 0
    kept_lines: list[str] = []
    for line in body.splitlines():
        if _BODY_TEMPLATE_HEADER_RE.match(line.strip()):
            count += 1
            continue
        kept_lines.append(line)
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    return cleaned, count


def _transform_outside_code_fences(
    text: str, transform: Callable[[str], tuple[str, int]]
) -> tuple[str, int]:
    """Apply `transform(prose_chunk) -> (new_chunk, count)` strictly outside fenced code blocks.

    Preserves opening and closing fence delimiter lines verbatim so downstream
    `collapse_code_fences()` operates identically while code examples stay untouched.
    """
    if not text:
        return text, 0

    lines = text.splitlines(keepends=True)
    out_parts: list[str] = []
    prose_buf: list[str] = []
    total_count = 0
    in_fence = False
    fence_char = ""
    fence_len = 0

    def _flush_prose() -> None:
        nonlocal total_count
        if not prose_buf:
            return
        chunk = "".join(prose_buf)
        prose_buf.clear()
        updated, cnt = transform(chunk)
        total_count += cnt
        out_parts.append(updated)

    for line in lines:
        stripped = line.lstrip()
        if not in_fence:
            if stripped.startswith("```") or stripped.startswith("~~~"):
                ch = stripped[0]
                run = 0
                while run < len(stripped) and stripped[run] == ch:
                    run += 1
                if run >= 3:
                    _flush_prose()
                    in_fence = True
                    fence_char = ch
                    fence_len = run
                    out_parts.append(line)
                    continue
            prose_buf.append(line)
        else:
            out_parts.append(line)
            if (
                stripped.startswith(fence_char * fence_len)
                and stripped.strip(fence_char).strip() == ""
            ):
                in_fence = False
                fence_char = ""
                fence_len = 0

    _flush_prose()
    return "".join(out_parts), total_count


def _strip_html_comments_in_prose(chunk: str) -> tuple[str, int]:
    """Linear-time, ReDoS-safe HTML comment stripper handling multiline, nested, and unclosed tags.

    1. Iteratively strips innermost well-formed `<!-- ... -->` spans containing no nested `<!--`.
       This safely handles true nested comments AND prevents an unclosed outer `<!--` from
       swallowing legitimate user prose between it and a later closed comment.
    2. For any remaining unclosed `<!--`, removes only that malformed line when `<!--` starts the
       line, or only the 4-char `<!--` token when embedded mid-line after visible prose.
    3. Removes orphaned standalone `-->` lines.
    """
    if "<!--" not in chunk and "-->" not in chunk:
        return chunk, 0

    text = chunk
    removed = 0

    # Pass 1: Innermost-first closed comment removal (bounded passes, strictly O(N) per pass)
    for _ in range(16):
        if "<!--" not in text or "-->" not in text:
            break
        parts: list[str] = []
        pos = 0
        pass_removed = 0
        n = len(text)
        while pos < n:
            open_idx = text.find("<!--", pos)
            if open_idx == -1:
                parts.append(text[pos:])
                break
            close_idx = text.find("-->", open_idx + 4)
            if close_idx == -1:
                parts.append(text[pos:])
                break
            # Check for a nested `<!--` inside [open_idx + 4, close_idx)
            inner_open = text.find("<!--", open_idx + 4, close_idx)
            if inner_open != -1:
                # Emit up to inner_open and let the next iteration strip the innermost comment first
                parts.append(text[pos:inner_open])
                pos = inner_open
                continue
            parts.append(text[pos:open_idx])
            pos = close_idx + 3
            pass_removed += 1
        text = "".join(parts)
        removed += pass_removed
        if pass_removed == 0:
            break

    # Pass 2: Handle remaining malformed / unclosed `<!--` without deleting subsequent paragraphs
    if "<!--" in text:
        out_lines: list[str] = []
        for line in text.splitlines(keepends=True):
            if "<!--" not in line:
                out_lines.append(line)
                continue
            stripped = line.lstrip()
            if stripped.startswith("<!--"):
                # Whole line is an unclosed comment/template directive -> drop line
                removed += 1
                continue
            # Mid-line malformed `<!--` after visible prose -> strip only the marker
            cleaned_line = line.replace("<!--", "")
            removed += line.count("<!--")
            out_lines.append(cleaned_line)
        text = "".join(out_lines)

    # Pass 3: Remove orphaned standalone `-->` closing lines left by malformed templates
    if "-->" in text:
        out_lines2: list[str] = []
        for line in text.splitlines(keepends=True):
            if line.strip() == "-->":
                removed += 1
                continue
            out_lines2.append(line)
        text = "".join(out_lines2)

    return text, removed


def strip_html_comments(text: str) -> tuple[str, int]:
    """Safely remove HTML comments (`<!-- ... -->`) outside fenced code blocks."""
    if not text or ("<!--" not in text and "-->" not in text):
        return text, 0
    cleaned, count = _transform_outside_code_fences(text, _strip_html_comments_in_prose)
    if count > 0:
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, count


def strip_cpython_bpo_migration_metadata(body: str) -> tuple[str, int]:
    """Remove CPython BPO migration tables, `<details>` post-creation dumps, and linked-PR blocks.

    Targets post-creation (`t > 0`) fields injected by the bugs.python.org migration bot and
    CPython's linked-PR bot (`closed_at`, `updated_at`, `assignee`, `PRs`, `Superseder`,
    `<!-- gh-linked-prs -->`, `<!-- gh-pr-number -->`), including malformed/unclosed variants,
    while preserving legitimate user prose before or after the migration metadata.
    """
    if not body:
        return body, 0

    cleaned = body
    removed = 0

    # 1. Post-creation CPython linked-PR HTML blocks (applies to both BPO and post-2022 issues)
    low = cleaned.lower()
    if "gh-linked-prs" in low:
        cleaned, n = _CPYTHON_GH_LINKED_PRS_RE.subn("", cleaned)
        removed += n
    if "gh-pr-number" in low:
        cleaned, n = _CPYTHON_GH_PR_NUMBER_RE.subn("", cleaned)
        removed += n

    # Fast bail-out if no BPO migration markers exist
    if (
        "BPO |" not in cleaned
        and "BPO|" not in cleaned
        and "bugs.python.org fields:" not in cleaned
        and "GitHub fields:" not in cleaned
        and "time it was migrated" not in cleaned
        and "closed_at" not in cleaned
        and "updated_at" not in cleaned
    ):
        if removed > 0:
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned, removed

    # 2. Remove `<details><summary>Show more details</summary>` ONLY when BPO markers exist
    def _strip_bpo_details(match: re.Match[str]) -> str:
        nonlocal removed
        block = match.group(0)
        if _CPYTHON_BPO_MARKER_RE.search(block):
            removed += 1
            return ""
        return block

    cleaned = _CPYTHON_BPO_DETAILS_RE.sub(_strip_bpo_details, cleaned)

    # 3. Remove BPO Markdown metadata table (`BPO | [NNNN]...`) & disclaimer note
    cleaned, n_tbl = _CPYTHON_BPO_TABLE_RE.subn("", cleaned)
    removed += n_tbl
    cleaned, n_note = _CPYTHON_BPO_NOTE_RE.subn("", cleaned)
    removed += n_note

    # 4. Remove malformed/unwrapped `GitHub fields:` / `bugs.python.org fields:` & residual KVs
    cleaned, n_st = _CPYTHON_BPO_STANDALONE_FIELDS_RE.subn("", cleaned)
    removed += n_st
    if removed > 0 or _CPYTHON_BPO_MARKER_RE.search(cleaned):
        cleaned, n_kv = _CPYTHON_BPO_RESIDUAL_KV_RE.subn("", cleaned)
        removed += n_kv

    if removed > 0:
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, removed


def strip_swift_jira_migration_metadata(body: str) -> tuple[str, int]:
    """Remove Swift Jira migration metadata tables, `Additional Detail from JIRA`, and Jira links.

    Preserves legitimate `<details><summary>Environment</summary>...</details>` blocks,
    issue descriptions, reproduction steps, and code examples.
    """
    if not body:
        return body, 0
    if "Previous ID" not in body and "Additional Detail from JIRA" not in body:
        return body, 0

    cleaned = body
    removed = 0

    cleaned, n_tbl = _SWIFT_JIRA_TABLE_RE.subn("", cleaned)
    removed += n_tbl

    cleaned, n_det = _SWIFT_JIRA_DETAILS_RE.subn("", cleaned)
    removed += n_det

    if removed > 0:
        cleaned, n_lnk = _SWIFT_JIRA_LINKS_RE.subn("", cleaned)
        removed += n_lnk
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    return cleaned, removed


def clean_issue_record(
    raw_title: str,
    raw_body: str,
    *,
    data_cfg: DataPipelineConfig | None = None,
    form_prefix_rules: Sequence[RegexPolicyRule] = FORM_PREFIX_RULES,
    drop_blank_title_after_prefix_strip: bool = True,
) -> tuple[CleanedIssueRecord | None, str | None]:
    """Run the full Blueprint v4.0 §6 Step 2 cleaning pipeline on a single issue.

    Returns `(CleanedIssueRecord, None)` on success, or `(None, drop_reason)` on a
    logged funnel drop (`dropped_null_or_empty_body`, `dropped_too_short_lt_3_words`,
    `dropped_oversized_c1_limits`, `dropped_blank_title_after_prefix_strip`).
    """
    cfg = data_cfg or load_all_configs().data_pipeline
    min_words = cfg.sanitization_limits.min_word_count
    max_title = cfg.sanitization_limits.max_title_chars
    max_body = cfg.sanitization_limits.max_body_chars

    if not isinstance(raw_title, str) or not isinstance(raw_body, str) or not raw_body.strip():
        return None, "dropped_null_or_empty_body"
    if not raw_title.strip():
        return None, "dropped_null_or_empty_title"
    if len(f"{raw_title} {raw_body}".split()) < min_words:
        return None, "dropped_too_short_lt_3_words"

    try:
        title_c1, body_c1 = sanitize_issue_fields(
            raw_title,
            raw_body,
            max_title_chars=max_title,
            max_body_chars=max_body,
        )
    except PayloadTooLargeError:
        return None, "dropped_oversized_c1_limits"

    title_c6 = scrub_pii_and_secrets(title_c1.text)
    body_c6 = scrub_pii_and_secrets(body_c1.text)
    pii_count = title_c6.total_redactions + body_c6.total_redactions
    had_bidi_zw = (
        title_c1.had_bidi_chars
        or body_c1.had_bidi_chars
        or title_c1.had_zero_width_chars
        or body_c1.had_zero_width_chars
        or title_c1.had_null_bytes
        or body_c1.had_null_bytes
    )

    # Stage C Remediation (BP-09/BP-10): Strip automated post-creation migration blocks
    # (CPython BPO cards/linked PRs & Swift Jira metadata/links) BEFORE creation-time
    # structural feature extraction and model-input text generation so zero `t > 0` fields
    # (`closed_at`, `updated_at`, `assignee`, `PRs`, Jira `Type`/`Labels`/`Priority`) can leak.
    body_decontaminated, bpo_stripped = strip_cpython_bpo_migration_metadata(body_c6.text)
    body_decontaminated, swift_jira_stripped = strip_swift_jira_migration_metadata(
        body_decontaminated
    )
    body_empty_after_migration = (
        bpo_stripped > 0 or swift_jira_stripped > 0
    ) and not body_decontaminated.strip()

    # Exact content SHA-256 (computed on C1/C6 sanitized raw title + body to avoid false
    # exact-SHA collapse of distinct BPO issues with identical short titles)
    content_sha = hashlib.sha256(f"{title_c6.text}\n{body_c6.text}".encode()).hexdigest()

    # Non-destructive form-prefix normalization (used strictly in `text_stripped`)
    prefix_res = normalize_issue_form_title_prefix(title_c6.text, rules=form_prefix_rules)
    if drop_blank_title_after_prefix_strip and prefix_res.left_empty_after_strip:
        return None, "dropped_blank_title_after_prefix_strip"

    # Step 2 #3: Extract creation-time structural features on migration-decontaminated text
    features = extract_structural_features(title_c6.text, body_decontaminated)

    # Step 2 #4: Collapse code fences & mask URLs/mentions/hashes for `text_raw`
    body_collapsed_raw = collapse_code_fences(
        body_decontaminated,
        placeholder=cfg.code_collapse.placeholder,
        keep_top_error_lines=cfg.code_collapse.keep_top_error_lines,
        keep_bottom_error_lines=cfg.code_collapse.keep_bottom_error_lines,
    )
    body_masked_raw = mask_urls_mentions_hashes(body_collapsed_raw)
    title_masked_raw = mask_urls_mentions_hashes(title_c6.text)
    text_raw = f"{title_masked_raw}\n\n{body_masked_raw}".strip()

    # Step 2 #8: Paired `text_stripped` (strips title form prefixes, HTML comments outside code
    # fences, and boilerplate markdown template headers)
    body_no_comments, html_comments_stripped = strip_html_comments(body_decontaminated)
    body_no_headers, headers_stripped = strip_body_template_headers(body_no_comments)
    body_collapsed_stripped = collapse_code_fences(
        body_no_headers,
        placeholder=cfg.code_collapse.placeholder,
        keep_top_error_lines=cfg.code_collapse.keep_top_error_lines,
        keep_bottom_error_lines=cfg.code_collapse.keep_bottom_error_lines,
    )
    body_masked_stripped = mask_urls_mentions_hashes(body_collapsed_stripped)
    title_masked_stripped = mask_urls_mentions_hashes(prefix_res.normalized_title)
    text_stripped = f"{title_masked_stripped}\n\n{body_masked_stripped}".strip()

    # Guard: If stripping post-creation migration cards / HTML comments leaves < min_word_count
    # meaningful tokens in normalized model-input text, log and drop cleanly.
    if len(text_stripped.split()) < min_words:
        return None, "dropped_too_short_after_hygiene_strip"

    return (
        CleanedIssueRecord(
            title_sanitized=title_c6.text,
            title_stripped=prefix_res.normalized_title,
            body_sanitized=body_c6.text,
            text_raw=text_raw,
            text_stripped=text_stripped,
            content_sha256=content_sha,
            features=features,
            pii_redaction_count=pii_count,
            had_bidi_or_zw=had_bidi_zw,
            title_prefix_rules=prefix_res.matched_rules,
            body_headers_stripped_count=headers_stripped,
            bpo_blocks_stripped_count=bpo_stripped,
            swift_jira_blocks_stripped_count=swift_jira_stripped,
            html_comments_stripped_count=html_comments_stripped,
            body_empty_after_migration_strip=body_empty_after_migration,
        ),
        None,
    )
