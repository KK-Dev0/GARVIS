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
from collections.abc import Sequence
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
    r"describe the bug|bug description|to reproduce|steps to reproduce|"
    r"expected behavior|expected behaviour|actual behavior|environment|additional context|"
    r"is your feature request related to a problem\??|describe the solution you'?d like"
    r")\s*:?\*\*\s*:?\s*$"
    r")"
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

    # Step 2 #3: Extract creation-time structural features BEFORE modifying text
    features = extract_structural_features(title_c6.text, body_c6.text)

    # Exact content SHA-256 (computed on C1/C6 sanitized raw title + body)
    content_sha = hashlib.sha256(f"{title_c6.text}\n{body_c6.text}".encode()).hexdigest()

    # Non-destructive form-prefix normalization (used strictly in `text_stripped`)
    prefix_res = normalize_issue_form_title_prefix(title_c6.text, rules=form_prefix_rules)
    if drop_blank_title_after_prefix_strip and prefix_res.left_empty_after_strip:
        return None, "dropped_blank_title_after_prefix_strip"

    # Step 2 #4: Collapse code fences & mask URLs/mentions/hashes
    body_collapsed_raw = collapse_code_fences(
        body_c6.text,
        placeholder=cfg.code_collapse.placeholder,
        keep_top_error_lines=cfg.code_collapse.keep_top_error_lines,
        keep_bottom_error_lines=cfg.code_collapse.keep_bottom_error_lines,
    )
    body_masked_raw = mask_urls_mentions_hashes(body_collapsed_raw)
    title_masked_raw = mask_urls_mentions_hashes(title_c6.text)
    text_raw = f"{title_masked_raw}\n\n{body_masked_raw}".strip()

    # Step 2 #8: Paired `text_stripped` (strips title form prefixes + body markdown headers)
    body_no_headers, headers_stripped = strip_body_template_headers(body_c6.text)
    body_collapsed_stripped = collapse_code_fences(
        body_no_headers,
        placeholder=cfg.code_collapse.placeholder,
        keep_top_error_lines=cfg.code_collapse.keep_top_error_lines,
        keep_bottom_error_lines=cfg.code_collapse.keep_bottom_error_lines,
    )
    body_masked_stripped = mask_urls_mentions_hashes(body_collapsed_stripped)
    title_masked_stripped = mask_urls_mentions_hashes(prefix_res.normalized_title)
    text_stripped = f"{title_masked_stripped}\n\n{body_masked_stripped}".strip()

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
        ),
        None,
    )
