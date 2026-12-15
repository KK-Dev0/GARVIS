"""C1 Input Sanitizer: Unicode NFKC normalization, bidi/zero-width/null strip, length caps."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from triage.security.errors import InvalidInputError, PayloadTooLargeError

# Blueprint C1 explicit zero-width and bidi override/isolate codepoints (Trojan Source)
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff\u2060\u180e]")
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u061c]")
_NULL_BYTE_RE = re.compile(r"\x00")
# Strip remaining non-printable C0/C1 control chars while preserving \t (0x09), \n (0x0a), \r (0x0d)
_CONTROL_CHARS_RE = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

DEFAULT_MAX_TITLE_CHARS = 300
DEFAULT_MAX_BODY_CHARS = 20_000


@dataclass(frozen=True)
class SanitizationResult:
    """Result of C1 sanitization with forensic counters for adversarial telemetry."""

    text: str
    original_length: int
    cleaned_length: int
    had_bidi_chars: bool
    had_zero_width_chars: bool
    had_null_bytes: bool
    stripped_char_count: int


def sanitize_text(
    raw_text: str,
    *,
    max_chars: int,
    field_name: str = "text",
) -> SanitizationResult:
    """Normalize untrusted text with NFKC, strip hostile codepoints, and enforce bounds.

    Length is checked both before and after NFKC normalization so expansion attacks
    cannot bypass memory/size limits.
    """
    if not isinstance(raw_text, str):
        raise InvalidInputError(f"Field '{field_name}' must be a string.")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    original_length = len(raw_text)
    if original_length > max_chars:
        raise PayloadTooLargeError(
            f"Field '{field_name}' length ({original_length}) exceeds maximum of {max_chars} chars."
        )

    had_bidi = bool(_BIDI_OVERRIDE_RE.search(raw_text))
    had_zero_width = bool(_ZERO_WIDTH_RE.search(raw_text))
    had_null = bool(_NULL_BYTE_RE.search(raw_text))

    # Strip null bytes, bidi, and zero-width chars before AND after NFKC normalization
    # because compatibility decompositions can surface hidden control/format characters.
    stage1 = _NULL_BYTE_RE.sub("", raw_text)
    stage1 = _BIDI_OVERRIDE_RE.sub("", stage1)
    stage1 = _ZERO_WIDTH_RE.sub("", stage1)
    stage1 = _CONTROL_CHARS_RE.sub("", stage1)

    normalized = unicodedata.normalize("NFKC", stage1)

    if not had_bidi and _BIDI_OVERRIDE_RE.search(normalized):
        had_bidi = True
    if not had_zero_width and _ZERO_WIDTH_RE.search(normalized):
        had_zero_width = True
    if not had_null and _NULL_BYTE_RE.search(normalized):
        had_null = True

    cleaned = _NULL_BYTE_RE.sub("", normalized)
    cleaned = _BIDI_OVERRIDE_RE.sub("", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    # Normalize CRLF / lone CR to LF for consistent hashing and parsing
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    if len(cleaned) > max_chars:
        raise PayloadTooLargeError(
            f"Normalized field '{field_name}' length ({len(cleaned)}) exceeds {max_chars} chars."
        )

    stripped_count = max(0, original_length - len(cleaned))
    return SanitizationResult(
        text=cleaned,
        original_length=original_length,
        cleaned_length=len(cleaned),
        had_bidi_chars=had_bidi,
        had_zero_width_chars=had_zero_width,
        had_null_bytes=had_null,
        stripped_char_count=stripped_count,
    )


def sanitize_issue_fields(
    title: str,
    body: str,
    *,
    max_title_chars: int = DEFAULT_MAX_TITLE_CHARS,
    max_body_chars: int = DEFAULT_MAX_BODY_CHARS,
) -> tuple[SanitizationResult, SanitizationResult]:
    """Sanitize both issue title (<=300 chars) and body (<=20,000 chars)."""
    title_res = sanitize_text(title, max_chars=max_title_chars, field_name="title")
    body_res = sanitize_text(body, max_chars=max_body_chars, field_name="body")
    return title_res, body_res
