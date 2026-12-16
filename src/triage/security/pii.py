"""C6 PII & Secret Scrubbing + Safe Logging Filter.

Scrubs GitHub tokens, AWS keys, JWTs, private key blocks, email addresses, and
IPv4 addresses strictly BEFORE database persistence or logging.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

# Ordered from most specific secret tokens to general PII patterns.
_SCRUB_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "private_key_unclosed",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
            r"(?:[ \t]*\r?\n(?:[A-Za-z0-9+/=]{16,}[ \t]*\r?\n?)*)?"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "github_pat",
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,255}\b"),
        "[REDACTED_GH_PAT]",
    ),
    (
        "github_token",
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,255}\b"),
        "[REDACTED_GH_TOKEN]",
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED_JWT]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "ipv4",
        re.compile(
            r"(?<!\d\.)(?<![A-Za-z0-9_-])"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}"
            r"(?!\.\d)(?![A-Za-z0-9_-])"
        ),
        "[REDACTED_IP]",
    ),
)

_FORBIDDEN_LOG_KEYS = frozenset(
    {
        "body",
        "issue_body",
        "raw_body",
        "raw_payload",
        "authorization",
        "github_token",
        "webhook_secret",
        "x_hub_signature_256",
    }
)


@dataclass(frozen=True)
class RedactionResult:
    """Output of PII/secret scrubbing with category counts (never storing raw secrets)."""

    text: str
    counts: dict[str, int]
    total_redactions: int


def scrub_pii_and_secrets(text: str) -> RedactionResult:
    """Redact credentials and PII patterns deterministically."""
    current = text
    counts: dict[str, int] = {}
    total = 0

    for label, pattern, replacement in _SCRUB_RULES:
        current, n_subs = pattern.subn(replacement, current)
        if n_subs > 0:
            counts[label] = n_subs
            total += n_subs

    return RedactionResult(text=current, counts=counts, total_redactions=total)


class SafeLogFilter(logging.Filter):
    """Logging filter guaranteeing secrets and raw issue bodies are never emitted."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = scrub_pii_and_secrets(record.msg).text

        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: (
                        "[OMITTED_SENSITIVE_FIELD]"
                        if str(k).lower() in _FORBIDDEN_LOG_KEYS
                        else (scrub_pii_and_secrets(v).text if isinstance(v, str) else v)
                    )
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    scrub_pii_and_secrets(arg).text if isinstance(arg, str) else arg
                    for arg in record.args
                )

        for key in list(record.__dict__.keys()):
            if key.lower() in _FORBIDDEN_LOG_KEYS:
                record.__dict__[key] = "[OMITTED_SENSITIVE_FIELD]"

        return True
