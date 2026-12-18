"""Creation-time (`t=0`) Completeness Checklist, Security-Intent, Severity Lexicon & Spam Detector.

Implements Blueprint v4.0 §3 A6/A7/A8 & `configs/priority_rules.yaml`:
- 5-item completeness checklist (`repro_steps`, `version`, `os_environment`,
  `expected_vs_actual`, `logs_or_trace`) + `reproducibility_score` in `[0.0, 1.0]`
  + dry-run-only copyable draft reply (NEVER auto-posted).
- Security-intent detector matching `security_intent_patterns` with safe word boundaries.
- Negation-aware severity lexicon scorer (`critical_terms`, `high_terms`, excluding matches
  preceded by `negation_prefixes` such as `"no crash"` or `"not a regression"`).
- Creation-time empty / link-spam detector.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from triage.config import PriorityRulesConfig, load_all_configs

_REPRO_RE = re.compile(
    r"(?:\b(?:steps?\s+to\s+reproduce|reproduction|repro(?:duce|ducible)?|"
    r"minimal\s+reproducible|how\s+to\s+reproduce|to\s+reproduce)\b|"
    r"^\s*1\.\s+.+\n\s*2\.\s+)",
    re.IGNORECASE | re.MULTILINE,
)

_VERSION_RE = re.compile(
    r"(?:\bv?\d+\.\d+(?:\.\d+)?(?:-[A-Za-z0-9.]+)?\b|"
    r"\b(?:version|release|commit|tag)\s*[:=]\s*[^\s,;]+)",
    re.IGNORECASE,
)

_OS_ENV_RE = re.compile(
    r"\b(?:linux|ubuntu|debian|fedora|alpine|centos|macos|mac\s+os|darwin|osx|"
    r"windows|win10|win11|wsl|docker|kubernetes|k8s|python\s*\d|node\s*v?\d|"
    r"rustc\s*\d|go\s*\d|java\s*\d|chrome|firefox|safari|arm64|x86_64|amd64)\b",
    re.IGNORECASE,
)

_EXPECTED_ACTUAL_RE = re.compile(
    r"(?:\bexpected\s+(?:behavior|behaviour|result|output|to)\b|"
    r"\bactual\s+(?:behavior|behaviour|result|output)\b|"
    r"\binstead\s+of\b|\bshould\s+(?:be|return|work|have)\b.*\bbut\b)",
    re.IGNORECASE | re.DOTALL,
)

_LOG_OR_TRACE_RE = re.compile(
    r"(?:traceback\s*\(most\s+recent\s+call\s+last\)|"
    r"stack\s*trace|error:|exception|panic:|sigsegv|```|<CODE>|\[CODE\])",
    re.IGNORECASE,
)

_URL_OR_MASKED_URL_RE = re.compile(r"(?:https?://\S+|<URL>)", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class CompletenessAssessment:
    """Result of evaluating Blueprint v4.0's 5-item structural completeness checklist."""

    items: dict[str, bool]
    present_count: int
    total_count: int
    reproducibility_score: float
    missing_keys: tuple[str, ...]
    missing_labels: tuple[str, ...]
    draft_reply: str | None
    dry_run_notice: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": dict(self.items),
            "present_count": self.present_count,
            "total_count": self.total_count,
            "reproducibility_score": round(self.reproducibility_score, 4),
            "missing_keys": list(self.missing_keys),
            "missing_labels": list(self.missing_labels),
            "draft_reply": self.draft_reply,
            "dry_run_notice": self.dry_run_notice,
        }


@dataclass(frozen=True)
class SeverityLexiconAssessment:
    """Negation-aware severity lexicon hits strictly from creation-time text."""

    score: float
    critical_hits: tuple[str, ...]
    high_hits: tuple[str, ...]
    negated_skips: int


@dataclass(frozen=True)
class SecurityIntentAssessment:
    """Creation-time vulnerability / security-disclosure intent flag."""

    flagged: bool
    matched_patterns: tuple[str, ...]
    advisory_badge: str | None


@dataclass(frozen=True)
class SpamSignalAssessment:
    """Deterministic empty / link-spam flag at inference (`Blueprint §3 A8`)."""

    flagged: bool
    reasons: tuple[str, ...]


def evaluate_completeness_checklist(
    title: str,
    body: str,
    *,
    has_traceback: bool = False,
    has_code_block: bool = False,
    log_line_count: int = 0,
    rules: PriorityRulesConfig | None = None,
) -> CompletenessAssessment:
    """Score 5 creation-time completeness checks and build a DRY-RUN-only draft reply."""
    cfg = rules or load_all_configs().priority_rules
    combined = f"{title}\n{body}"

    checks: dict[str, bool] = {
        "repro_steps": bool(_REPRO_RE.search(combined)),
        "version": bool(_VERSION_RE.search(combined)),
        "os_environment": bool(_OS_ENV_RE.search(combined)),
        "expected_vs_actual": bool(_EXPECTED_ACTUAL_RE.search(combined)),
        "logs_or_trace": bool(
            has_traceback
            or has_code_block
            or log_line_count >= 2
            or _LOG_OR_TRACE_RE.search(combined)
        ),
    }

    label_by_key = {item.key: item.label for item in cfg.completeness_checklist}
    missing_keys = tuple(item.key for item in cfg.completeness_checklist if not checks[item.key])
    missing_labels = tuple(label_by_key[k] for k in missing_keys)
    present_count = sum(1 for v in checks.values() if v)
    total_count = len(checks)
    score = present_count / float(max(total_count, 1))

    draft_reply: str | None = None
    if missing_labels:
        bullets = "\n".join(f"- {lbl}" for lbl in missing_labels)
        draft_reply = (
            "Thanks for opening this issue! To help maintainers reproduce and diagnose it "
            "quickly, could you please share:\n"
            f"{bullets}\n\n"
            f"({cfg.dry_run_reply_notice})"
        )

    return CompletenessAssessment(
        items=checks,
        present_count=present_count,
        total_count=total_count,
        reproducibility_score=score,
        missing_keys=missing_keys,
        missing_labels=missing_labels,
        draft_reply=draft_reply,
        dry_run_notice=cfg.dry_run_reply_notice,
    )


@lru_cache(maxsize=256)
def _compile_term_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term.strip().lower())
    if term.endswith("-"):
        return re.compile(rf"(?<![a-z0-9_]){escaped}", re.IGNORECASE)
    return re.compile(rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_])", re.IGNORECASE)


def score_severity_lexicon(
    text: str,
    *,
    rules: PriorityRulesConfig | None = None,
) -> SeverityLexiconAssessment:
    """Score negation-aware severity terms from `configs/priority_rules.yaml`."""
    cfg = rules or load_all_configs().priority_rules
    lower = text.lower()
    negations = tuple(p.lower() for p in cfg.severity_lexicon.negation_prefixes)

    def _collect(terms: list[str]) -> tuple[list[str], int]:
        hits: list[str] = []
        neg_skips = 0
        for term in terms:
            term_low = term.strip().lower()
            if term_low not in lower:
                continue
            pat = _compile_term_pattern(term)
            matched_non_negated = False
            for m in pat.finditer(lower):
                prefix_window = lower[max(0, m.start() - 28) : m.start()]
                # Trim to current sentence/clause boundary so an earlier sentence doesn't negate
                for sep in (".", "!", "?", "\n", ";", ","):
                    sep_pos = prefix_window.rfind(sep)
                    if sep_pos != -1:
                        prefix_window = prefix_window[sep_pos + 1 :]
                if any(neg in prefix_window for neg in negations):
                    neg_skips += 1
                    continue
                matched_non_negated = True
                break
            if matched_non_negated:
                hits.append(term)
        return hits, neg_skips

    crit_hits, neg1 = _collect(cfg.severity_lexicon.critical_terms)
    high_hits, neg2 = _collect(cfg.severity_lexicon.high_terms)

    # Bounded sublinear severity score in [0.0, 4.0] so repeating keywords cannot explode score
    score = min(len(crit_hits), 2) * 1.5 + min(len(high_hits), 2) * 0.5
    return SeverityLexiconAssessment(
        score=round(float(score), 4),
        critical_hits=tuple(crit_hits),
        high_hits=tuple(high_hits),
        negated_skips=neg1 + neg2,
    )


def detect_security_intent(
    text: str,
    *,
    rules: PriorityRulesConfig | None = None,
) -> SecurityIntentAssessment:
    """Detect vulnerability disclosure patterns (`CVE-`, `CWE-`, `RCE`, `XSS`, `SQLi`, etc.)."""
    cfg = rules or load_all_configs().priority_rules
    lower = text.lower()
    matched: list[str] = []
    for pat_str in cfg.security_intent_patterns:
        if pat_str.strip().lower() not in lower:
            continue
        pat = _compile_term_pattern(pat_str)
        if pat.search(text):
            matched.append(pat_str)
    flagged = len(matched) > 0
    return SecurityIntentAssessment(
        flagged=flagged,
        matched_patterns=tuple(matched),
        advisory_badge=cfg.guardrails.security_advisory_badge if flagged else None,
    )


def detect_spam_or_empty(title: str, body: str) -> SpamSignalAssessment:
    """Flag empty / ultra-short / pure-link-spam issues at inference time (Blueprint §3 A8)."""
    combined = f"{title} {body}".strip()
    words = _WORD_RE.findall(combined)
    urls = _URL_OR_MASKED_URL_RE.findall(combined)
    non_url_text = _URL_OR_MASKED_URL_RE.sub(" ", combined)
    non_url_words = _WORD_RE.findall(non_url_text)

    reasons: list[str] = []
    if len(words) < 3:
        reasons.append("fewer_than_3_words")
    if len(urls) >= 3 and len(non_url_words) < 8:
        reasons.append("link_spam_ratio")
    if len(body.strip()) == 0 and len(words) < 5:
        reasons.append("empty_body_low_information")

    return SpamSignalAssessment(flagged=bool(reasons), reasons=tuple(reasons))
