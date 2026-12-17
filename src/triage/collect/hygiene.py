"""Non-destructive S2 repository hygiene policies, form-prefix normalization, and audit utilities.

Implements the approved GARVIS Wave 1 / S2 data-improvement policies WITHOUT ever
modifying raw JSONL files, raw records, or the approved Scenario 4 `data/label_map.yaml`:

1. Form-Prefix Normalization:
   Strips standardized GitHub Issue Form title prefixes (e.g. `[Bug]:`, `[Feature]:`,
   `[Doc]:`, `[Usage]:`, `Bug:`, `Docs:`, `Change Request:`, `Rule Change:`) strictly
   into a separate normalized feature field (`title_normalized_feature`), preserving
   `raw_title` untouched and quantifying lexical/information-theoretic shortcut reduction.
2. Automated CI / Release Tracker Exclusion:
   Detects automated CI test and Release test tracker issues (such as Ray's
   `CI test linux://... is flaky` and `Release test ... failed`) via explicit,
   auditable rules so they are excluded from the primary human-authored bug dataset
   while keeping raw files intact.
3. Repository-Scoped Label Exclusion Policy (Quarto `support`):
   Excludes `quarto-dev/quarto-cli`'s `support` label from automatic mapping to
   `question` at the hygiene/evaluation layer without altering global `data/label_map.yaml`,
   scoping Quarto to conditional `3/4` (`bug`, `feature`, `documentation`) unless
   genuine questions are independently verified.
4. Repository Quarantine Policy (PyTorch Lightning):
   Marks `Lightning-AI/pytorch-lightning` as `REJECTED` / quarantined for primary
   evaluation due to verified `76%` (`19/25`) `question` and `47%` (`7/15`) `docs`
   post-triage contamination while preserving raw JSONL files and provenance logs.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RegexPolicyRule:
    """Named, auditable regular-expression rule."""

    rule_id: str
    category: str
    description: str
    pattern_str: str
    compiled: re.Pattern[str] = field(repr=False, compare=False)

    def to_audit_dict(self) -> dict[str, str]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "description": self.description,
            "pattern": self.pattern_str,
        }


def _compile_rule(rule_id: str, category: str, description: str, pattern: str) -> RegexPolicyRule:
    return RegexPolicyRule(
        rule_id=rule_id,
        category=category,
        description=description,
        pattern_str=pattern,
        compiled=re.compile(pattern, re.IGNORECASE),
    )


# Explicit, start-anchored GitHub Issue Form title-prefix normalization rules.
# Non-bracket rules require an explicit colon (`:`) so ordinary English prose is never stripped.
FORM_PREFIX_RULES: tuple[RegexPolicyRule, ...] = (
    _compile_rule(
        rule_id="bracket_bug",
        category="bug",
        description="Leading bracketed bug/regression/crash form prefix (e.g. `[Bug]:`, `[Bug]`)",
        pattern=r"^\s*\[(?:bug(?:\s+report)?|regression|crash)\]\s*:?\s*(?:-\s*)?",
    ),
    _compile_rule(
        rule_id="bracket_feature",
        category="feature",
        description=(
            "Leading bracketed feature/enhancement form prefix "
            "(e.g. `[Feature]:`, `[Feature Request]`, `[Enhancement]`)"
        ),
        pattern=r"^\s*\[(?:feature(?:\s+request)?|enhancement|feat|fr|request)\]\s*:?\s*(?:-\s*)?",
    ),
    _compile_rule(
        rule_id="bracket_doc",
        category="documentation",
        description=(
            "Leading bracketed docs form prefix (e.g. `[Doc]:`, `[Docs]:`, `[Documentation]`)"
        ),
        pattern=r"^\s*\[(?:docs?|documentation)\]\s*:?\s*(?:-\s*)?",
    ),
    _compile_rule(
        rule_id="bracket_usage_question",
        category="question",
        description=(
            "Leading bracketed usage/question/support form prefix "
            "(e.g. `[Usage]:`, `[Question]`, `[Support]`, `[Help]`)"
        ),
        pattern=r"^\s*\[(?:usage|question|support|help)\]\s*:?\s*(?:-\s*)?",
    ),
    _compile_rule(
        rule_id="colon_bug",
        category="bug",
        description="Leading colon-delimited bug form prefix (e.g. `Bug:`, `BUG:`, `Bug Report:`)",
        pattern=r"^\s*(?:bug(?:\s+report)?|regression)\s*:\s*",
    ),
    _compile_rule(
        rule_id="colon_feature_form",
        category="feature",
        description=(
            "Leading colon-delimited feature/ESLint form prefix "
            "(e.g. `Change Request:`, `Rule Change:`, `New Rule:`, `Feature Request:`, `feat:`)"
        ),
        pattern=(
            r"^\s*(?:feature(?:\s+request)?|enhancement|feat|fr|"
            r"change\s+request|rule\s+change|new\s+rule)\s*:\s*"
        ),
    ),
    _compile_rule(
        rule_id="colon_enh_code",
        category="feature",
        description="Leading short-code enhancement prefix (e.g. `ENH:`, `FEA:`)",
        pattern=r"^\s*(?:enh|fea)\s*:\s*",
    ),
    _compile_rule(
        rule_id="colon_doc",
        category="documentation",
        description=(
            "Leading colon-delimited docs form prefix (e.g. `Docs:`, `DOC:`, `Documentation:`)"
        ),
        pattern=r"^\s*(?:docs?|documentation)\s*:\s*",
    ),
    _compile_rule(
        rule_id="colon_question",
        category="question",
        description=(
            "Leading colon-delimited question/usage/support prefix "
            "(e.g. `Question:`, `Usage:`, `QST:`)"
        ),
        pattern=r"^\s*(?:question|usage|support|qst)\s*:\s*",
    ),
)


# Explicit, surgical rules for automated CI test and Release test tracker issues.
# Designed for zero false-positive exclusion of human-authored CI/infra issues.
AUTOMATED_TRACKER_RULES: tuple[RegexPolicyRule, ...] = (
    _compile_rule(
        rule_id="ci_test_status_tracker",
        category="automated_ci_tracker",
        description=(
            "Automated CI test failure/flakiness tracker "
            "(`CI test <target> is flaky/consistently_failing/failed`)"
        ),
        pattern=(
            r"^\s*CI\s+test\s+\S+.*?\b"
            r"(?:is\s+(?:flaky|consistently[_\s]failing|failing|broken|timed\s*out)|failed|faling)\b"
        ),
    ),
    _compile_rule(
        rule_id="release_test_status_tracker",
        category="automated_release_tracker",
        description="Automated Release test failure tracker (`Release test <suite> failed/flaky`)",
        pattern=(
            r"^\s*Release\s+test\s+\S+.*?\b"
            r"(?:failed|failing|faling|is\s+flaky|is\s+consistently[_\s]failing|broken|timed\s*out)\b"
        ),
    ),
    _compile_rule(
        rule_id="bazel_ci_target_tracker",
        category="automated_ci_tracker",
        description=(
            "Automated Bazel OS target CI tracker "
            "(`[CI] linux://...` / `darwin://` / `windows://` / `osx://`)"
        ),
        pattern=(
            r"^\s*\[CI\]\s*`?(?:linux|darwin|windows|osx)://\S+.*?\b"
            r"(?:flaky|failing|failed|broken|timed\s*out)\b"
        ),
    ),
    _compile_rule(
        rule_id="bracket_release_test_tracker",
        category="automated_release_tracker",
        description=(
            "Automated bracketed release-test failure tracker (`[release-test] <target> failed`)"
        ),
        pattern=(
            r"^\s*\[release[- ]test\]\s*`?\S+.*?\b"
            r"(?:failed|failing|flaky|broken|timed\s*out)\b"
        ),
    ),
    _compile_rule(
        rule_id="bracket_flaky_or_ci_failure_tracker",
        category="automated_ci_tracker",
        description=(
            "Automated flaky-test / CI-failure alert prefix "
            "(`[Flaking Test]`, `[Flaky Test]`, `[CI Failure]:`)"
        ),
        pattern=r"^\s*\[(?:flak(?:y|ing)\s*test|ci[- ]?failure)\]\s*:?\s*",
    ),
)

# Surgical body-level automated CI / mergebot rules (e.g. S1 rust-lang/rust where author is absent).
# Anchored strictly to the automated bot greeting so legitimate human issues are never excluded.
AUTOMATED_BODY_BOT_RULES: tuple[RegexPolicyRule, ...] = (
    _compile_rule(
        rule_id="rust_mergebot_ci_notice",
        category="automated_mergebot_notice",
        description=(
            "Automated rust-lang/rust mergebot CI fallout notice "
            "(`Hello, this is your friendly neighborhood mergebot.`)"
        ),
        pattern=r"^\s*Hello,\s+this\s+is\s+your\s+friendly\s+neighborhood\s+mergebot\b",
    ),
)


# Approved Stage A repo-scoped label exclusions (global `data/label_map.yaml` stays UNCHANGED).
DEFAULT_REPO_EXCLUDED_RAW_LABELS: Mapping[str, frozenset[str]] = {
    "quarto-dev/quarto-cli": frozenset({"support", "question"}),
    "eslint/eslint": frozenset({"question"}),
    "ray-project/ray": frozenset({"question"}),
    "argoproj/argo-cd": frozenset({"question"}),
    "pytest-dev/pytest": frozenset({"type: question", "question"}),
}

# Approved Stage A quarantined / rejected repositories (raw files & audit logs preserved intact).
DEFAULT_QUARANTINED_REPOS: Mapping[str, str] = {
    "Lightning-AI/pytorch-lightning": (
        "REJECTED for primary evaluation: 76% (19/25) spot-audited question contamination "
        "and 47% (7/15) spot-audited docs contamination; raw files and audit logs preserved intact."
    ),
    "cli/cli": (
        "REJECTED for primary evaluation: 12.05% (251/2,083) suspected-spam and 12.48% (260/2,083) "
        "invalid co-labels on auto-labeled issue forms; raw files and audit logs preserved intact."
    ),
}

# Approved Stage A Scenario T2 primary evaluation roster (37 multi-class repos: 13 S1 + 24 S2).
SCENARIO_T2_S1_REPOS: frozenset[str] = frozenset(
    {
        "ClickHouse/ClickHouse",
        "etcd-io/etcd",
        "facebook/react",
        "golang/go",
        "kubernetes/kubernetes",
        "microsoft/TypeScript",
        "moby/moby",
        "pingcap/tidb",
        "python/cpython",
        "redis/redis",
        "rust-lang/rust",
        "swiftlang/swift",
        "vuejs/docs",
    }
)

SCENARIO_T2_S2_REPOS: frozenset[str] = frozenset(
    {
        "astral-sh/uv",
        "scikit-learn/scikit-learn",
        "opentofu/opentofu",
        "junegunn/fzf",
        "vllm-project/vllm",
        "ray-project/ray",
        "quarto-dev/quarto-cli",
        "eslint/eslint",
        "pandas-dev/pandas",
        "scipy/scipy",
        "astral-sh/ruff",
        "typst/typst",
        "meta/docusaurus",
        "ansible/ansible",
        "mlflow/mlflow",
        "optuna/optuna",
        "jgm/pandoc",
        "helm/helm",
        "cert-manager/cert-manager",
        "argoproj/argo-cd",
        "pytest-dev/pytest",
        "remix-run/react-router",
        "11ty/buildawesome",
        "prometheus/prometheus",
    }
)

SCENARIO_T2_ROSTER: frozenset[str] = SCENARIO_T2_S1_REPOS | SCENARIO_T2_S2_REPOS

# Approved Stage A split-role restriction: train_repos only (excluded from test splits).
TRAIN_ONLY_REPOS: frozenset[str] = frozenset(
    {
        "remix-run/react-router",
        "prometheus/prometheus",
    }
)


@dataclass(frozen=True)
class TitlePrefixNormalizationResult:
    """Result of non-destructive form-prefix normalization on a single title."""

    raw_title: str
    normalized_title: str
    matched_rules: tuple[str, ...]
    stripped_prefixes: tuple[str, ...]
    was_modified: bool
    left_empty_after_strip: bool


@dataclass(frozen=True)
class TrackerDetectionResult:
    """Result of automated CI / Release tracker detection on a single issue."""

    is_automated_tracker: bool
    matched_rules: tuple[str, ...]


@dataclass(frozen=True)
class RepoLabelPolicyResult:
    """Result of applying repo-scoped raw-label exclusions before strict Scenario 4 mapping."""

    original_labels: tuple[str, ...]
    filtered_labels: tuple[str, ...]
    excluded_labels_hit: tuple[str, ...]


@dataclass(frozen=True)
class S2HygienePolicy:
    """Auditable, non-destructive S2 Wave 1 / Wave 2 hygiene policy configuration."""

    normalize_form_prefixes: bool = True
    exclude_automated_trackers: bool = True
    exclude_automated_body_bots: bool = True
    repo_excluded_raw_labels: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: dict(DEFAULT_REPO_EXCLUDED_RAW_LABELS)
    )
    quarantined_repos: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_QUARANTINED_REPOS)
    )
    form_prefix_rules: tuple[RegexPolicyRule, ...] = FORM_PREFIX_RULES
    tracker_rules: tuple[RegexPolicyRule, ...] = AUTOMATED_TRACKER_RULES
    body_bot_rules: tuple[RegexPolicyRule, ...] = AUTOMATED_BODY_BOT_RULES

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "normalize_form_prefixes": self.normalize_form_prefixes,
            "exclude_automated_trackers": self.exclude_automated_trackers,
            "exclude_automated_body_bots": self.exclude_automated_body_bots,
            "repo_excluded_raw_labels": {
                k: sorted(v) for k, v in sorted(self.repo_excluded_raw_labels.items())
            },
            "quarantined_repos": dict(sorted(self.quarantined_repos.items())),
            "form_prefix_rules": [r.to_audit_dict() for r in self.form_prefix_rules],
            "tracker_rules": [r.to_audit_dict() for r in self.tracker_rules],
            "body_bot_rules": [r.to_audit_dict() for r in self.body_bot_rules],
        }


def normalize_issue_form_title_prefix(
    raw_title: str,
    *,
    rules: Sequence[RegexPolicyRule] = FORM_PREFIX_RULES,
    max_passes: int = 3,
) -> TitlePrefixNormalizationResult:
    """Strip known GitHub issue-form title prefixes into a separate normalized feature field.

    Never mutates `raw_title`; returns both raw and normalized strings alongside the exact
    ordered rule IDs and stripped substrings for full auditability.
    """
    current = raw_title
    matched_rules: list[str] = []
    stripped_prefixes: list[str] = []

    for _ in range(max_passes):
        matched_this_pass = False
        for rule in rules:
            m = rule.compiled.match(current)
            if m is not None and m.end() > 0:
                matched_rules.append(rule.rule_id)
                stripped_prefixes.append(m.group(0).strip())
                current = current[m.end() :]
                matched_this_pass = True
                break
        if not matched_this_pass:
            break

    normalized = current.strip()
    was_modified = bool(matched_rules)
    return TitlePrefixNormalizationResult(
        raw_title=raw_title,
        normalized_title=normalized,
        matched_rules=tuple(matched_rules),
        stripped_prefixes=tuple(stripped_prefixes),
        was_modified=was_modified,
        left_empty_after_strip=was_modified and not normalized,
    )


def detect_automated_tracker_issue(
    raw_title: str,
    *,
    rules: Sequence[RegexPolicyRule] = AUTOMATED_TRACKER_RULES,
) -> TrackerDetectionResult:
    """Detect automated CI test or Release test tracker issues via explicit auditable rules."""
    matched = [rule.rule_id for rule in rules if rule.compiled.search(raw_title)]
    return TrackerDetectionResult(
        is_automated_tracker=bool(matched),
        matched_rules=tuple(matched),
    )


def detect_automated_bot_body(
    raw_body: str,
    *,
    rules: Sequence[RegexPolicyRule] = AUTOMATED_BODY_BOT_RULES,
) -> TrackerDetectionResult:
    """Detect automated bot-authored notice bodies (e.g. Rust mergebot) via auditable rules."""
    matched = [rule.rule_id for rule in rules if rule.compiled.search(raw_body)]
    return TrackerDetectionResult(
        is_automated_tracker=bool(matched),
        matched_rules=tuple(matched),
    )


def apply_repo_label_policy(
    repo_slug: str,
    raw_labels: Sequence[str],
    *,
    repo_excluded_raw_labels: Mapping[str, frozenset[str]] = DEFAULT_REPO_EXCLUDED_RAW_LABELS,
) -> RepoLabelPolicyResult:
    """Filter repository-scoped excluded raw labels before unmodified Scenario 4 mapping.

    Matches case-insensitively on both repository slug and raw label name without altering
    global `data/label_map.yaml`.
    """
    excluded_set: frozenset[str] = frozenset()
    slug_lower = repo_slug.strip().lower()
    for key, val in repo_excluded_raw_labels.items():
        if key.strip().lower() == slug_lower:
            excluded_set = frozenset(lbl.strip().lower() for lbl in val)
            break

    original = tuple(str(lbl).strip() for lbl in raw_labels if str(lbl).strip())
    if not excluded_set:
        return RepoLabelPolicyResult(
            original_labels=original,
            filtered_labels=original,
            excluded_labels_hit=(),
        )

    filtered: list[str] = []
    hits: list[str] = []
    for lbl in original:
        if lbl.lower() in excluded_set:
            hits.append(lbl)
        else:
            filtered.append(lbl)
    return RepoLabelPolicyResult(
        original_labels=original,
        filtered_labels=tuple(filtered),
        excluded_labels_hit=tuple(hits),
    )


def get_quarantine_reason(
    repo_slug: str,
    *,
    quarantined_repos: Mapping[str, str] = DEFAULT_QUARANTINED_REPOS,
) -> str | None:
    """Return the quarantine rationale if `repo_slug` is quarantined for primary evaluation."""
    slug_lower = repo_slug.strip().lower()
    for key, reason in quarantined_repos.items():
        if key.strip().lower() == slug_lower:
            return reason
    return None


def extract_leading_prefix_signature(
    title: str,
    *,
    rules: Sequence[RegexPolicyRule] = FORM_PREFIX_RULES,
) -> str:
    """Return the canonical leading form-prefix rule ID for shortcut quantification, or `<NONE>`."""
    for rule in rules:
        m = rule.compiled.match(title)
        if m is not None and m.end() > 0:
            return rule.rule_id
    return "<NONE>"


def _shannon_entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return ent


def measure_title_prefix_shortcut(
    title_label_pairs: Sequence[tuple[str, str]],
    *,
    rules: Sequence[RegexPolicyRule] = FORM_PREFIX_RULES,
) -> dict[str, Any]:
    """Quantify form-prefix shortcut leakage BEFORE vs. AFTER non-destructive normalization.

    Purely information-theoretic and lexical (trains zero ML models):
    - `prefix_coverage_rate`: fraction of issues with a detected leading form prefix.
    - `mutual_information_bits` & `nmi`: I(prefix; class) and I(prefix; class) / H(class).
    - `prefix_lookup_accuracy` & `shortcut_lift`: accuracy of a trivial lookup table using
      ONLY the leading form-prefix signature vs. majority-class baseline accuracy.
    """
    n = len(title_label_pairs)
    if n == 0:
        return {
            "issue_count": 0,
            "before": {},
            "after": {},
            "delta": {},
        }

    def _compute_side(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
        total = len(pairs)
        class_counts: Counter[str] = Counter()
        prefix_counts: Counter[str] = Counter()
        joint: dict[str, Counter[str]] = defaultdict(Counter)
        per_class_prefixed: Counter[str] = Counter()

        for title, label in pairs:
            sig = extract_leading_prefix_signature(title, rules=rules)
            class_counts[label] += 1
            prefix_counts[sig] += 1
            joint[sig][label] += 1
            if sig != "<NONE>":
                per_class_prefixed[label] += 1

        h_y = _shannon_entropy(list(class_counts.values()))
        h_y_given_p = 0.0
        lookup_correct = 0
        for sig, p_cnt in prefix_counts.items():
            sub_counts = list(joint[sig].values())
            h_y_given_p += (p_cnt / total) * _shannon_entropy(sub_counts)
            lookup_correct += max(sub_counts)

        mi = max(0.0, h_y - h_y_given_p)
        nmi = (mi / h_y) if h_y > 0.0 else 0.0
        majority_acc = max(class_counts.values()) / total
        lookup_acc = lookup_correct / total
        prefixed_total = total - prefix_counts.get("<NONE>", 0)

        return {
            "prefixed_count": prefixed_total,
            "prefix_coverage_rate": round(prefixed_total / total, 4),
            "per_class_prefix_rate": {
                cls: round(per_class_prefixed[cls] / cnt, 4)
                for cls, cnt in sorted(class_counts.items())
            },
            "class_entropy_bits": round(h_y, 4),
            "mutual_information_bits": round(mi, 4),
            "nmi": round(nmi, 4),
            "majority_baseline_accuracy": round(majority_acc, 4),
            "prefix_lookup_accuracy": round(lookup_acc, 4),
            "shortcut_lift": round(lookup_acc - majority_acc, 4),
        }

    before_stats = _compute_side(title_label_pairs)
    after_pairs = [
        (normalize_issue_form_title_prefix(title, rules=rules).normalized_title, label)
        for title, label in title_label_pairs
    ]
    after_stats = _compute_side(after_pairs)

    return {
        "issue_count": n,
        "before": before_stats,
        "after": after_stats,
        "delta": {
            "prefix_coverage_reduction": round(
                before_stats["prefix_coverage_rate"] - after_stats["prefix_coverage_rate"], 4
            ),
            "nmi_reduction": round(before_stats["nmi"] - after_stats["nmi"], 4),
            "shortcut_lift_reduction": round(
                before_stats["shortcut_lift"] - after_stats["shortcut_lift"], 4
            ),
        },
    }
