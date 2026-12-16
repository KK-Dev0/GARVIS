"""Stage C cleaning funnel, structural features, CF5 priority mapping, and Stage E splits."""

from triage.clean.pipeline import CLEANED_CORPUS_SCHEMA, run_t2_cleaning_pipeline
from triage.clean.priority_labels import (
    PriorityLabelMapper,
    PriorityLabelMatch,
    map_priority_labels_strict,
)
from triage.clean.splits import (
    SPLIT_NAMES,
    RepoSplitPlan,
    build_orthogonal_split_assignments,
    freeze_orthogonal_splits,
    plan_repo_partitions,
    verify_split_integrity,
)
from triage.clean.text_features import (
    CleanedIssueRecord,
    StructuralFeatures,
    clean_issue_record,
    collapse_code_fences,
    detect_language_code,
    extract_structural_features,
    mask_urls_mentions_hashes,
    strip_body_template_headers,
)

__all__ = [
    "CLEANED_CORPUS_SCHEMA",
    "CleanedIssueRecord",
    "PriorityLabelMapper",
    "PriorityLabelMatch",
    "RepoSplitPlan",
    "SPLIT_NAMES",
    "StructuralFeatures",
    "build_orthogonal_split_assignments",
    "clean_issue_record",
    "collapse_code_fences",
    "detect_language_code",
    "extract_structural_features",
    "freeze_orthogonal_splits",
    "map_priority_labels_strict",
    "mask_urls_mentions_hashes",
    "plan_repo_partitions",
    "run_t2_cleaning_pipeline",
    "strip_body_template_headers",
    "verify_split_integrity",
]
