"""Stage C (BP-10) cleaning funnel, structural feature extraction, masking, and trace collapse."""

from triage.clean.pipeline import CLEANED_CORPUS_SCHEMA, run_t2_cleaning_pipeline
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
    "StructuralFeatures",
    "clean_issue_record",
    "collapse_code_fences",
    "detect_language_code",
    "extract_structural_features",
    "mask_urls_mentions_hashes",
    "run_t2_cleaning_pipeline",
    "strip_body_template_headers",
]
