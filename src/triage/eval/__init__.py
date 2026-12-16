"""Evaluation harnesses: S3 Gold Set QWK/Kappa, held-out slices, and Phase 3 metrics."""

from triage.eval.gold_set import (
    BLIND_CSV_COLUMNS,
    compute_cohen_kappa,
    compute_quadratic_weighted_kappa,
    evaluate_blind_reannotation_agreement,
    export_s3_gold_annotation_sheets,
)
from triage.eval.slices import (
    HELD_OUT_EVAL_SPLITS,
    build_linked_duplicate_slice,
    build_non_english_slice,
    parse_explicit_duplicate_refs,
    verify_slice_zero_leakage,
)

__all__ = [
    "BLIND_CSV_COLUMNS",
    "HELD_OUT_EVAL_SPLITS",
    "build_linked_duplicate_slice",
    "build_non_english_slice",
    "compute_cohen_kappa",
    "compute_quadratic_weighted_kappa",
    "evaluate_blind_reannotation_agreement",
    "export_s3_gold_annotation_sheets",
    "parse_explicit_duplicate_refs",
    "verify_slice_zero_leakage",
]
