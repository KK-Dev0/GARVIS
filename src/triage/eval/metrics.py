"""Evaluation Metrics, Statistical Hypothesis Tests & Error Taxonomy (Blueprint v4.0 B2, B4, B10).

Implements:
- Accuracy, Macro-F1, Weighted-F1, Top-2 Accuracy, per-class Precision/Recall/F1/support,
  normalized & raw confusion matrices.
- Per-repository Macro-F1 and explicit **worst-repository Macro-F1** (`Blueprint §3 B4`).
- Quadratic Weighted Kappa (`QWK`) and P0/P1 recall for ordinal priority evaluation.
- 1,000-sample paired bootstrap 95% confidence intervals and one-sided/two-sided p-values.
- Exact / continuity-corrected McNemar's test comparing models against M1 (`Blueprint §3 B10`).
- Deterministic 50-error taxonomy summary for error analysis reporting.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from triage import CANONICAL_CLASSES, CANONICAL_PRIORITIES


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    probs: np.ndarray | None = None,
    labels: Sequence[str] = CANONICAL_CLASSES,
) -> dict[str, Any]:
    """Compute complete multi-class metrics & confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    label_ids = list(range(len(labels)))

    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=label_ids, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=label_ids, average="weighted", zero_division=0))
    prec, rec, f1s, supp = precision_recall_fscore_support(
        yt, yp, labels=label_ids, average=None, zero_division=0
    )
    cm = confusion_matrix(yt, yp, labels=label_ids)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    per_class: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(labels):
        per_class[name] = {
            "precision": round(float(prec[idx]), 6),
            "recall": round(float(rec[idx]), 6),
            "f1": round(float(f1s[idx]), 6),
            "support": int(supp[idx]),
        }

    top2_acc: float | None = None
    if probs is not None and len(yt) > 0:
        p = np.asarray(probs, dtype=np.float64)
        top2 = np.argsort(-p, axis=1)[:, :2]
        top2_acc = round(float(np.mean((top2[:, 0] == yt) | (top2[:, 1] == yt))), 6)

    return {
        "n_samples": int(len(yt)),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "top2_accuracy": top2_acc,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "counts": cm.tolist(),
            "row_normalized": [[round(float(x), 4) for x in row] for row in cm_norm],
        },
    }


def compute_per_repo_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    repos: Sequence[str],
    *,
    labels: Sequence[str] = CANONICAL_CLASSES,
    min_samples_for_worst: int = 20,
) -> dict[str, Any]:
    """Compute per-repository accuracy & Macro-F1 plus explicit worst-repo Macro-F1."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    repo_arr = np.asarray(list(repos))
    unique_repos = sorted(set(repo_arr.tolist()))

    per_repo: dict[str, dict[str, Any]] = {}
    eligible_scores: list[tuple[float, str]] = []

    for repo in unique_repos:
        mask = repo_arr == repo
        r_yt = yt[mask]
        r_yp = yp[mask]
        present = sorted(set(r_yt.tolist()))
        r_acc = float(accuracy_score(r_yt, r_yp))
        r_macro_present = float(
            f1_score(r_yt, r_yp, labels=present, average="macro", zero_division=0)
        )
        r_macro_4 = float(
            f1_score(r_yt, r_yp, labels=list(range(len(labels))), average="macro", zero_division=0)
        )
        per_repo[repo] = {
            "n_samples": int(len(r_yt)),
            "classes_present": [labels[i] for i in present],
            "accuracy": round(r_acc, 6),
            "macro_f1_present_classes": round(r_macro_present, 6),
            "macro_f1_all_4_classes": round(r_macro_4, 6),
        }
        if len(r_yt) >= min_samples_for_worst:
            eligible_scores.append((r_macro_present, repo))

    eligible_scores.sort(key=lambda item: item[0])
    worst_repo = eligible_scores[0][1] if eligible_scores else None
    worst_macro_f1 = round(eligible_scores[0][0], 6) if eligible_scores else None
    mean_repo_macro_f1 = (
        round(float(np.mean([sc for sc, _ in eligible_scores])), 6) if eligible_scores else None
    )

    return {
        "repo_count": len(unique_repos),
        "eligible_repo_count_ge_min": len(eligible_scores),
        "min_samples_for_worst": min_samples_for_worst,
        "worst_repo": worst_repo,
        "worst_repo_macro_f1": worst_macro_f1,
        "mean_repo_macro_f1": mean_repo_macro_f1,
        "per_repo": per_repo,
    }


def compute_priority_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    levels: Sequence[str] = CANONICAL_PRIORITIES,
) -> dict[str, Any]:
    """Compute ordinal priority metrics: Macro-F1, Weighted-F1, QWK, P0/P1 recall, per-level."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    base = compute_classification_metrics(yt, yp, labels=levels)

    # Present-class Macro-F1 (important when a split like val_select has 0 P2 labels)
    present_ids = sorted(set(yt.tolist()))
    macro_f1_present = float(f1_score(yt, yp, labels=present_ids, average="macro", zero_division=0))

    # Quadratic Weighted Kappa
    if len(set(yt.tolist())) >= 2 and len(set(yp.tolist())) >= 2:
        qwk = float(cohen_kappa_score(yt, yp, labels=list(range(len(levels))), weights="quadratic"))
    else:
        qwk = 0.0

    # Combined urgent recall (P0 or P1 true -> predicted P0 or P1) & exact P0/P1 recall
    p0_mask = yt == 0
    p1_mask = yt == 1
    p0_p1_mask = (yt == 0) | (yt == 1)
    p0_recall = float(np.mean(yp[p0_mask] == 0)) if np.any(p0_mask) else None
    p1_recall = float(np.mean(yp[p1_mask] == 1)) if np.any(p1_mask) else None
    p0_p1_combined_recall = (
        float(np.mean((yp[p0_p1_mask] == 0) | (yp[p0_p1_mask] == 1)))
        if np.any(p0_p1_mask)
        else None
    )
    mae = float(np.mean(np.abs(yt - yp)))

    base["present_levels"] = [levels[i] for i in present_ids]
    base["macro_f1_present_levels"] = round(macro_f1_present, 6)
    base["qwk"] = round(qwk, 6)
    base["ordinal_mae"] = round(mae, 6)
    base["p0_recall"] = round(p0_recall, 6) if p0_recall is not None else None
    base["p1_recall"] = round(p1_recall, 6) if p1_recall is not None else None
    base["p0_p1_combined_recall"] = (
        round(p0_p1_combined_recall, 6) if p0_p1_combined_recall is not None else None
    )
    return base


def _fast_macro_f1_4(yt: np.ndarray, yp: np.ndarray, num_classes: int = 4) -> float:
    """Fast vectorized Macro-F1 across 4 fixed classes for 1,000-sample bootstrap."""
    f1_sum = 0.0
    for c in range(num_classes):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_sum += (2.0 * tp) / float(denom)
    return f1_sum / float(num_classes)


def paired_bootstrap_macro_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    num_classes: int = 4,
) -> dict[str, Any]:
    """1,000-sample paired bootstrap testing whether Model A beats Model B on Macro-F1.

    Returns point estimates, 95% CIs for A, B, and `(A - B)`, plus one-sided `p_value`
    for `H1: Macro-F1(A) > Macro-F1(B)` (`p = P(delta_boot <= 0)`).
    """
    yt = np.asarray(y_true, dtype=np.int32)
    pa = np.asarray(pred_a, dtype=np.int32)
    pb = np.asarray(pred_b, dtype=np.int32)
    n = len(yt)
    if n == 0:
        raise ValueError("Cannot bootstrap empty label array.")

    point_a = _fast_macro_f1_4(yt, pa, num_classes=num_classes)
    point_b = _fast_macro_f1_4(yt, pb, num_classes=num_classes)
    point_diff = point_a - point_b

    # Vectorized multinomial counts over confusion-pair buckets for exact, fast bootstrap:
    # Each example belongs to a triple (y_true, pred_a, pred_b) -> at most 4*4*4 = 64 buckets!
    bucket_ids = (yt * num_classes + pa) * num_classes + pb
    n_buckets = num_classes**3
    bucket_probs = np.bincount(bucket_ids, minlength=n_buckets).astype(np.float64) / float(n)

    # Precompute bucket indicators for TP/FP/FN of A and B per class
    b_y = np.arange(n_buckets) // (num_classes * num_classes)
    b_a = (np.arange(n_buckets) // num_classes) % num_classes
    b_b = np.arange(n_buckets) % num_classes

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, bucket_probs, size=n_bootstrap)  # (B, 64)

    f1_a = np.zeros(n_bootstrap, dtype=np.float64)
    f1_b = np.zeros(n_bootstrap, dtype=np.float64)
    for c in range(num_classes):
        tp_a = np.sum(draws[:, (b_y == c) & (b_a == c)], axis=1)
        fp_a = np.sum(draws[:, (b_y != c) & (b_a == c)], axis=1)
        fn_a = np.sum(draws[:, (b_y == c) & (b_a != c)], axis=1)
        den_a = 2.0 * tp_a + fp_a + fn_a
        f1_a += np.where(den_a > 0, (2.0 * tp_a) / np.maximum(den_a, 1.0), 0.0)

        tp_b = np.sum(draws[:, (b_y == c) & (b_b == c)], axis=1)
        fp_b = np.sum(draws[:, (b_y != c) & (b_b == c)], axis=1)
        fn_b = np.sum(draws[:, (b_y == c) & (b_b != c)], axis=1)
        den_b = 2.0 * tp_b + fp_b + fn_b
        f1_b += np.where(den_b > 0, (2.0 * tp_b) / np.maximum(den_b, 1.0), 0.0)

    f1_a /= float(num_classes)
    f1_b /= float(num_classes)
    diffs = f1_a - f1_b

    # One-sided bootstrap p-value with +1 smoothing to avoid exact 0 reporting artifacts
    p_one_sided = float((np.sum(diffs <= 0.0) + 1) / float(n_bootstrap + 1))

    return {
        "n_samples": n,
        "n_bootstrap": int(n_bootstrap),
        "macro_f1_a": round(point_a, 6),
        "macro_f1_a_ci95": [
            round(float(np.percentile(f1_a, 2.5)), 6),
            round(float(np.percentile(f1_a, 97.5)), 6),
        ],
        "macro_f1_b": round(point_b, 6),
        "macro_f1_b_ci95": [
            round(float(np.percentile(f1_b, 2.5)), 6),
            round(float(np.percentile(f1_b, 97.5)), 6),
        ],
        "delta_a_minus_b": round(point_diff, 6),
        "delta_ci95": [
            round(float(np.percentile(diffs, 2.5)), 6),
            round(float(np.percentile(diffs, 97.5)), 6),
        ],
        "p_value_a_beats_b": round(p_one_sided, 6),
        "significant_at_005": bool(point_diff > 0.0 and p_one_sided < 0.05),
    }


def mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar's test comparing correctness of Model A vs Model B."""
    yt = np.asarray(y_true, dtype=np.int64)
    a_ok = np.asarray(pred_a, dtype=np.int64) == yt
    b_ok = np.asarray(pred_b, dtype=np.int64) == yt

    n_both_right = int(np.sum(a_ok & b_ok))
    n_both_wrong = int(np.sum((~a_ok) & (~b_ok)))
    n_a_only = int(np.sum(a_ok & (~b_ok)))
    n_b_only = int(np.sum((~a_ok) & b_ok))
    discordant = n_a_only + n_b_only

    if discordant == 0:
        p_val = 1.0
        chi2_stat = 0.0
    else:
        p_val = float(binomtest(n_a_only, discordant, p=0.5, alternative="two-sided").pvalue)
        chi2_stat = float(((abs(n_a_only - n_b_only) - 1.0) ** 2) / float(discordant))

    return {
        "n_both_correct": n_both_right,
        "n_both_wrong": n_both_wrong,
        "n_a_only_correct": n_a_only,
        "n_b_only_correct": n_b_only,
        "discordant_pairs": discordant,
        "chi2_continuity_corrected": round(chi2_stat, 4),
        "p_value_exact_two_sided": float(p_val),
        "significant_at_005": bool(p_val < 0.05),
    }


def build_50_error_taxonomy(
    *,
    record_uids: Sequence[str],
    repos: Sequence[str],
    titles: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    lang_codes: Sequence[str],
    char_lens: np.ndarray,
    has_traceback: np.ndarray,
    max_errors: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample up to 50 misclassified issues deterministically and categorize failure modes."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    wrong_idxs = np.where(yt != yp)[0]
    if len(wrong_idxs) == 0:
        return {"total_errors": 0, "sampled_count": 0, "taxonomy_counts": {}, "samples": []}

    rng = np.random.default_rng(seed)
    take = min(len(wrong_idxs), int(max_errors))
    chosen = sorted(rng.choice(wrong_idxs, size=take, replace=False).tolist())

    cat_counts: Counter[str] = Counter()
    pair_counts: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []

    for idx in chosen:
        t_lbl = CANONICAL_CLASSES[int(yt[idx])]
        p_lbl = CANONICAL_CLASSES[int(yp[idx])]
        conf = float(np.max(probs[idx]))
        true_p = float(probs[idx, int(yt[idx])])
        lang = str(lang_codes[idx])
        clen = int(char_lens[idx])
        tb = bool(has_traceback[idx])

        # Deterministic failure-mode bucket
        if lang not in ("en", "unknown", ""):
            bucket = "non_english_shift"
        elif clen < 80:
            bucket = "ultra_short_low_context"
        elif true_p >= 0.25:
            bucket = "mixed_intent_top2_boundary"
        elif conf >= 0.80:
            bucket = "high_confidence_label_or_domain_shift"
        elif tb and t_lbl != "bug" and p_lbl == "bug":
            bucket = "traceback_in_non_bug_issue"
        else:
            bucket = "general_semantic_ambiguity"

        cat_counts[bucket] += 1
        pair_counts[f"{t_lbl} -> {p_lbl}"] += 1
        samples.append(
            {
                "record_uid": str(record_uids[idx]),
                "repo_full_name": str(repos[idx]),
                "title_excerpt": str(titles[idx])[:120],
                "true_label": t_lbl,
                "pred_label": p_lbl,
                "pred_confidence": round(conf, 4),
                "true_class_prob": round(true_p, 4),
                "lang_code": lang,
                "char_len": clen,
                "has_traceback": tb,
                "error_bucket": bucket,
            }
        )

    return {
        "total_errors": int(len(wrong_idxs)),
        "sampled_count": len(samples),
        "taxonomy_counts": dict(cat_counts.most_common()),
        "confusion_pair_counts": dict(pair_counts.most_common()),
        "samples": samples,
    }
