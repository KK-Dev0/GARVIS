"""Temperature Scaling Calibration & Selective Prediction Abstention (Blueprint v4.0 B6, B7, B9).

Strictly enforces split hygiene:
- Temperature scalar `T > 0` is fit EXCLUSIVELY on `val_cal` by minimizing cross-entropy (NLL).
- Abstention threshold `tau` is selected EXCLUSIVELY on `val_cal` (never `test_repos` or
  `test_temporal`) targeting `>= 90%` accepted precision (`configs/train.yaml`), with honest
  reporting if the target is or is not met on held-out test splits.
- Supports secondary class surfacing (`P(2nd) >= 0.25`, Blueprint §3 A3) and non-English
  abstention penalty (`+0.15` stricter threshold / `"Non-English -> Human Review"`, §3 B9).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from triage import CANONICAL_CLASSES
from triage.config import PROJECT_ROOT
from triage.models.serialization import DEFAULT_MANIFEST_PATH, log_softmax, softmax
from triage.security.manifest import assert_safe_artifact_path, verify_single_artifact


def compute_nll(logits: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> float:
    """Negative log-likelihood (cross-entropy) of temperature-scaled logits."""
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    ls = log_softmax(scaled)
    y = np.asarray(y_true, dtype=np.int64)
    return float(-np.mean(ls[np.arange(len(y)), y]))


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Multi-class Brier score: mean squared error between probability vector and one-hot label."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    logits: np.ndarray | None = None,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE, MCE, Brier score, NLL, and reliability-diagram bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    correct = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n_total = max(len(y), 1)
    bins_report: list[dict[str, Any]] = []

    for b_idx in range(n_bins):
        lo = float(bin_edges[b_idx])
        hi = float(bin_edges[b_idx + 1])
        if b_idx == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(correct[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (cnt / n_total) * gap
            mce = max(mce, gap)
        else:
            avg_conf = None
            avg_acc = None
            gap = None
        bins_report.append(
            {
                "bin_index": b_idx,
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "count": cnt,
                "avg_confidence": round(avg_conf, 6) if avg_conf is not None else None,
                "avg_accuracy": round(avg_acc, 6) if avg_acc is not None else None,
                "abs_gap": round(gap, 6) if gap is not None else None,
            }
        )

    if logits is not None:
        nll = compute_nll(logits, y, temperature=temperature)
    else:
        clipped = np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)
        nll = float(-np.mean(np.log(clipped)))

    return {
        "n_samples": int(len(y)),
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "brier_score": round(compute_brier_score(p, y), 6),
        "nll": round(float(nll), 6),
        "mean_confidence": round(float(np.mean(confidences)), 6),
        "accuracy": round(float(np.mean(correct)), 6),
        "n_bins": int(n_bins),
        "reliability_bins": bins_report,
    }


def evaluate_selective_prediction(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    threshold: float,
    lang_codes: Sequence[str] | None = None,
    non_english_penalty: float = 0.15,
) -> dict[str, Any]:
    """Measure coverage, accepted precision/Macro-F1, and abstained accuracy at `threshold`."""
    from sklearn.metrics import f1_score

    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)

    if lang_codes is not None:
        is_non_en = np.array(
            [str(code).lower() not in ("en", "unknown", "") for code in lang_codes],
            dtype=np.bool_,
        )
        effective_conf = np.where(is_non_en, confidences - float(non_english_penalty), confidences)
    else:
        is_non_en = np.zeros(len(y), dtype=np.bool_)
        effective_conf = confidences

    accepted_mask = effective_conf >= float(threshold)
    abstained_mask = ~accepted_mask

    n_total = len(y)
    n_accepted = int(np.sum(accepted_mask))
    n_abstained = int(np.sum(abstained_mask))
    coverage = n_accepted / float(max(n_total, 1))

    if n_accepted > 0:
        acc_y = y[accepted_mask]
        acc_pred = preds[accepted_mask]
        accepted_precision = float(np.mean(acc_pred == acc_y))
        present_labels = sorted(set(acc_y.tolist()) | set(acc_pred.tolist()))
        accepted_macro_f1 = float(
            f1_score(acc_y, acc_pred, labels=present_labels, average="macro", zero_division=0)
        )
    else:
        accepted_precision = None
        accepted_macro_f1 = None

    if n_abstained > 0:
        abstained_accuracy = float(np.mean(preds[abstained_mask] == y[abstained_mask]))
    else:
        abstained_accuracy = None

    # Top-2 accuracy & secondary-class coverage (Blueprint §3 A3: P(2nd) >= 0.25)
    sorted_idx = np.argsort(-p, axis=1)
    top2_hits = (sorted_idx[:, 0] == y) | (sorted_idx[:, 1] == y)
    top2_accuracy = float(np.mean(top2_hits))
    second_probs = p[np.arange(n_total), sorted_idx[:, 1]]
    secondary_triggered = int(np.sum(second_probs >= 0.25))

    return {
        "threshold": round(float(threshold), 4),
        "n_total": n_total,
        "n_accepted": n_accepted,
        "n_abstained": n_abstained,
        "coverage": round(coverage, 6),
        "abstention_rate": round(1.0 - coverage, 6),
        "accepted_precision": (
            round(accepted_precision, 6) if accepted_precision is not None else None
        ),
        "accepted_macro_f1": (
            round(accepted_macro_f1, 6) if accepted_macro_f1 is not None else None
        ),
        "abstained_accuracy": (
            round(abstained_accuracy, 6) if abstained_accuracy is not None else None
        ),
        "meets_90pct_precision_target": (
            bool(accepted_precision >= 0.90) if accepted_precision is not None else False
        ),
        "top2_accuracy": round(top2_accuracy, 6),
        "secondary_class_rate_ge_025": round(secondary_triggered / float(max(n_total, 1)), 6),
        "non_english_count": int(np.sum(is_non_en)),
        "non_english_abstained_count": int(np.sum(is_non_en & abstained_mask)),
    }


def compute_coverage_precision_curve(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    lang_codes: Sequence[str] | None = None,
    non_english_penalty: float = 0.15,
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate selective precision and coverage across a clean grid of confidence thresholds."""
    grid = (
        list(thresholds)
        if thresholds is not None
        else [round(0.30 + 0.05 * i, 2) for i in range(14)]
    )
    return [
        evaluate_selective_prediction(
            probs,
            y_true,
            threshold=tau,
            lang_codes=lang_codes,
            non_english_penalty=non_english_penalty,
        )
        for tau in grid
    ]


@dataclass(frozen=True)
class TemperatureCalibrator:
    """Single-parameter Temperature Scaling + Selective Abstention fit strictly on `val_cal`."""

    temperature: float
    abstention_threshold: float
    target_accepted_precision: float = 0.90
    secondary_class_min_probability: float = 0.25
    non_english_abstention_penalty: float = 0.15
    target_achieved_on_val_cal: bool = False
    val_cal_accepted_precision: float | None = None
    val_cal_coverage: float = 0.0
    fit_split: str = "val_cal"
    model_key: str = ""
    classes: tuple[str, ...] = CANONICAL_CLASSES

    @classmethod
    def fit(
        cls,
        logits_val_cal: np.ndarray,
        y_val_cal: np.ndarray,
        *,
        lang_codes_val_cal: Sequence[str] | None = None,
        target_accepted_precision: float = 0.90,
        secondary_class_min_probability: float = 0.25,
        non_english_abstention_penalty: float = 0.15,
        min_coverage_for_target: float = 0.05,
        model_key: str = "",
    ) -> TemperatureCalibrator:
        """Optimize temperature `T` and abstention threshold `tau` strictly on `val_cal`."""
        logits = np.asarray(logits_val_cal, dtype=np.float64)
        y = np.asarray(y_val_cal, dtype=np.int64)
        if logits.ndim != 2 or logits.shape[0] != len(y):
            raise ValueError("logits_val_cal shape mismatch against y_val_cal.")

        # Optimize log(T) for strict positivity and smooth convexity
        res = minimize_scalar(
            lambda log_t: compute_nll(logits, y, temperature=float(np.exp(log_t))),
            bounds=(-3.0, 2.5),
            method="bounded",
        )
        best_t = float(np.exp(res.x))
        cal_probs = softmax(logits / best_t)

        # Sweep fine threshold grid strictly on val_cal to find lowest tau meeting target precision
        candidates = [round(0.40 + 0.01 * i, 2) for i in range(59)]  # 0.40 .. 0.98
        selected_tau: float | None = None
        selected_prec: float | None = None
        selected_cov = 0.0
        target_achieved = False

        best_fallback_tau = 0.70
        best_fallback_prec = -1.0
        best_fallback_cov = 0.0

        for tau in candidates:
            stats = evaluate_selective_prediction(
                cal_probs,
                y,
                threshold=tau,
                lang_codes=lang_codes_val_cal,
                non_english_penalty=non_english_abstention_penalty,
            )
            prec = stats["accepted_precision"]
            cov = float(stats["coverage"])
            if prec is None or cov < min_coverage_for_target:
                continue
            if prec >= target_accepted_precision and selected_tau is None:
                selected_tau = tau
                selected_prec = float(prec)
                selected_cov = cov
                target_achieved = True
                break
            if prec > best_fallback_prec:
                best_fallback_prec = float(prec)
                best_fallback_tau = tau
                best_fallback_cov = cov

        if selected_tau is None:
            selected_tau = best_fallback_tau
            selected_prec = best_fallback_prec if best_fallback_prec >= 0 else None
            selected_cov = best_fallback_cov

        return cls(
            temperature=round(best_t, 6),
            abstention_threshold=round(float(selected_tau), 4),
            target_accepted_precision=float(target_accepted_precision),
            secondary_class_min_probability=float(secondary_class_min_probability),
            non_english_abstention_penalty=float(non_english_abstention_penalty),
            target_achieved_on_val_cal=target_achieved,
            val_cal_accepted_precision=round(selected_prec, 6)
            if selected_prec is not None
            else None,
            val_cal_coverage=round(selected_cov, 6),
            model_key=model_key,
        )

    def calibrate_logits(self, logits: np.ndarray) -> np.ndarray:
        return softmax(np.asarray(logits, dtype=np.float64) / max(self.temperature, 1e-6))

    def decide_single(
        self,
        logits: np.ndarray,
        *,
        lang_code: str = "en",
    ) -> dict[str, Any]:
        """Produce calibrated probabilities, secondary class (`>= 0.25`), and abstention flag."""
        probs = self.calibrate_logits(np.asarray(logits, dtype=np.float64).reshape(1, -1))[0]
        order = np.argsort(-probs)
        primary_idx = int(order[0])
        secondary_idx = int(order[1])
        primary_prob = float(probs[primary_idx])
        secondary_prob = float(probs[secondary_idx])

        is_non_en = str(lang_code).lower() not in ("en", "unknown", "")
        effective_conf = primary_prob - (self.non_english_abstention_penalty if is_non_en else 0.0)
        abstained = effective_conf < self.abstention_threshold

        reasons: list[str] = []
        if is_non_en:
            reasons.append("Non-English -> Human Review")
        if abstained:
            reasons.append(
                f"Effective confidence {effective_conf:.3f} "
                f"< threshold {self.abstention_threshold:.2f}"
            )

        return {
            "primary_class": self.classes[primary_idx],
            "primary_probability": round(primary_prob, 6),
            "secondary_class": (
                self.classes[secondary_idx]
                if secondary_prob >= self.secondary_class_min_probability
                else None
            ),
            "secondary_probability": round(secondary_prob, 6),
            "probabilities": {
                cls_name: round(float(probs[i]), 6) for i, cls_name in enumerate(self.classes)
            },
            "effective_confidence": round(float(effective_conf), 6),
            "abstained": bool(abstained),
            "needs_human_review": bool(abstained or is_non_en),
            "non_english_flag": bool(is_non_en),
            "review_reasons": reasons,
        }

    def save(self, path: Path, *, base_dir: Path = PROJECT_ROOT) -> Path:
        safe_path = assert_safe_artifact_path(path, base_dir=base_dir)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "artifact_type": "temperature_calibrator",
            "temperature": self.temperature,
            "abstention_threshold": self.abstention_threshold,
            "target_accepted_precision": self.target_accepted_precision,
            "secondary_class_min_probability": self.secondary_class_min_probability,
            "non_english_abstention_penalty": self.non_english_abstention_penalty,
            "target_achieved_on_val_cal": self.target_achieved_on_val_cal,
            "val_cal_accepted_precision": self.val_cal_accepted_precision,
            "val_cal_coverage": self.val_cal_coverage,
            "fit_split": self.fit_split,
            "model_key": self.model_key,
            "classes": list(self.classes),
        }
        safe_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return safe_path

    @classmethod
    def load_verified(
        cls,
        *,
        artifact_key: str = "primary_calibrator",
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        base_dir: Path = PROJECT_ROOT,
    ) -> TemperatureCalibrator:
        path = verify_single_artifact(artifact_key, manifest_path=manifest_path, base_dir=base_dir)
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            temperature=float(raw["temperature"]),
            abstention_threshold=float(raw["abstention_threshold"]),
            target_accepted_precision=float(raw["target_accepted_precision"]),
            secondary_class_min_probability=float(raw["secondary_class_min_probability"]),
            non_english_abstention_penalty=float(raw["non_english_abstention_penalty"]),
            target_achieved_on_val_cal=bool(raw["target_achieved_on_val_cal"]),
            val_cal_accepted_precision=(
                float(raw["val_cal_accepted_precision"])
                if raw.get("val_cal_accepted_precision") is not None
                else None
            ),
            val_cal_coverage=float(raw["val_cal_coverage"]),
            fit_split=str(raw["fit_split"]),
            model_key=str(raw.get("model_key", "")),
            classes=tuple(raw["classes"]),
        )
