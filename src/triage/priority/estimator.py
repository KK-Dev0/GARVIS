"""Creation-Time (`t=0`) Priority Estimator (`P0`–`P3`) with Zero Leakage & Guardrails.

Strictly follows Blueprint v4.0 §5.2, §7, [AUDIT-1.3], [AUDIT-1.4], and `priority_rules.yaml`:
- Allowed features (`t=0` ONLY, 10 exact features):
  `oof_prob_bug`, `oof_prob_feature`, `oof_prob_documentation`, `oof_prob_question`,
  `severity_lexicon_score`, `has_traceback`, `log_line_count`, `reproducibility_score`,
  `security_intent_flag`, `char_len`.
- Fail-closed rejection if ANY forbidden post-creation feature name is passed.
- Trained on approved CF5 weak priority labels (`PriorityLabelMapper`: 12 global + 6 repo-scoped
  aliases, baseline `security` removed) plus optional stratified non-bug `P2`/`P3` weak priors
  strictly inside `train_repos` (`[AUDIT-1.4]`), with an explicit ablation comparing CF5-only vs
  CF5 + non-bug priors and Ordinal Logistic Regression vs LightGBM!
- Zero `pickle` / `joblib`: Ordinal Cumulative Logistic Regression serialized strictly to
  `.safetensors` + `.json`; LightGBM comparator serialized to UTF-8 JSON/text only.
- Deterministic inference guardrails:
  1. Uncorroborated keyword stuffing OR uncorroborated P0 (`< min_corroboration_signals_for_p0`)
     is capped at `P1` (`uncorroborated_keyword_max_level`).
  2. Security intent + technical corroboration (`has_traceback` / `has_code_block` / `CVE-`/`CWE-`
     / `reproducibility_score >= 0.4`) enforces minimum level `P1` (`security_with_trace_min_level`)
     and attaches `"Private Security Advisory Recommended"`.
- Zero direct deterministic `type -> priority` mapping.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from triage import CANONICAL_PRIORITIES
from triage.clean.priority_labels import PriorityLabelMapper
from triage.config import PROJECT_ROOT, PriorityRulesConfig, load_all_configs
from triage.models.dataset import SplitData
from triage.models.serialization import (
    DEFAULT_MANIFEST_PATH,
    load_verified_safetensors_and_json,
    make_logistic_regression,
    save_safetensors_and_json,
    sigmoid,
)
from triage.priority.checklist import (
    detect_security_intent,
    evaluate_completeness_checklist,
    score_severity_lexicon,
)
from triage.security.adversarial import detect_priority_keyword_stuffing

PRIORITY_TO_INDEX: dict[str, int] = {lvl: idx for idx, lvl in enumerate(CANONICAL_PRIORITIES)}
INDEX_TO_PRIORITY: tuple[str, ...] = CANONICAL_PRIORITIES

ALLOWED_T0_FEATURE_ORDER: tuple[str, ...] = (
    "oof_prob_bug",
    "oof_prob_feature",
    "oof_prob_documentation",
    "oof_prob_question",
    "severity_lexicon_score",
    "has_traceback",
    "log_line_count",
    "reproducibility_score",
    "security_intent_flag",
    "char_len",
)


def assert_zero_forbidden_features(
    feature_names: Iterable[str],
    *,
    rules: PriorityRulesConfig | None = None,
) -> None:
    """Fail closed if any forbidden post-creation (`t > 0`) feature is present."""
    cfg = rules or load_all_configs().priority_rules
    provided = set(feature_names)
    forbidden = set(cfg.forbidden_post_creation_features)
    leaked = sorted(provided & forbidden)
    if leaked:
        raise ValueError(f"Forbidden post-creation features detected in priority input: {leaked}")
    unknown = sorted(provided - set(cfg.allowed_t0_features))
    if unknown:
        raise ValueError(f"Undeclared non-t0 features detected in priority input: {unknown}")


def extract_t0_priority_features_single(
    *,
    title: str,
    body: str,
    type_probs: Sequence[float],
    has_traceback: bool,
    has_code_block: bool,
    log_line_count: int,
    char_len: int,
    rules: PriorityRulesConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute strictly creation-time (`t=0`) 10-D feature vector + explainable signals."""
    cfg = rules or load_all_configs().priority_rules
    if len(type_probs) != 4:
        raise ValueError(f"Expected 4 calibrated type probabilities, got {len(type_probs)}")

    combined = f"{title}\n{body}"
    checklist = evaluate_completeness_checklist(
        title,
        body,
        has_traceback=has_traceback,
        has_code_block=has_code_block,
        log_line_count=log_line_count,
        rules=cfg,
    )
    lex = score_severity_lexicon(combined, rules=cfg)
    sec = detect_security_intent(combined, rules=cfg)
    stuffing = detect_priority_keyword_stuffing(
        title,
        body,
        has_traceback=has_traceback,
        has_repro_steps=checklist.items["repro_steps"],
        has_code_block=has_code_block,
        log_line_count=log_line_count,
    )

    # Anti-stuffing feature cap: if uncorroborated keyword stuffing is detected, zero out
    # uncorroborated severity lexicon score so stuffing cannot artificially inflate logits
    effective_lex_score = 0.0 if stuffing.flagged else float(lex.score)

    vec = np.array(
        [
            float(type_probs[0]),
            float(type_probs[1]),
            float(type_probs[2]),
            float(type_probs[3]),
            effective_lex_score,
            1.0 if has_traceback else 0.0,
            float(np.log1p(max(int(log_line_count), 0))),
            float(checklist.reproducibility_score),
            1.0 if sec.flagged else 0.0,
            float(np.log1p(max(int(char_len), 0))),
        ],
        dtype=np.float64,
    )
    diagnostics = {
        "checklist": checklist,
        "severity_lexicon": lex,
        "security_intent": sec,
        "keyword_stuffing": stuffing,
        "has_traceback": bool(has_traceback),
        "has_code_block": bool(has_code_block),
        "log_line_count": int(log_line_count),
        "char_len": int(char_len),
        "corroboration_signals": int(stuffing.corroboration_signals),
    }
    return vec, diagnostics


def build_split_priority_dataset(
    split: SplitData,
    type_probs: np.ndarray,
    *,
    rules: PriorityRulesConfig | None = None,
    priority_mapper: PriorityLabelMapper | None = None,
) -> dict[str, Any]:
    """Extract t=0 priority features, CF5 weak labels, and diagnostics for a frozen split."""
    cfg = rules or load_all_configs().priority_rules
    mapper = priority_mapper or PriorityLabelMapper()

    n = split.size
    x = np.zeros((n, len(ALLOWED_T0_FEATURE_ORDER)), dtype=np.float64)
    y_cf5 = np.full(n, -1, dtype=np.int32)
    stuffing_flags = np.zeros(n, dtype=np.bool_)
    corroboration_counts = np.zeros(n, dtype=np.int32)
    security_flags = np.zeros(n, dtype=np.bool_)
    cve_flags = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        text = split.text_stripped[i]
        title = split.title_stripped[i] or split.title_sanitized[i]
        vec, diag = extract_t0_priority_features_single(
            title=title,
            body=text,
            type_probs=type_probs[i],
            has_traceback=bool(split.has_traceback[i]),
            has_code_block=bool(split.has_code_block[i]),
            log_line_count=int(split.log_line_count[i]),
            char_len=int(split.char_len[i]),
            rules=cfg,
        )
        x[i] = vec
        stuffing_flags[i] = diag["keyword_stuffing"].flagged
        corroboration_counts[i] = diag["corroboration_signals"]
        security_flags[i] = diag["security_intent"].flagged
        cve_flags[i] = any(
            p.startswith(("cve-", "cwe-")) for p in diag["security_intent"].matched_patterns
        )

        match = mapper.map_labels(split.repos[i], split.raw_labels[i])
        if match.canonical_priority is not None:
            y_cf5[i] = PRIORITY_TO_INDEX[match.canonical_priority]

    return {
        "x": x,
        "y_cf5": y_cf5,
        "cf5_mask": y_cf5 >= 0,
        "stuffing_flags": stuffing_flags,
        "corroboration_counts": corroboration_counts,
        "security_flags": security_flags,
        "cve_flags": cve_flags,
        "feature_names": ALLOWED_T0_FEATURE_ORDER,
    }


def apply_priority_guardrails_single(
    raw_probs: np.ndarray,
    *,
    diagnostics: dict[str, Any],
    rules: PriorityRulesConfig | None = None,
) -> dict[str, Any]:
    """Apply Blueprint v4.0 §5.2/§7 deterministic guardrails and build transparent reason tags."""
    cfg = rules or load_all_configs().priority_rules
    probs = np.asarray(raw_probs, dtype=np.float64)
    pred_idx = int(np.argmax(probs))
    original_level = INDEX_TO_PRIORITY[pred_idx]
    applied_guardrails: list[str] = []

    stuffing = diagnostics["keyword_stuffing"]
    sec = diagnostics["security_intent"]
    lex = diagnostics["severity_lexicon"]
    checklist = diagnostics["checklist"]
    corroboration = int(diagnostics["corroboration_signals"])

    # Guardrail 1: Anti-keyword-stuffing & uncorroborated P0 cap (max level = P1)
    max_level_idx = PRIORITY_TO_INDEX[cfg.guardrails.uncorroborated_keyword_max_level]
    if stuffing.flagged and pred_idx < max_level_idx:
        pred_idx = max_level_idx
        applied_guardrails.append("anti_keyword_stuffing_p1_cap")
    elif (
        pred_idx == 0
        and corroboration < cfg.guardrails.min_corroboration_signals_for_p0
        and not sec.flagged
    ):
        pred_idx = max_level_idx
        applied_guardrails.append("uncorroborated_p0_capped_to_p1")

    # Guardrail 2: Security intent + technical corroboration -> floor at P1 + advisory badge
    sec_min_idx = PRIORITY_TO_INDEX[cfg.guardrails.security_with_trace_min_level]
    has_cve_or_cwe = any(p.startswith(("cve-", "cwe-")) for p in sec.matched_patterns)
    sec_corroborated = bool(
        diagnostics["has_traceback"]
        or diagnostics["has_code_block"]
        or checklist.reproducibility_score >= 0.4
        or has_cve_or_cwe
    )
    if sec.flagged and sec_corroborated and pred_idx > sec_min_idx:
        pred_idx = sec_min_idx
        applied_guardrails.append("security_intent_p1_floor")

    final_level = INDEX_TO_PRIORITY[pred_idx]

    # Build top-3 transparent creation-time reason tags
    reasons: list[str] = []
    if sec.flagged:
        reasons.append(f"security_intent:{','.join(sec.matched_patterns[:2])}")
    if diagnostics["has_traceback"]:
        reasons.append("stack_trace_present")
    if lex.critical_hits and not stuffing.flagged:
        reasons.append(f"critical_severity_terms:{','.join(lex.critical_hits[:2])}")
    elif lex.high_hits and not stuffing.flagged:
        reasons.append(f"high_severity_terms:{','.join(lex.high_hits[:2])}")
    if stuffing.flagged:
        reasons.append(
            f"keyword_stuffing_detected(hits={stuffing.urgency_term_hits},corrob={corroboration})"
        )
    if checklist.reproducibility_score >= 0.6:
        reasons.append(f"high_reproducibility({checklist.present_count}/{checklist.total_count})")
    elif checklist.reproducibility_score <= 0.2:
        reasons.append(f"low_reproducibility({checklist.present_count}/{checklist.total_count})")
    if not reasons:
        reasons.append(f"ordinal_t0_model_score({final_level}={probs[pred_idx]:.2f})")

    return {
        "priority": final_level,
        "raw_model_priority": original_level,
        "probabilities": {
            lvl: round(float(probs[i]), 6) for i, lvl in enumerate(INDEX_TO_PRIORITY)
        },
        "applied_guardrails": applied_guardrails,
        "reasons": reasons[:3],
        "security_intent_flagged": bool(sec.flagged),
        "security_advisory_badge": sec.advisory_badge,
        "keyword_stuffing_flagged": bool(stuffing.flagged),
    }


def _apply_guardrails_batch(
    probs: np.ndarray,
    *,
    stuffing_flags: np.ndarray,
    corroboration_counts: np.ndarray,
    security_flags: np.ndarray,
    cve_flags: np.ndarray,
    has_traceback: np.ndarray,
    has_code_block: np.ndarray,
    repro_scores: np.ndarray,
    rules: PriorityRulesConfig,
) -> np.ndarray:
    preds = np.argmax(probs, axis=1).astype(np.int32)
    max_idx = PRIORITY_TO_INDEX[rules.guardrails.uncorroborated_keyword_max_level]
    min_corrob = rules.guardrails.min_corroboration_signals_for_p0
    sec_min = PRIORITY_TO_INDEX[rules.guardrails.security_with_trace_min_level]

    # Anti-stuffing & uncorroborated P0 cap
    cap_mask = (stuffing_flags & (preds < max_idx)) | (
        (preds == 0) & (corroboration_counts < min_corrob) & (~security_flags)
    )
    preds = np.where(cap_mask, max_idx, preds)

    # Security + corroboration P1 floor
    sec_corrob = has_traceback | has_code_block | (repro_scores >= 0.4) | cve_flags
    floor_mask = security_flags & sec_corrob & (preds > sec_min)
    preds = np.where(floor_mask, sec_min, preds)
    return preds.astype(np.int32)


@dataclass
class OrdinalPriorityEstimator:
    """Creation-time Ordinal Cumulative Logistic Regression (`P0 < P1 < P2 < P3`).

    Trains 3 binary cumulative thresholds:
    - `k=0`: `P(y <= P0)`
    - `k=1`: `P(y <= P1)`
    - `k=2`: `P(y <= P2)`
    Enforces monotonicity via cumulative maximum and recovers valid 4-class ordinal
    probabilities strictly via NumPy + `.safetensors` + `.json` (zero pickle).
    """

    coef: np.ndarray  # shape (3, 10)
    intercept: np.ndarray  # shape (3,)
    feature_mean: np.ndarray  # shape (10,)
    feature_scale: np.ndarray  # shape (10,)
    feature_names: tuple[str, ...] = ALLOWED_T0_FEATURE_ORDER
    levels: tuple[str, ...] = CANONICAL_PRIORITIES
    c_reg: float = 1.0
    non_bug_prior_weight: float = 0.35
    seed: int = 42

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (
            np.asarray(x, dtype=np.float64) - self.feature_mean.astype(np.float64)
        ) / self.feature_scale.astype(np.float64)

    @classmethod
    def fit(
        cls,
        x_train_all: np.ndarray,
        y_cf5_train: np.ndarray,
        y_type_train: np.ndarray,
        *,
        feature_names: Sequence[str] = ALLOWED_T0_FEATURE_ORDER,
        include_non_bug_priors: bool = True,
        non_bug_prior_weight: float = 0.35,
        non_bug_prior_cap_per_class: int = 250,
        c_reg: float = 1.0,
        seed: int = 42,
        rules: PriorityRulesConfig | None = None,
    ) -> tuple[OrdinalPriorityEstimator, dict[str, Any]]:
        """Fit ordinal cumulative logistic model strictly on `train_repos` t=0 features."""
        assert_zero_forbidden_features(feature_names, rules=rules)
        rng = np.random.default_rng(seed)

        cf5_idx = np.where(y_cf5_train >= 0)[0]
        if len(cf5_idx) < 20:
            raise ValueError(f"Insufficient CF5 priority labels in train_repos: {len(cf5_idx)}")

        sel_indices: list[int] = cf5_idx.tolist()
        sel_y: list[int] = y_cf5_train[cf5_idx].tolist()
        sel_w: list[float] = [1.0] * len(cf5_idx)
        prior_counts = {"feature_P2": 0, "documentation_P3": 0, "question_P3": 0}

        if include_non_bug_priors and non_bug_prior_weight > 0.0:
            # Blueprint [AUDIT-1.4]: stratified unlabeled non-bug P2/P3 priors strictly inside
            # train_repos (weighted softly at `non_bug_prior_weight` so weak CF5 labels dominate
            # whenever real priority evidence exists, while preventing bug-only selection bias).
            unlabeled_mask = y_cf5_train < 0
            for cls_idx, prior_lvl, key_name in (
                (1, PRIORITY_TO_INDEX["P2"], "feature_P2"),
                (2, PRIORITY_TO_INDEX["P3"], "documentation_P3"),
                (3, PRIORITY_TO_INDEX["P3"], "question_P3"),
            ):
                cand = np.where(unlabeled_mask & (y_type_train == cls_idx))[0]
                if len(cand) > 0:
                    take = min(len(cand), int(non_bug_prior_cap_per_class))
                    chosen = rng.choice(cand, size=take, replace=False)
                    sel_indices.extend(chosen.tolist())
                    sel_y.extend([prior_lvl] * take)
                    sel_w.extend([float(non_bug_prior_weight)] * take)
                    prior_counts[key_name] = int(take)

        x_sub = np.asarray(x_train_all[sel_indices], dtype=np.float64)
        y_sub = np.asarray(sel_y, dtype=np.int32)
        w_sub = np.asarray(sel_w, dtype=np.float64)

        mean = np.mean(x_sub, axis=0)
        std = np.std(x_sub, axis=0)
        scale = np.where(std > 1e-8, std, 1.0)
        x_std = (x_sub - mean) / scale

        # Compute mild inverse-sqrt class weights across P0..P3 for ordinal balance
        class_counts = np.bincount(y_sub, minlength=4).astype(np.float64)
        inv_sqrt = np.sqrt(len(y_sub) / np.maximum(4.0 * class_counts, 1.0))
        inv_sqrt /= np.mean(inv_sqrt)
        sample_weights = w_sub * inv_sqrt[y_sub]

        coefs = np.zeros((3, x_std.shape[1]), dtype=np.float32)
        intercepts = np.zeros((3,), dtype=np.float32)

        for k in range(3):
            y_bin = (y_sub <= k).astype(np.int32)
            clf = make_logistic_regression(
                c_reg=c_reg,
                max_iter=1000,
                seed=seed + k,
            )
            clf.fit(x_std, y_bin, sample_weight=sample_weights)
            coefs[k] = clf.coef_[0].astype(np.float32)
            intercepts[k] = float(clf.intercept_[0])

        model = cls(
            coef=coefs,
            intercept=intercepts,
            feature_mean=mean.astype(np.float32),
            feature_scale=scale.astype(np.float32),
            feature_names=tuple(feature_names),
            c_reg=float(c_reg),
            non_bug_prior_weight=float(non_bug_prior_weight if include_non_bug_priors else 0.0),
            seed=int(seed),
        )
        fit_meta = {
            "cf5_train_count": int(len(cf5_idx)),
            "include_non_bug_priors": bool(include_non_bug_priors),
            "non_bug_prior_weight": float(model.non_bug_prior_weight),
            "non_bug_prior_counts": prior_counts,
            "total_fit_rows": int(len(sel_indices)),
        }
        return model, fit_meta

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict valid ordinal 4-class probabilities `[P(P0), P(P1), P(P2), P(P3)]`."""
        x_std = self._standardize(x)
        cum_logits = (x_std @ self.coef.astype(np.float64).T) + self.intercept.astype(np.float64)[
            np.newaxis, :
        ]
        cum_probs = sigmoid(cum_logits)
        # Enforce strict ordinal monotonicity: P(y<=P0) <= P(y<=P1) <= P(y<=P2) <= 1.0
        c0 = cum_probs[:, 0]
        c1 = np.maximum(c0, cum_probs[:, 1])
        c2 = np.maximum(c1, cum_probs[:, 2])

        p0 = np.clip(c0, 1e-6, 1.0)
        p1 = np.clip(c1 - c0, 1e-6, 1.0)
        p2 = np.clip(c2 - c1, 1e-6, 1.0)
        p3 = np.clip(1.0 - c2, 1e-6, 1.0)
        probs = np.column_stack([p0, p1, p2, p3])
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    def predict_with_guardrails_batch(
        self,
        split_pri_data: dict[str, Any],
        split: SplitData,
        *,
        rules: PriorityRulesConfig | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = rules or load_all_configs().priority_rules
        probs = self.predict_proba(split_pri_data["x"])
        preds = _apply_guardrails_batch(
            probs,
            stuffing_flags=split_pri_data["stuffing_flags"],
            corroboration_counts=split_pri_data["corroboration_counts"],
            security_flags=split_pri_data["security_flags"],
            cve_flags=split_pri_data["cve_flags"],
            has_traceback=split.has_traceback,
            has_code_block=split.has_code_block,
            repro_scores=split_pri_data["x"][:, 7],
            rules=cfg,
        )
        return preds, probs

    def predict_single(
        self,
        *,
        title: str,
        body: str,
        type_probs: Sequence[float],
        has_traceback: bool,
        has_code_block: bool,
        log_line_count: int,
        char_len: int,
        rules: PriorityRulesConfig | None = None,
    ) -> dict[str, Any]:
        cfg = rules or load_all_configs().priority_rules
        vec, diag = extract_t0_priority_features_single(
            title=title,
            body=body,
            type_probs=type_probs,
            has_traceback=has_traceback,
            has_code_block=has_code_block,
            log_line_count=log_line_count,
            char_len=char_len,
            rules=cfg,
        )
        probs = self.predict_proba(vec.reshape(1, -1))[0]
        decision = apply_priority_guardrails_single(probs, diagnostics=diag, rules=cfg)
        decision["completeness"] = diag["checklist"].to_dict()
        return decision

    def save(
        self,
        *,
        weights_path: Path,
        meta_path: Path,
        base_dir: Path = PROJECT_ROOT,
    ) -> tuple[Path, Path]:
        weights = {
            "coef": self.coef.astype(np.float32),
            "intercept": self.intercept.astype(np.float32),
            "feature_mean": self.feature_mean.astype(np.float32),
            "feature_scale": self.feature_scale.astype(np.float32),
        }
        metadata = {
            "model_type": "ordinal_cumulative_logreg_priority",
            "levels": list(self.levels),
            "feature_names": list(self.feature_names),
            "c_reg": self.c_reg,
            "non_bug_prior_weight": self.non_bug_prior_weight,
            "seed": self.seed,
            "zero_post_creation_features": True,
        }
        return save_safetensors_and_json(
            weights=weights,
            metadata=metadata,
            weights_path=weights_path,
            meta_path=meta_path,
            base_dir=base_dir,
        )

    @classmethod
    def load_verified(
        cls,
        *,
        weights_key: str = "priority_ordinal_weights",
        meta_key: str = "priority_ordinal_meta",
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        base_dir: Path = PROJECT_ROOT,
    ) -> OrdinalPriorityEstimator:
        tensors, meta = load_verified_safetensors_and_json(
            weights_key=weights_key,
            meta_key=meta_key,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        assert_zero_forbidden_features(meta["feature_names"])
        return cls(
            coef=np.asarray(tensors["coef"], dtype=np.float32),
            intercept=np.asarray(tensors["intercept"], dtype=np.float32),
            feature_mean=np.asarray(tensors["feature_mean"], dtype=np.float32),
            feature_scale=np.asarray(tensors["feature_scale"], dtype=np.float32),
            feature_names=tuple(meta["feature_names"]),
            levels=tuple(meta["levels"]),
            c_reg=float(meta["c_reg"]),
            non_bug_prior_weight=float(meta["non_bug_prior_weight"]),
            seed=int(meta["seed"]),
        )


def fit_lightgbm_priority_comparator(
    x_train_all: np.ndarray,
    y_cf5_train: np.ndarray,
    y_type_train: np.ndarray,
    *,
    include_non_bug_priors: bool = True,
    non_bug_prior_weight: float = 0.35,
    non_bug_prior_cap_per_class: int = 250,
    seed: int = 42,
) -> Any:
    """Train LightGBM multiclass comparator on identical t=0 features for honest model selection."""
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    cf5_idx = np.where(y_cf5_train >= 0)[0]
    sel_indices = cf5_idx.tolist()
    sel_y = y_cf5_train[cf5_idx].tolist()
    sel_w = [1.0] * len(cf5_idx)

    if include_non_bug_priors and non_bug_prior_weight > 0.0:
        unlabeled_mask = y_cf5_train < 0
        for cls_idx, prior_lvl in (
            (1, PRIORITY_TO_INDEX["P2"]),
            (2, PRIORITY_TO_INDEX["P3"]),
            (3, PRIORITY_TO_INDEX["P3"]),
        ):
            cand = np.where(unlabeled_mask & (y_type_train == cls_idx))[0]
            if len(cand) > 0:
                take = min(len(cand), int(non_bug_prior_cap_per_class))
                chosen = rng.choice(cand, size=take, replace=False)
                sel_indices.extend(chosen.tolist())
                sel_y.extend([prior_lvl] * take)
                sel_w.extend([float(non_bug_prior_weight)] * take)

    x_sub = np.asarray(x_train_all[sel_indices], dtype=np.float32)
    y_sub = np.asarray(sel_y, dtype=np.int32)
    w_sub = np.asarray(sel_w, dtype=np.float64)
    counts = np.bincount(y_sub, minlength=4).astype(np.float64)
    inv_sqrt = np.sqrt(len(y_sub) / np.maximum(4.0 * counts, 1.0))
    inv_sqrt /= np.mean(inv_sqrt)
    sample_w = w_sub * inv_sqrt[y_sub]

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=15,
        subsample_for_bin=10000,
        colsample_bytree=0.9,
        subsample=0.85,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=2,
        verbose=-1,
    )
    clf.fit(x_sub, y_sub, sample_weight=sample_w)
    return clf
