"""M4 5-Fold GroupKFold OOF Stacking Meta-Learner (Blueprint v4.0 §7, [AUDIT-1.3]).

Strictly enforces:
- 5-fold `GroupKFold` grouped by `repo_full_name` strictly inside `train_repos` so no
  repository ever appears in both training and OOF prediction within any fold.
- Concatenates leak-free OOF class probabilities from M1 + M2 (+ M3 when available) with
  standardized `t=0` structural features (`has_traceback`, `has_code_block`,
  `log1p(log_line_count)`, `log1p(char_len)`).
- Retention gate: retained ONLY if M4 beats the strongest base model on `val_select`
  Macro-F1 with `p < 0.05` via 1,000-sample paired bootstrap (`configs/train.yaml`).
- Zero `pickle` / `joblib`: serialized strictly via `.safetensors` + `.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from triage import CANONICAL_CLASSES
from triage.config import PROJECT_ROOT
from triage.models.dataset import SplitData
from triage.models.m1_tfidf import M1TfidfLogReg
from triage.models.m2_bge_linear import M2BgeLinear
from triage.models.serialization import (
    DEFAULT_MANIFEST_PATH,
    compute_class_weights,
    load_verified_safetensors_and_json,
    make_logistic_regression,
    save_safetensors_and_json,
    softmax,
)


@dataclass(frozen=True)
class OofGenerationResult:
    """Strictly leak-free 5-fold GroupKFold OOF logits & probabilities on `train_repos`."""

    m1_oof_logits: np.ndarray
    m1_oof_probs: np.ndarray
    m2_oof_logits: np.ndarray
    m2_oof_probs: np.ndarray
    fold_assignments: np.ndarray
    cv_folds: int


def generate_group_kfold_oof(
    train_split: SplitData,
    *,
    cv_folds: int = 5,
    m1_c_reg: float = 1.0,
    m2_c_reg: float = 1.0,
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
    max_word_features: int = 25000,
    max_char_features: int = 25000,
    class_weight_mode: str = "inverse_sqrt",
    text_column: str = "text_stripped",
    seed: int = 42,
) -> OofGenerationResult:
    """Compute leak-free 5-fold GroupKFold OOF predictions strictly inside `train_repos`."""
    n = train_split.size
    n_classes = len(CANONICAL_CLASSES)
    texts = train_split.get_texts(text_column)
    groups = np.asarray(train_split.repos)
    y = train_split.y

    unique_repos = len(set(train_split.repos))
    effective_folds = min(int(cv_folds), unique_repos)
    if effective_folds < 2:
        raise ValueError(f"GroupKFold requires >= 2 repos, got {unique_repos}.")

    gkf = GroupKFold(n_splits=effective_folds)
    m1_oof_logits = np.zeros((n, n_classes), dtype=np.float64)
    m2_oof_logits = np.zeros((n, n_classes), dtype=np.float64)
    fold_ids = np.full(n, -1, dtype=np.int32)

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(n), y, groups)):
        tr_repos = set(groups[tr_idx].tolist())
        va_repos = set(groups[va_idx].tolist())
        if tr_repos & va_repos:
            raise RuntimeError(f"GroupKFold repo leakage in fold {fold_idx}!")

        tr_texts = [texts[int(i)] for i in tr_idx]
        va_texts = [texts[int(i)] for i in va_idx]
        y_tr = y[tr_idx]

        # Fit M1 vectorizer & classifier STRICTLY inside fold training rows
        m1_fold = M1TfidfLogReg.fit(
            tr_texts,
            y_tr,
            word_ngram_range=word_ngram_range,
            char_ngram_range=char_ngram_range,
            max_word_features=max_word_features,
            max_char_features=max_char_features,
            class_weight_mode=class_weight_mode,
            c_reg=m1_c_reg,
            seed=seed,
            text_column=text_column,
        )
        m1_oof_logits[va_idx] = m1_fold.predict_logits(va_texts)

        # Fit M2 linear head STRICTLY inside fold training rows
        m2_fold = M2BgeLinear.fit(
            train_split.embeddings[tr_idx],
            y_tr,
            c_reg=m2_c_reg,
            class_weight_mode=class_weight_mode,
            seed=seed,
            text_column=text_column,
        )
        m2_oof_logits[va_idx] = m2_fold.predict_logits_from_embeddings(
            train_split.embeddings[va_idx]
        )
        fold_ids[va_idx] = fold_idx

    if np.any(fold_ids < 0):
        raise RuntimeError("Incomplete GroupKFold OOF coverage detected.")

    return OofGenerationResult(
        m1_oof_logits=m1_oof_logits,
        m1_oof_probs=softmax(m1_oof_logits),
        m2_oof_logits=m2_oof_logits,
        m2_oof_probs=softmax(m2_oof_logits),
        fold_assignments=fold_ids,
        cv_folds=effective_folds,
    )


@dataclass
class M4OofStacker:
    """Blueprint v4.0 M4: GroupKFold OOF Stacking Meta-Learner (`M1 + M2 + t=0 structural`)."""

    coef: np.ndarray
    intercept: np.ndarray
    struct_mean: np.ndarray
    struct_scale: np.ndarray
    base_models: tuple[str, ...] = ("m1_tfidf", "m2_bge_small")
    c_reg: float = 1.0
    class_weight_mode: str = "inverse_sqrt"
    seed: int = 42
    classes: tuple[str, ...] = CANONICAL_CLASSES

    def _build_features(
        self,
        m1_probs: np.ndarray,
        m2_probs: np.ndarray,
        struct_raw: np.ndarray,
    ) -> np.ndarray:
        scaled_struct = (struct_raw.astype(np.float64) - self.struct_mean) / self.struct_scale
        return np.hstack(
            [
                np.asarray(m1_probs, dtype=np.float64),
                np.asarray(m2_probs, dtype=np.float64),
                scaled_struct,
            ]
        )

    @classmethod
    def fit(
        cls,
        m1_oof_probs: np.ndarray,
        m2_oof_probs: np.ndarray,
        struct_train: np.ndarray,
        y_train: np.ndarray,
        *,
        c_reg: float = 1.0,
        class_weight_mode: str = "inverse_sqrt",
        seed: int = 42,
    ) -> M4OofStacker:
        """Fit meta-learner strictly on GroupKFold OOF probabilities + train structural stats."""
        s_raw = np.asarray(struct_train, dtype=np.float64)
        mean = np.mean(s_raw, axis=0)
        std = np.std(s_raw, axis=0)
        scale = np.where(std > 1e-8, std, 1.0)

        x_meta = np.hstack(
            [
                np.asarray(m1_oof_probs, dtype=np.float64),
                np.asarray(m2_oof_probs, dtype=np.float64),
                (s_raw - mean) / scale,
            ]
        )
        weights = compute_class_weights(
            y_train,
            num_classes=len(CANONICAL_CLASSES),
            mode=class_weight_mode,
        )
        clf = make_logistic_regression(
            c_reg=c_reg,
            class_weight=weights,
            max_iter=1000,
            seed=seed,
        )
        clf.fit(x_meta, y_train)
        return cls(
            coef=np.asarray(clf.coef_, dtype=np.float32),
            intercept=np.asarray(clf.intercept_, dtype=np.float32),
            struct_mean=mean.astype(np.float32),
            struct_scale=scale.astype(np.float32),
            c_reg=float(c_reg),
            class_weight_mode=class_weight_mode,
            seed=int(seed),
        )

    def predict_logits(
        self,
        m1_probs: np.ndarray,
        m2_probs: np.ndarray,
        struct_raw: np.ndarray,
    ) -> np.ndarray:
        x_meta = self._build_features(m1_probs, m2_probs, struct_raw)
        return (x_meta @ self.coef.astype(np.float64).T) + self.intercept.astype(np.float64)[
            np.newaxis, :
        ]

    def predict_proba(
        self,
        m1_probs: np.ndarray,
        m2_probs: np.ndarray,
        struct_raw: np.ndarray,
    ) -> np.ndarray:
        return softmax(self.predict_logits(m1_probs, m2_probs, struct_raw))

    def predict(
        self,
        m1_probs: np.ndarray,
        m2_probs: np.ndarray,
        struct_raw: np.ndarray,
    ) -> np.ndarray:
        return np.argmax(self.predict_logits(m1_probs, m2_probs, struct_raw), axis=1).astype(
            np.int32
        )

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
            "struct_mean": self.struct_mean.astype(np.float32),
            "struct_scale": self.struct_scale.astype(np.float32),
        }
        metadata: dict[str, Any] = {
            "model_type": "m4_oof_stacker_logreg",
            "base_models": list(self.base_models),
            "classes": list(self.classes),
            "c_reg": self.c_reg,
            "class_weight_mode": self.class_weight_mode,
            "seed": self.seed,
            "structural_features": [
                "has_traceback",
                "has_code_block",
                "log1p_log_line_count",
                "log1p_char_len",
            ],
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
        weights_key: str = "m4_stacker_weights",
        meta_key: str = "m4_stacker_meta",
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        base_dir: Path = PROJECT_ROOT,
    ) -> M4OofStacker:
        tensors, meta = load_verified_safetensors_and_json(
            weights_key=weights_key,
            meta_key=meta_key,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        return cls(
            coef=np.asarray(tensors["coef"], dtype=np.float32),
            intercept=np.asarray(tensors["intercept"], dtype=np.float32),
            struct_mean=np.asarray(tensors["struct_mean"], dtype=np.float32),
            struct_scale=np.asarray(tensors["struct_scale"], dtype=np.float32),
            base_models=tuple(meta["base_models"]),
            c_reg=float(meta["c_reg"]),
            class_weight_mode=str(meta["class_weight_mode"]),
            seed=int(meta["seed"]),
            classes=tuple(meta["classes"]),
        )
