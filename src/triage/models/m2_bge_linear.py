"""M2 Frozen BGE-Small (int8 ONNX) Embeddings + Class-Weighted Logistic Regression.

Strictly follows Blueprint v4.0 §7, B11, C5, and `configs/train.yaml`:
- Uses L2-normalized 384-D CLS embeddings from `BAAI/bge-small-en-v1.5` (`int8 ONNX`).
- Trains inverse-sqrt class-weighted multinomial Logistic Regression strictly on `train_repos`.
- Zero `pickle` / `joblib`: persists `coef` `(4, 384)` and `intercept` `(4,)` to `.safetensors`
  and metadata to `.json`, verified via `results/manifest.json`.
- Includes Blueprint B11 batched CPU phrase occlusion (`<= 24` variants) returning top-5
  influential phrases using zero PyTorch.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.svm import LinearSVC

from triage import CANONICAL_CLASSES
from triage.config import PROJECT_ROOT
from triage.features.embedder import BgeSmallOnnxEmbedder
from triage.models.serialization import (
    DEFAULT_MANIFEST_PATH,
    compute_class_weights,
    load_verified_safetensors_and_json,
    make_logistic_regression,
    save_safetensors_and_json,
    softmax,
)

_PHRASE_SPLIT_RE = re.compile(r"[\n.!?;]+")


@dataclass
class M2BgeLinear:
    """Blueprint v4.0 M2: Frozen `BAAI/bge-small-en-v1.5` + Class-Weighted Logistic Regression."""

    coef: np.ndarray
    intercept: np.ndarray
    embedding_dim: int = 384
    c_reg: float = 1.0
    class_weight_mode: str = "inverse_sqrt"
    seed: int = 42
    text_column: str = "text_stripped"
    classes: tuple[str, ...] = CANONICAL_CLASSES

    @classmethod
    def fit(
        cls,
        embeddings_train: np.ndarray,
        y_train: np.ndarray,
        *,
        c_reg: float = 1.0,
        class_weight_mode: str = "inverse_sqrt",
        seed: int = 42,
        text_column: str = "text_stripped",
        max_iter: int = 1000,
    ) -> M2BgeLinear:
        """Fit linear head on precomputed/encoded L2-normalized BGE embeddings strictly on train."""
        x_tr = np.asarray(embeddings_train, dtype=np.float32)
        if x_tr.ndim != 2 or x_tr.shape[0] != len(y_train):
            raise ValueError(
                f"Embedding shape {x_tr.shape} does not match y_train len {len(y_train)}."
            )
        if not np.all(np.isfinite(x_tr)):
            raise ValueError("Non-finite values in training embeddings.")

        weights = compute_class_weights(
            y_train,
            num_classes=len(CANONICAL_CLASSES),
            mode=class_weight_mode,
        )
        clf = make_logistic_regression(
            c_reg=c_reg,
            class_weight=weights,
            max_iter=max_iter,
            seed=seed,
        )
        clf.fit(x_tr, y_train)
        return cls(
            coef=np.asarray(clf.coef_, dtype=np.float32),
            intercept=np.asarray(clf.intercept_, dtype=np.float32),
            embedding_dim=int(x_tr.shape[1]),
            c_reg=float(c_reg),
            class_weight_mode=class_weight_mode,
            seed=int(seed),
            text_column=text_column,
        )

    def predict_logits_from_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        x = np.asarray(embeddings, dtype=np.float32)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        if x.shape[0] == 0:
            return np.empty((0, len(self.classes)), dtype=np.float64)
        return (x.astype(np.float64) @ self.coef.astype(np.float64).T) + self.intercept.astype(
            np.float64
        )[np.newaxis, :]

    def predict_proba_from_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits_from_embeddings(embeddings))

    def predict_from_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_logits_from_embeddings(embeddings), axis=1).astype(np.int32)

    def predict_logits(
        self,
        texts: Sequence[str],
        embedder: BgeSmallOnnxEmbedder,
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        vecs = embedder.encode(texts, batch_size=batch_size, sort_by_length=len(texts) > 1)
        return self.predict_logits_from_embeddings(vecs)

    def predict_proba(
        self,
        texts: Sequence[str],
        embedder: BgeSmallOnnxEmbedder,
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        return softmax(self.predict_logits(texts, embedder, batch_size=batch_size))

    def explain_occlusion(
        self,
        text: str,
        embedder: BgeSmallOnnxEmbedder,
        *,
        target_class_idx: int | None = None,
        max_variants: int = 24,
        top_k: int = 5,
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        """Blueprint B11 on-demand batched phrase occlusion via int8 ONNX (zero PyTorch)."""
        t0 = time.perf_counter()
        raw_segments = [seg.strip() for seg in _PHRASE_SPLIT_RE.split(text) if seg.strip()]
        # Split long segments into 6-word chunks if few punctuation boundaries exist
        phrases: list[str] = []
        for seg in raw_segments:
            words = seg.split()
            if len(words) <= 10:
                phrases.append(seg)
            else:
                for start in range(0, len(words), 6):
                    chunk = " ".join(words[start : start + 6]).strip()
                    if chunk:
                        phrases.append(chunk)
        # Keep up to max_variants unique non-trivial phrases
        unique_phrases: list[str] = []
        seen: set[str] = set()
        for p in phrases:
            if len(p) >= 3 and p not in seen:
                seen.add(p)
                unique_phrases.append(p)
            if len(unique_phrases) >= max_variants:
                break

        if not unique_phrases:
            return {
                "phrases": [],
                "variants_evaluated": 0,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "method": "onnx_phrase_occlusion",
            }

        variants = [text]
        for phrase in unique_phrases:
            variants.append(text.replace(phrase, " ", 1).strip() or " ")

        vecs = embedder.encode(variants, batch_size=min(len(variants), 16), sort_by_length=False)
        logits = self.predict_logits_from_embeddings(vecs) / max(float(temperature), 1e-4)
        probs = softmax(logits)
        base_probs = probs[0]
        cls_idx = int(np.argmax(base_probs)) if target_class_idx is None else int(target_class_idx)
        base_p = float(base_probs[cls_idx])

        scored: list[tuple[float, str]] = []
        for phrase, occ_probs in zip(unique_phrases, probs[1:], strict=True):
            drop = base_p - float(occ_probs[cls_idx])
            scored.append((drop, phrase))

        scored.sort(key=lambda item: item[0], reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "target_class": self.classes[cls_idx],
            "base_probability": round(base_p, 5),
            "variants_evaluated": len(unique_phrases),
            "elapsed_ms": round(elapsed_ms, 2),
            "method": "onnx_phrase_occlusion",
            "phrases": [
                {"phrase": p[:120], "probability_drop": round(drop, 5)}
                for drop, p in scored[:top_k]
            ],
        }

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
        }
        metadata = {
            "model_type": "m2_bge_small_logreg",
            "embedder_model_id": "BAAI/bge-small-en-v1.5",
            "classes": list(self.classes),
            "embedding_dim": self.embedding_dim,
            "c_reg": self.c_reg,
            "class_weight_mode": self.class_weight_mode,
            "seed": self.seed,
            "text_column": self.text_column,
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
        weights_key: str = "m2_bge_logreg_weights",
        meta_key: str = "m2_bge_logreg_meta",
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        base_dir: Path = PROJECT_ROOT,
    ) -> M2BgeLinear:
        tensors, meta = load_verified_safetensors_and_json(
            weights_key=weights_key,
            meta_key=meta_key,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        return cls(
            coef=np.asarray(tensors["coef"], dtype=np.float32),
            intercept=np.asarray(tensors["intercept"], dtype=np.float32),
            embedding_dim=int(meta["embedding_dim"]),
            c_reg=float(meta["c_reg"]),
            class_weight_mode=str(meta["class_weight_mode"]),
            seed=int(meta["seed"]),
            text_column=str(meta["text_column"]),
            classes=tuple(meta["classes"]),
        )


def fit_tfidf_linear_svm_reference(
    x_train_sparse: Any,
    y_train: np.ndarray,
    *,
    c_reg: float = 0.5,
    class_weight_mode: str = "inverse_sqrt",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit classical LinearSVC reference comparator strictly on train TF-IDF features."""
    weights = compute_class_weights(
        y_train,
        num_classes=len(CANONICAL_CLASSES),
        mode=class_weight_mode,
    )
    svm = LinearSVC(
        C=c_reg,
        class_weight=weights,
        dual="auto",
        random_state=seed,
        max_iter=3000,
    )
    svm.fit(x_train_sparse, y_train)
    return np.asarray(svm.coef_, dtype=np.float32), np.asarray(svm.intercept_, dtype=np.float32)
