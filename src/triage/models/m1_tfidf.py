"""M1 Classical ML & Runtime Fallback: Word(1-2) + Char(3-5) TF-IDF + Class-Weighted LogReg.

Strictly follows Blueprint v4.0 §7, D3, C5, and `configs/train.yaml`:
- Word n-grams `(1, 2)` (`max_word_features=25000`) + char_wb n-grams `(3, 5)`
  (`max_char_features=25000`), `sublinear_tf=True`, fit STRICTLY on `train_repos`.
- Multinomial Logistic Regression with inverse-sqrt class weighting (`configs/train.yaml`).
- Zero `pickle` / `joblib`: serializes `word_idf`, `char_idf`, `coef`, and `intercept`
  to `.safetensors` and vocabularies/hyperparameters to UTF-8 `.json`, then reconstructs
  the exact sklearn-compatible TF-IDF transform in pure Python + SciPy sparse math.
- Also provides linear token attribution for zero-ONNX fallback explainability.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from triage import CANONICAL_CLASSES
from triage.config import PROJECT_ROOT
from triage.models.serialization import (
    DEFAULT_MANIFEST_PATH,
    compute_class_weights,
    load_verified_safetensors_and_json,
    make_logistic_regression,
    save_safetensors_and_json,
    softmax,
)


def _vectorize_branch(
    texts: Sequence[str],
    vocab: dict[str, int],
    idf: np.ndarray,
    *,
    analyzer: str,
    ngram_range: tuple[int, int],
    sublinear_tf: bool = True,
) -> sparse.csr_matrix:
    """Exact sklearn-compatible sparse TF-IDF transform from JSON vocab + safetensors IDF.

    Zero pickle/joblib: instantiates a stateless `CountVectorizer(vocabulary=vocab)` from
    JSON metadata, applies sublinear TF (`1 + log(tf)`), multiplies by safetensors `idf`,
    and applies L2 row normalization.
    """
    n_docs = len(texts)
    n_feats = len(vocab)
    if n_docs == 0 or n_feats == 0:
        return sparse.csr_matrix((n_docs, n_feats), dtype=np.float32)

    safe_texts = [t if isinstance(t, str) else "" for t in texts]
    cv = CountVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        vocabulary=vocab,
        lowercase=True,
        dtype=np.float64,
    )
    x = cv.transform(safe_texts).tocsr()
    if x.nnz > 0:
        if sublinear_tf:
            np.log(x.data, out=x.data)
            x.data += 1.0
        idf_diag = sparse.diags(np.asarray(idf, dtype=np.float64), format="csr")
        x = x @ idf_diag
        x = normalize(x, norm="l2", axis=1, copy=False)
    return x.astype(np.float32)


@dataclass
class M1TfidfLogReg:
    """Zero-pickle M1 TF-IDF (word + char_wb) + Inverse-Sqrt Class-Weighted Logistic Regression."""

    word_vocab: dict[str, int]
    word_idf: np.ndarray
    char_vocab: dict[str, int]
    char_idf: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    word_ngram_range: tuple[int, int] = (1, 2)
    char_ngram_range: tuple[int, int] = (3, 5)
    sublinear_tf: bool = True
    c_reg: float = 1.0
    class_weight_mode: str = "inverse_sqrt"
    seed: int = 42
    text_column: str = "text_stripped"
    classes: tuple[str, ...] = CANONICAL_CLASSES

    @classmethod
    def fit_vectorizers(
        cls,
        texts_train: Sequence[str],
        *,
        word_ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (3, 5),
        max_word_features: int = 25000,
        max_char_features: int = 25000,
    ) -> tuple[dict[str, int], np.ndarray, dict[str, int], np.ndarray, sparse.csr_matrix]:
        """Fit word + char TF-IDF vectorizers STRICTLY on `train_repos` and return sparse X."""
        word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=word_ngram_range,
            max_features=max_word_features,
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float32,
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            max_features=max_char_features,
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float32,
        )
        x_word = word_vec.fit_transform(texts_train)
        x_char = char_vec.fit_transform(texts_train)
        x_train = sparse.hstack([x_word, x_char], format="csr", dtype=np.float32)
        word_vocab = {str(k): int(v) for k, v in word_vec.vocabulary_.items()}
        char_vocab = {str(k): int(v) for k, v in char_vec.vocabulary_.items()}
        return (
            word_vocab,
            np.asarray(word_vec.idf_, dtype=np.float32),
            char_vocab,
            np.asarray(char_vec.idf_, dtype=np.float32),
            x_train,
        )

    @classmethod
    def fit_from_precomputed(
        cls,
        x_train: sparse.csr_matrix,
        y_train: np.ndarray,
        *,
        word_vocab: dict[str, int],
        word_idf: np.ndarray,
        char_vocab: dict[str, int],
        char_idf: np.ndarray,
        word_ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (3, 5),
        class_weight_mode: str = "inverse_sqrt",
        c_reg: float = 1.0,
        seed: int = 42,
        text_column: str = "text_stripped",
        max_iter: int = 1000,
    ) -> M1TfidfLogReg:
        """Fit LogisticRegression head on train-only pre-transformed TF-IDF matrix."""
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
        clf.fit(x_train, y_train)
        return cls(
            word_vocab=word_vocab,
            word_idf=word_idf,
            char_vocab=char_vocab,
            char_idf=char_idf,
            coef=np.asarray(clf.coef_, dtype=np.float32),
            intercept=np.asarray(clf.intercept_, dtype=np.float32),
            word_ngram_range=word_ngram_range,
            char_ngram_range=char_ngram_range,
            sublinear_tf=True,
            c_reg=float(c_reg),
            class_weight_mode=class_weight_mode,
            seed=int(seed),
            text_column=text_column,
        )

    @classmethod
    def fit(
        cls,
        texts_train: Sequence[str],
        y_train: np.ndarray,
        *,
        word_ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (3, 5),
        max_word_features: int = 25000,
        max_char_features: int = 25000,
        class_weight_mode: str = "inverse_sqrt",
        c_reg: float = 1.0,
        seed: int = 42,
        text_column: str = "text_stripped",
        max_iter: int = 1000,
    ) -> M1TfidfLogReg:
        """Fit TF-IDF vectorizers and multinomial LogReg strictly on `train_repos`."""
        word_vocab, word_idf, char_vocab, char_idf, x_train = cls.fit_vectorizers(
            texts_train,
            word_ngram_range=word_ngram_range,
            char_ngram_range=char_ngram_range,
            max_word_features=max_word_features,
            max_char_features=max_char_features,
        )
        return cls.fit_from_precomputed(
            x_train,
            y_train,
            word_vocab=word_vocab,
            word_idf=word_idf,
            char_vocab=char_vocab,
            char_idf=char_idf,
            word_ngram_range=word_ngram_range,
            char_ngram_range=char_ngram_range,
            class_weight_mode=class_weight_mode,
            c_reg=c_reg,
            seed=seed,
            text_column=text_column,
            max_iter=max_iter,
        )

    def predict_logits_from_sparse(self, x: sparse.csr_matrix) -> np.ndarray:
        if x.shape[0] == 0:
            return np.empty((0, len(self.classes)), dtype=np.float64)
        raw = x.dot(self.coef.T) + self.intercept[np.newaxis, :]
        return np.asarray(raw, dtype=np.float64)

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Transform texts using strictly frozen train-fitted vocabularies & IDFs."""
        x_w = _vectorize_branch(
            texts,
            self.word_vocab,
            self.word_idf,
            analyzer="word",
            ngram_range=self.word_ngram_range,
            sublinear_tf=self.sublinear_tf,
        )
        x_c = _vectorize_branch(
            texts,
            self.char_vocab,
            self.char_idf,
            analyzer="char_wb",
            ngram_range=self.char_ngram_range,
            sublinear_tf=self.sublinear_tf,
        )
        return sparse.hstack([x_w, x_c], format="csr", dtype=np.float32)

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.empty((0, len(self.classes)), dtype=np.float64)
        return self.predict_logits_from_sparse(self.transform(texts))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return softmax(self.predict_logits(texts))

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return np.argmax(self.predict_logits(texts), axis=1).astype(np.int32)

    def explain_influential_phrases(
        self,
        text: str,
        *,
        target_class_idx: int | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Fast deterministic linear attribution for word n-grams (zero-ONNX fallback)."""
        x_w = _vectorize_branch(
            [text],
            self.word_vocab,
            self.word_idf,
            analyzer="word",
            ngram_range=self.word_ngram_range,
            sublinear_tf=self.sublinear_tf,
        )
        if target_class_idx is None:
            target_class_idx = int(self.predict([text])[0])

        inv_vocab = {idx: term for term, idx in self.word_vocab.items()}
        row = x_w.getrow(0)
        weights_row = self.coef[target_class_idx, : len(self.word_vocab)]
        scored: list[tuple[float, str]] = []
        for col_idx, val in zip(row.indices, row.data, strict=True):
            contrib = float(val * weights_row[col_idx])
            if contrib > 0.0:
                scored.append((contrib, inv_vocab[int(col_idx)]))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {"phrase": term, "contribution": round(score, 5), "method": "tfidf_linear"}
            for score, term in scored[:top_k]
        ]

    def save(
        self,
        *,
        weights_path: Path,
        meta_path: Path,
        base_dir: Path = PROJECT_ROOT,
    ) -> tuple[Path, Path]:
        weights = {
            "word_idf": self.word_idf.astype(np.float32),
            "char_idf": self.char_idf.astype(np.float32),
            "coef": self.coef.astype(np.float32),
            "intercept": self.intercept.astype(np.float32),
        }
        metadata = {
            "model_type": "m1_tfidf_logreg",
            "classes": list(self.classes),
            "word_ngram_range": list(self.word_ngram_range),
            "char_ngram_range": list(self.char_ngram_range),
            "sublinear_tf": self.sublinear_tf,
            "c_reg": self.c_reg,
            "class_weight_mode": self.class_weight_mode,
            "seed": self.seed,
            "text_column": self.text_column,
            "word_vocab_size": len(self.word_vocab),
            "char_vocab_size": len(self.char_vocab),
            "word_vocab": self.word_vocab,
            "char_vocab": self.char_vocab,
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
        weights_key: str = "m1_tfidf_weights",
        meta_key: str = "m1_tfidf_meta",
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        base_dir: Path = PROJECT_ROOT,
    ) -> M1TfidfLogReg:
        tensors, meta = load_verified_safetensors_and_json(
            weights_key=weights_key,
            meta_key=meta_key,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        return cls(
            word_vocab={str(k): int(v) for k, v in meta["word_vocab"].items()},
            word_idf=np.asarray(tensors["word_idf"], dtype=np.float32),
            char_vocab={str(k): int(v) for k, v in meta["char_vocab"].items()},
            char_idf=np.asarray(tensors["char_idf"], dtype=np.float32),
            coef=np.asarray(tensors["coef"], dtype=np.float32),
            intercept=np.asarray(tensors["intercept"], dtype=np.float32),
            word_ngram_range=(
                int(meta["word_ngram_range"][0]),
                int(meta["word_ngram_range"][1]),
            ),
            char_ngram_range=(
                int(meta["char_ngram_range"][0]),
                int(meta["char_ngram_range"][1]),
            ),
            sublinear_tf=bool(meta["sublinear_tf"]),
            c_reg=float(meta["c_reg"]),
            class_weight_mode=str(meta["class_weight_mode"]),
            seed=int(meta["seed"]),
            text_column=str(meta["text_column"]),
            classes=tuple(meta["classes"]),
        )
