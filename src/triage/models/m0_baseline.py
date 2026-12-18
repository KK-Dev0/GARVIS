"""M0 Baseline Models: Majority Class Floor & Deterministic Keyword Rule Floor.

Implements Blueprint v4.0 §7 & `configs/train.yaml` M0 (`rule_baseline`) with
100% deterministic JSON-only serialization (zero pickle/joblib).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from triage import CANONICAL_CLASSES
from triage.config import PROJECT_ROOT
from triage.models.serialization import softmax
from triage.security.manifest import assert_safe_artifact_path

_DOC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:typo|typos|documentation|readme|docstring|javadoc|manpage|"
        r"broken\s+link|dead\s+link|grammar|spelling|misspelled|docs?\s+page|"
        r"update\s+docs?|missing\s+docs?|api\s+docs?)\b",
        re.IGNORECASE,
    ),
)

_QUESTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^\s*(?:how\s+(?:do|can|to)|is\s+it\s+possible|what\s+is|why\s+does|"
        r"can\s+i|where\s+is|does\s+\w+\s+support)\b|\?\s*$)",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"\b(?:how\s+to\s+\w+|any\s+way\s+to|question\s+about|wondering\s+if|"
        r"could\s+someone\s+explain|need\s+help\s+understanding)\b",
        re.IGNORECASE,
    ),
)

_FEATURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:feature\s+request|enhancement|proposal|rfc|would\s+be\s+nice|"
        r"please\s+add|add\s+support\s+for|support\s+for|new\s+feature|"
        r"allow\s+configuring|it\s+would\s+be\s+great|propose\s+adding)\b",
        re.IGNORECASE,
    ),
)

_BUG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:traceback|exception|segfault|segmentation\s+fault|crash(?:es|ed|ing)?|"
        r"panic|regression|broken|fails?\s+with|error:|stack\s*trace|"
        r"nullpointerexception|typeerror|valueerror|runtimeerror|deadlock|memory\s+leak)\b",
        re.IGNORECASE,
    ),
)


@dataclass
class M0MajorityBaseline:
    """Pure majority-class floor fit strictly on `train_repos`."""

    class_priors: np.ndarray
    majority_class_index: int
    classes: tuple[str, ...] = CANONICAL_CLASSES

    @classmethod
    def fit(cls, y_train: np.ndarray) -> M0MajorityBaseline:
        arr = np.asarray(y_train, dtype=np.int64)
        counts = np.bincount(arr, minlength=len(CANONICAL_CLASSES)).astype(np.float64)
        total = float(np.maximum(np.sum(counts), 1.0))
        priors = counts / total
        return cls(
            class_priors=priors,
            majority_class_index=int(np.argmax(counts)),
        )

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        base_logits = np.log(np.clip(self.class_priors, 1e-6, 1.0))
        return np.tile(base_logits, (n, 1)).astype(np.float64)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return softmax(self.predict_logits(texts))

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return np.full(len(texts), self.majority_class_index, dtype=np.int32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "m0_majority_floor",
            "classes": list(self.classes),
            "class_priors": [float(x) for x in self.class_priors],
            "majority_class_index": int(self.majority_class_index),
        }


@dataclass
class M0KeywordRuleBaseline:
    """Blueprint v4.0 M0: Majority class + deterministic keyword rule floor."""

    class_priors: np.ndarray
    majority_class_index: int
    classes: tuple[str, ...] = CANONICAL_CLASSES

    @classmethod
    def fit(cls, y_train: np.ndarray) -> M0KeywordRuleBaseline:
        arr = np.asarray(y_train, dtype=np.int64)
        counts = np.bincount(arr, minlength=len(CANONICAL_CLASSES)).astype(np.float64)
        total = float(np.maximum(np.sum(counts), 1.0))
        priors = counts / total
        return cls(
            class_priors=priors,
            majority_class_index=int(np.argmax(counts)),
        )

    def _score_single(self, text: str) -> np.ndarray:
        # Start from log training priors so unseen/neutral text falls back to majority class
        scores = np.log(np.clip(self.class_priors, 1e-6, 1.0)).astype(np.float64)
        # Class order: 0=bug, 1=feature, 2=documentation, 3=question
        bug_hits = sum(len(p.findall(text)) for p in _BUG_PATTERNS)
        feat_hits = sum(len(p.findall(text)) for p in _FEATURE_PATTERNS)
        doc_hits = sum(len(p.findall(text)) for p in _DOC_PATTERNS)
        q_hits = sum(len(p.findall(text)) for p in _QUESTION_PATTERNS)

        # Bounded keyword evidence (capped to prevent runaway logits)
        scores[0] += min(bug_hits, 4) * 1.15
        scores[1] += min(feat_hits, 4) * 1.65
        scores[2] += min(doc_hits, 4) * 2.10
        scores[3] += min(q_hits, 4) * 1.85
        return scores

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.empty((0, len(self.classes)), dtype=np.float64)
        out = np.empty((n, len(self.classes)), dtype=np.float64)
        for idx, txt in enumerate(texts):
            out[idx] = self._score_single(txt if isinstance(txt, str) else "")
        return out

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return softmax(self.predict_logits(texts))

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return np.argmax(self.predict_logits(texts), axis=1).astype(np.int32)

    def save(self, path: Path, *, base_dir: Path = PROJECT_ROOT) -> Path:
        safe_path = assert_safe_artifact_path(path, base_dir=base_dir)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "m0_keyword_rule_baseline",
            "classes": list(self.classes),
            "class_priors": [float(x) for x in self.class_priors],
            "majority_class_index": int(self.majority_class_index),
        }
        safe_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return safe_path

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> M0KeywordRuleBaseline:
        return cls(
            class_priors=np.asarray(payload["class_priors"], dtype=np.float64),
            majority_class_index=int(payload["majority_class_index"]),
            classes=tuple(payload["classes"]),
        )
