"""Zero-pickle safe model serialization & mathematical utilities (Blueprint v4.0 C5).

Strictly enforces `.safetensors` + UTF-8 `.json` + `.onnx` serialization with SHA-256
verification through `results/manifest.json`. Zero `pickle`, `joblib`, or arbitrary
Python object deserialization is permitted anywhere in GARVIS.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as safetensors_load_file
from safetensors.numpy import save_file as safetensors_save_file
from sklearn.linear_model import LogisticRegression

from triage.config import PROJECT_ROOT
from triage.security.manifest import (
    ArtifactManifest,
    assert_safe_artifact_path,
    generate_manifest,
    load_manifest,
    verify_single_artifact,
)

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "results" / "manifest.json"


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax for 1D or 2D logits."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        shifted = arr - np.max(arr)
        exp = np.exp(shifted)
        return (exp / np.maximum(np.sum(exp), 1e-15)).astype(np.float64)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.maximum(np.sum(exp, axis=1, keepdims=True), 1e-15)).astype(np.float64)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise log-softmax for 2D logits."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    lse = np.log(np.maximum(np.sum(np.exp(shifted), axis=1, keepdims=True), 1e-300))
    return shifted - lse


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise sigmoid."""
    arr = np.asarray(x, dtype=np.float64)
    clipped = np.clip(arr, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def make_logistic_regression(
    *,
    c_reg: float,
    class_weight: dict[int, float] | str | None = None,
    max_iter: int = 1000,
    seed: int = 42,
) -> LogisticRegression:
    """Instantiate L2 LogisticRegression cleanly across scikit-learn 1.5–1.10+ (zero warnings)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs: dict[str, Any] = {
        "class_weight": class_weight,
        "solver": "lbfgs",
        "max_iter": max_iter,
        "random_state": seed,
    }
    if "alpha" in params:
        kwargs["alpha"] = 1.0 / max(float(c_reg), 1e-9)
    else:
        kwargs["C"] = float(c_reg)
    return LogisticRegression(**kwargs)


def compute_class_weights(
    y: np.ndarray,
    *,
    num_classes: int = 4,
    mode: str = "inverse_sqrt",
) -> dict[int, float]:
    """Compute Blueprint v4.0 B2 class weights strictly on training labels.

    Modes:
    - `inverse_sqrt`: `w_c = sqrt(N / (K * n_c))`, normalized so mean weight == 1.0.
    - `balanced`: `w_c = N / (K * n_c)`.
    """
    arr = np.asarray(y, dtype=np.int64)
    total = int(arr.size)
    if total == 0:
        raise ValueError("Cannot compute class weights on empty label array.")

    raw: dict[int, float] = {}
    for cls_idx in range(num_classes):
        count = int(np.sum(arr == cls_idx))
        if count <= 0:
            raw[cls_idx] = 1.0
            continue
        inv = total / float(num_classes * count)
        if mode == "inverse_sqrt":
            raw[cls_idx] = float(np.sqrt(inv))
        elif mode == "balanced":
            raw[cls_idx] = float(inv)
        else:
            raise ValueError(f"Unsupported class_weight_mode: {mode!r}")

    if mode == "inverse_sqrt":
        mean_w = sum(raw.values()) / float(num_classes)
        if mean_w > 0:
            raw = {k: float(v / mean_w) for k, v in raw.items()}
    return raw


def save_safetensors_and_json(
    *,
    weights: dict[str, np.ndarray],
    metadata: dict[str, Any],
    weights_path: Path,
    meta_path: Path,
    base_dir: Path = PROJECT_ROOT,
) -> tuple[Path, Path]:
    """Persist numerical tensors to `.safetensors` and structured metadata to `.json`."""
    safe_weights = assert_safe_artifact_path(weights_path, base_dir=base_dir)
    safe_meta = assert_safe_artifact_path(meta_path, base_dir=base_dir)
    if safe_weights.suffix.lower() != ".safetensors":
        raise ValueError(f"Expected .safetensors suffix, got {safe_weights.name}")
    if safe_meta.suffix.lower() != ".json":
        raise ValueError(f"Expected .json suffix, got {safe_meta.name}")

    safe_weights.parent.mkdir(parents=True, exist_ok=True)
    safe_meta.parent.mkdir(parents=True, exist_ok=True)

    contiguous = {k: np.ascontiguousarray(v) for k, v in weights.items()}
    safetensors_save_file(contiguous, str(safe_weights))
    safe_meta.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return safe_weights, safe_meta


def load_verified_safetensors_and_json(
    *,
    weights_key: str,
    meta_key: str,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    base_dir: Path = PROJECT_ROOT,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """C5-verify both `.safetensors` and `.json` artifacts in manifest before loading."""
    weights_path = verify_single_artifact(
        weights_key,
        manifest_path=manifest_path,
        base_dir=base_dir,
    )
    meta_path = verify_single_artifact(
        meta_key,
        manifest_path=manifest_path,
        base_dir=base_dir,
    )
    tensors = safetensors_load_file(str(weights_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Expected JSON object in {meta_path}")
    return tensors, meta


def load_verified_json_artifact(
    artifact_key: str,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    base_dir: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """C5-verify a JSON artifact in `results/manifest.json` before parsing."""
    path = verify_single_artifact(
        artifact_key,
        manifest_path=manifest_path,
        base_dir=base_dir,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def upsert_manifest_artifacts(
    new_specs: dict[str, tuple[Path, str]],
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    base_dir: Path = PROJECT_ROOT,
) -> ArtifactManifest:
    """Safely merge new verified artifacts into `results/manifest.json` preserving existing keys."""
    merged: dict[str, tuple[Path, str]] = {}
    if manifest_path.is_file():
        existing = load_manifest(manifest_path)
        for key, entry in existing.artifacts.items():
            if key not in new_specs:
                merged[key] = (base_dir / entry.relative_path, entry.artifact_type)
    merged.update(new_specs)
    return generate_manifest(merged, base_dir=base_dir, output_path=manifest_path)
