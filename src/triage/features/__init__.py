"""Unified BGE-Small int8 ONNX embedder and creation-time feature helpers (BP-11)."""

from triage.features.embedder import (
    DEFAULT_MANIFEST_REL,
    DEFAULT_MODEL_SUBDIR,
    DEFAULT_ONNX_ARTIFACT_KEY,
    DEFAULT_TOKENIZER_ARTIFACT_KEY,
    BgeSmallOnnxEmbedder,
    EmbedderBenchmarkResult,
    prepare_bge_small_int8_onnx,
)

__all__ = [
    "BgeSmallOnnxEmbedder",
    "DEFAULT_MANIFEST_REL",
    "DEFAULT_MODEL_SUBDIR",
    "DEFAULT_ONNX_ARTIFACT_KEY",
    "DEFAULT_TOKENIZER_ARTIFACT_KEY",
    "EmbedderBenchmarkResult",
    "prepare_bge_small_int8_onnx",
]
