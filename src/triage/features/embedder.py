"""Unified `BAAI/bge-small-en-v1.5` int8 ONNX Embedder (Blueprint v4.0 [AUDIT-2.3], C5, B8).

Single shared encoder powering:
1. Pre-split semantic near-deduplication (`cosine > 0.95`, Stage D / BP-11).
2. M2 frozen-embedding Logistic Regression baseline (Phase 3).
3. Runtime top-3 semantic duplicate search (`cosine > 0.82`, Phase 3-4).

Strict engineering & security guarantees:
- Zero PyTorch runtime dependency; runs strictly via `onnxruntime` CPU + Rust `tokenizers`.
- Zero `pickle` / `joblib` serialization.
- Mandatory C5 SHA-256 manifest verification (`results/manifest.json`) prior to loading
  both `model_int8.onnx` and `tokenizer.json`.
- Deterministic CLS pooling + L2 unit normalization (`384`-dim `float32`) with Blueprint B8
  Head+Tail truncation (`190` head + `64` tail + `[CLS]`/`[SEP]` = `256` tokens).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np

from triage.config import PROJECT_ROOT, EmbedderConfig, load_all_configs
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import (
    ArtifactManifest,
    compute_file_sha256,
    generate_manifest,
    load_manifest,
    verify_single_artifact,
)

DEFAULT_ONNX_ARTIFACT_KEY = "bge_small_int8_onnx"
DEFAULT_TOKENIZER_ARTIFACT_KEY = "bge_small_tokenizer"
DEFAULT_MODEL_SUBDIR = Path("models") / "bge-small-en-v1.5"
DEFAULT_MANIFEST_REL = Path("results") / "manifest.json"

_ALLOWED_HF_HOST_SUFFIXES: tuple[str, ...] = (
    "huggingface.co",
    "hf.co",
)
_DOWNLOAD_CHUNK_BYTES = 131_072


@dataclass(frozen=True)
class EmbedderBenchmarkResult:
    """Measured CPU inference latency & throughput for `BgeSmallOnnxEmbedder`."""

    sample_count: int
    batch_size: int
    max_length: int
    onnx_threads: int
    onnx_size_mb: float
    total_seconds: float
    mean_ms_per_issue: float
    p50_ms_per_issue: float
    p95_ms_per_issue: float
    issues_per_second: float


def _assert_allowed_hf_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https":
        raise ValueError(
            f"Only HTTPS Hugging Face downloads are permitted, got scheme={parsed.scheme!r}"
        )
    if not any(
        host == suffix or host.endswith(f".{suffix}") for suffix in _ALLOWED_HF_HOST_SUFFIXES
    ):
        raise ValueError(f"Blocked non-Hugging Face download host: {host!r}")


def _stream_download_verified(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[str, int]:
    """Stream an HTTPS HF file directly to `dest_path` on D: with SHA-256 verification."""
    _assert_allowed_hf_url(url)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    hasher = hashlib.sha256()
    total_bytes = 0

    with client.stream("GET", url, follow_redirects=True) as resp:
        # Re-verify final redirected URL stays on HF/CDN HTTPS
        if resp.url.scheme != "https":
            raise ValueError(f"Redirected download left HTTPS: {resp.url}")
        resp.raise_for_status()
        with part_path.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                if not chunk:
                    continue
                fh.write(chunk)
                hasher.update(chunk)
                total_bytes += len(chunk)

    actual_sha256 = hasher.hexdigest()
    if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
        part_path.unlink(missing_ok=True)
        raise ManifestIntegrityError(
            f"Downloaded file {dest_path.name} failed upstream SHA-256 verification: "
            f"expected {expected_sha256}, got {actual_sha256}."
        )
    part_path.replace(dest_path)
    return actual_sha256, total_bytes


def _fetch_hf_tree_metadata(
    client: httpx.Client,
    model_id: str,
    subpath: str = "",
) -> dict[str, dict[str, Any]]:
    """Fetch official Hugging Face repository tree metadata (paths, sizes, LFS SHA-256)."""
    suffix = f"/{subpath.strip('/')}" if subpath.strip("/") else ""
    url = f"https://huggingface.co/api/models/{model_id}/tree/main{suffix}"
    _assert_allowed_hf_url(url)
    resp = client.get(url, follow_redirects=True)
    resp.raise_for_status()
    items = resp.json()
    result: dict[str, dict[str, Any]] = {}
    if isinstance(items, list):
        for entry in items:
            if isinstance(entry, dict) and isinstance(entry.get("path"), str):
                result[entry["path"]] = entry
    return result


def _upsert_manifest_entries(
    manifest_path: Path,
    *,
    base_dir: Path,
    new_specs: dict[str, tuple[Path, str]],
) -> ArtifactManifest:
    """Register or update verified artifacts in `results/manifest.json`."""
    merged_specs: dict[str, tuple[Path, str]] = {}
    if manifest_path.is_file():
        existing = load_manifest(manifest_path)
        for key, entry in existing.artifacts.items():
            if key not in new_specs:
                merged_specs[key] = (base_dir / entry.relative_path, entry.artifact_type)
    merged_specs.update(new_specs)
    return generate_manifest(merged_specs, base_dir=base_dir, output_path=manifest_path)


def prepare_bge_small_int8_onnx(
    *,
    base_dir: Path = PROJECT_ROOT,
    model_id: str | None = None,
    model_dir: Path | None = None,
    manifest_path: Path | None = None,
    keep_fp32_intermediate: bool = False,
    force_redownload: bool = False,
) -> dict[str, Any]:
    """Download official BGE-small ONNX + tokenizer on D:, quantize to int8, and hash.

    Registers `bge_small_int8_onnx` and `bge_small_tokenizer` in `results/manifest.json`
    and verifies the resulting quantized model loads and produces unit-norm 384-d CLS vectors.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    cfg = load_all_configs().train
    resolved_model_id = model_id or cfg.embedder.model_id
    resolved_base = base_dir.resolve()
    target_dir = (model_dir or (resolved_base / DEFAULT_MODEL_SUBDIR)).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_manifest = (manifest_path or (resolved_base / DEFAULT_MANIFEST_REL)).resolve()

    fp32_onnx_path = target_dir / "model_fp32.onnx"
    int8_onnx_path = target_dir / "model_int8.onnx"
    tokenizer_path = target_dir / "tokenizer.json"
    provenance_path = target_dir / "provenance.json"

    upstream_meta: dict[str, Any] = {}
    need_download = force_redownload or not (int8_onnx_path.is_file() and tokenizer_path.is_file())

    if need_download:
        with httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=180.0, write=30.0, pool=30.0)
        ) as client:
            root_tree = _fetch_hf_tree_metadata(client, resolved_model_id, "")
            onnx_tree = _fetch_hf_tree_metadata(client, resolved_model_id, "onnx")

            tok_entry = root_tree.get("tokenizer.json", {})
            tok_lfs_sha = (tok_entry.get("lfs") or {}).get("oid")
            tok_url = f"https://huggingface.co/{resolved_model_id}/resolve/main/tokenizer.json"
            tok_sha, tok_bytes = _stream_download_verified(
                client, tok_url, tokenizer_path, expected_sha256=tok_lfs_sha
            )

            onnx_entry = onnx_tree.get("onnx/model.onnx", {})
            onnx_lfs_sha = (onnx_entry.get("lfs") or {}).get("oid")
            onnx_url = f"https://huggingface.co/{resolved_model_id}/resolve/main/onnx/model.onnx"
            fp32_sha, fp32_bytes = _stream_download_verified(
                client, onnx_url, fp32_onnx_path, expected_sha256=onnx_lfs_sha
            )

            upstream_meta = {
                "model_id": resolved_model_id,
                "tokenizer_url": tok_url,
                "tokenizer_sha256": tok_sha,
                "tokenizer_bytes": tok_bytes,
                "fp32_onnx_url": onnx_url,
                "fp32_onnx_upstream_lfs_sha256": onnx_lfs_sha,
                "fp32_onnx_sha256": fp32_sha,
                "fp32_onnx_bytes": fp32_bytes,
            }

        # Dynamic INT8/UINT8 quantization on CPU (zero PyTorch required)
        quantize_dynamic(
            model_input=str(fp32_onnx_path),
            model_output=str(int8_onnx_path),
            weight_type=QuantType.QUInt8,
        )
        if not keep_fp32_intermediate:
            fp32_onnx_path.unlink(missing_ok=True)

    int8_bytes = int8_onnx_path.stat().st_size
    int8_mb = int8_bytes / (1024 * 1024)
    max_mb = cfg.selection_constraints.max_total_onnx_size_mb
    if int8_mb > max_mb:
        raise ManifestIntegrityError(
            f"Quantized ONNX model exceeds Blueprint limit ({int8_mb:.2f} MB > {max_mb:.2f} MB)."
        )

    manifest = _upsert_manifest_entries(
        resolved_manifest,
        base_dir=resolved_base,
        new_specs={
            DEFAULT_ONNX_ARTIFACT_KEY: (int8_onnx_path, "onnx_embedder_int8"),
            DEFAULT_TOKENIZER_ARTIFACT_KEY: (tokenizer_path, "tokenizer_json"),
        },
    )

    # Smoke-test verified loading via C5 manifest
    embedder = BgeSmallOnnxEmbedder.from_manifest(
        manifest_path=resolved_manifest,
        base_dir=resolved_base,
        embedder_cfg=cfg.embedder,
    )
    smoke_vec = embedder.encode(["GARVIS security integrity smoke test"])
    smoke_norm = float(np.linalg.norm(smoke_vec[0]))
    if smoke_vec.shape != (1, cfg.embedder.embedding_dim) or abs(smoke_norm - 1.0) > 1e-4:
        raise RuntimeError(f"Smoke test failed: shape={smoke_vec.shape}, l2_norm={smoke_norm:.6f}")

    provenance = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_id": resolved_model_id,
        "quantization": "dynamic_uint8",
        "pooling": cfg.embedder.pooling,
        "l2_normalize": cfg.embedder.l2_normalize,
        "embedding_dim": cfg.embedder.embedding_dim,
        "max_length": cfg.embedder.max_length,
        "int8_onnx_path": str(int8_onnx_path.relative_to(resolved_base).as_posix()),
        "int8_onnx_bytes": int8_bytes,
        "int8_onnx_mb": round(int8_mb, 3),
        "int8_onnx_sha256": compute_file_sha256(int8_onnx_path),
        "tokenizer_path": str(tokenizer_path.relative_to(resolved_base).as_posix()),
        "tokenizer_sha256": compute_file_sha256(tokenizer_path),
        "manifest_path": str(resolved_manifest.relative_to(resolved_base).as_posix()),
        "smoke_test_shape": list(smoke_vec.shape),
        "smoke_test_l2_norm": round(smoke_norm, 6),
        "upstream": upstream_meta,
        "manifest_keys": sorted(manifest.artifacts.keys()),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


class BgeSmallOnnxEmbedder:
    """Verified, deterministic CPU `BAAI/bge-small-en-v1.5` int8 ONNX encoder.

    Always prefer `BgeSmallOnnxEmbedder.from_manifest(...)` in production and pipelines
    so C5 SHA-256 verification runs before loading weights or tokenizer files.
    """

    def __init__(
        self,
        *,
        onnx_path: Path,
        tokenizer_path: Path,
        max_length: int = 256,
        embedding_dim: int = 384,
        onnx_threads: int = 2,
        head_tail: bool = True,
        head_tokens: int = 190,
        tail_tokens: int = 64,
        l2_normalize: bool = True,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if max_length < 4:
            raise ValueError(f"max_length must be >= 4, got {max_length}")

        self.onnx_path = Path(onnx_path).resolve()
        self.tokenizer_path = Path(tokenizer_path).resolve()
        self.max_length = int(max_length)
        self.embedding_dim = int(embedding_dim)
        self.onnx_threads = int(onnx_threads)
        self.head_tail = bool(head_tail)
        self.head_tokens = int(head_tokens)
        self.tail_tokens = int(tail_tokens)
        self.l2_normalize = bool(l2_normalize)

        self._tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

        self._cls_id = self._resolve_special_id(("[CLS]", "<s>"), fallback=101)
        self._sep_id = self._resolve_special_id(("[SEP]", "</s>"), fallback=102)
        self._pad_id = self._resolve_special_id(("[PAD]", "<pad>"), fallback=0)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self.onnx_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = frozenset(inp.name for inp in self._session.get_inputs())

    def _resolve_special_id(self, candidates: tuple[str, ...], *, fallback: int) -> int:
        for tok in candidates:
            tok_id = self._tokenizer.token_to_id(tok)
            if tok_id is not None:
                return int(tok_id)
        return fallback

    @classmethod
    def from_manifest(
        cls,
        *,
        manifest_path: Path = PROJECT_ROOT / DEFAULT_MANIFEST_REL,
        base_dir: Path = PROJECT_ROOT,
        onnx_artifact_key: str = DEFAULT_ONNX_ARTIFACT_KEY,
        tokenizer_artifact_key: str = DEFAULT_TOKENIZER_ARTIFACT_KEY,
        embedder_cfg: EmbedderConfig | None = None,
        onnx_threads: int | None = None,
        head_tail: bool = True,
    ) -> BgeSmallOnnxEmbedder:
        """Verify SHA-256 digests in `results/manifest.json` (C5) before instantiating ONNX."""
        cfg = embedder_cfg or load_all_configs().train.embedder
        verified_onnx = verify_single_artifact(
            onnx_artifact_key,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        verified_tokenizer = verify_single_artifact(
            tokenizer_artifact_key,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        max_len = cfg.max_length
        max_inner = max_len - 2
        tail = min(64, max_inner // 3)
        head = max_inner - tail
        return cls(
            onnx_path=verified_onnx,
            tokenizer_path=verified_tokenizer,
            max_length=max_len,
            embedding_dim=cfg.embedding_dim,
            onnx_threads=onnx_threads if onnx_threads is not None else cfg.onnx_threads,
            head_tail=head_tail,
            head_tokens=head,
            tail_tokens=tail,
            l2_normalize=cfg.l2_normalize,
        )

    def _tokenize_to_ids(self, texts: Sequence[str]) -> list[list[int]]:
        """Tokenize texts using deterministic Blueprint B8 Head+Tail truncation."""
        safe_texts = [t if isinstance(t, str) else "" for t in texts]
        encodings = self._tokenizer.encode_batch(safe_texts, add_special_tokens=False)
        max_inner = self.max_length - 2
        sequences: list[list[int]] = []

        for enc in encodings:
            inner = enc.ids
            if len(inner) > max_inner:
                if self.head_tail and self.tail_tokens > 0:
                    h = min(self.head_tokens, max_inner)
                    t = max_inner - h
                    inner = inner[:h] + (inner[-t:] if t > 0 else [])
                else:
                    inner = inner[:max_inner]
            sequences.append([self._cls_id, *inner, self._sep_id])
        return sequences

    def _run_tokenized_batch(self, batch_seqs: Sequence[Sequence[int]]) -> np.ndarray:
        """Pad a single microbatch tightly to its own max length and run CLS + L2 ONNX inference."""
        batch_size = len(batch_seqs)
        seq_len = max(len(seq) for seq in batch_seqs)

        input_ids = np.full((batch_size, seq_len), self._pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, seq_len), dtype=np.int64)
        for row_idx, seq in enumerate(batch_seqs):
            n = len(seq)
            input_ids[row_idx, :n] = seq
            attention_mask[row_idx, :n] = 1

        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros((batch_size, seq_len), dtype=np.int64)

        outputs = self._session.run(None, feed)
        token_hidden = np.asarray(outputs[0], dtype=np.float32)
        if token_hidden.ndim != 3 or token_hidden.shape[2] != self.embedding_dim:
            raise RuntimeError(
                f"Unexpected ONNX output shape {token_hidden.shape}; expected "
                f"(batch, seq_len, {self.embedding_dim})."
            )

        # CLS pooling (`[:, 0, :]`) per Blueprint v4.0 [AUDIT-2.3] & configs/train.yaml
        cls_vecs = np.ascontiguousarray(token_hidden[:, 0, :], dtype=np.float32)
        if not np.all(np.isfinite(cls_vecs)):
            raise RuntimeError("Non-finite values detected in ONNX CLS embeddings.")

        if self.l2_normalize:
            norms = np.linalg.norm(cls_vecs, axis=1, keepdims=True)
            cls_vecs = cls_vecs / np.maximum(norms, 1e-12)
        return cls_vecs

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        sort_by_length: bool = True,
        progress_callback: Callable[[int, int, float], None] | None = None,
    ) -> np.ndarray:
        """Encode arbitrary-length text list into `(N, 384)` L2-normalized float32 embeddings."""
        total = len(texts)
        if total == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        t0 = time.perf_counter()
        out = np.empty((total, self.embedding_dim), dtype=np.float32)

        # Tokenize in chunks of 4,096 to keep peak Python list RAM bounded
        tok_chunk = 4096
        all_seqs: list[list[int]] = []
        for start in range(0, total, tok_chunk):
            all_seqs.extend(self._tokenize_to_ids(texts[start : start + tok_chunk]))

        if sort_by_length and total > batch_size:
            order = sorted(range(total), key=lambda idx: len(all_seqs[idx]))
        else:
            order = list(range(total))

        processed = 0
        for start in range(0, total, batch_size):
            batch_indices = order[start : start + batch_size]
            batch_seqs = [all_seqs[idx] for idx in batch_indices]
            vecs = self._run_tokenized_batch(batch_seqs)
            out[batch_indices] = vecs
            processed += len(batch_indices)
            if progress_callback is not None:
                progress_callback(processed, total, time.perf_counter() - t0)

        return out

    def benchmark_cpu(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 1,
        warmup: int = 3,
    ) -> EmbedderBenchmarkResult:
        """Measure authentic single-issue or batched CPU latency & throughput."""
        if not texts:
            raise ValueError("benchmark_cpu requires at least one text.")
        for idx in range(min(warmup, len(texts))):
            self.encode([texts[idx]], batch_size=1, sort_by_length=False)

        per_issue_ms: list[float] = []
        t_start = time.perf_counter()
        if batch_size == 1:
            for txt in texts:
                t0 = time.perf_counter()
                self.encode([txt], batch_size=1, sort_by_length=False)
                per_issue_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                t0 = time.perf_counter()
                self.encode(chunk, batch_size=batch_size, sort_by_length=True)
                ms_each = ((time.perf_counter() - t0) * 1000.0) / len(chunk)
                per_issue_ms.extend([ms_each] * len(chunk))
        total_sec = time.perf_counter() - t_start

        arr = np.asarray(per_issue_ms, dtype=np.float64)
        onnx_mb = self.onnx_path.stat().st_size / (1024 * 1024)
        return EmbedderBenchmarkResult(
            sample_count=len(texts),
            batch_size=batch_size,
            max_length=self.max_length,
            onnx_threads=self.onnx_threads,
            onnx_size_mb=round(onnx_mb, 3),
            total_seconds=round(total_sec, 4),
            mean_ms_per_issue=round(float(np.mean(arr)), 3),
            p50_ms_per_issue=round(float(np.percentile(arr, 50)), 3),
            p95_ms_per_issue=round(float(np.percentile(arr, 95)), 3),
            issues_per_second=round(len(texts) / max(total_sec, 1e-9), 2),
        )
