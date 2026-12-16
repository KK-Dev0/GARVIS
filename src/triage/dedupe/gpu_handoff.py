"""Stage D (Option D1) Audited GPU Embedding Handoff & Local Clustering Pipeline.

Implements all 15 safeguards required for external Colab/Kaggle T4 GPU embedding
generation across the complete `228,869`-row primary Scenario T2 corpus:
1. Exports a minimal, C6-scrubbed, zero-credential 3-column transfer Parquet
   (`row_index`, `record_uid`, `text_stripped`) plus a SHA-256 input manifest.
2. Pins exact upstream Hugging Face SHA-256 digests for `BAAI/bge-small-en-v1.5`
   (`onnx/model.onnx`, `model.safetensors`, `tokenizer.json`, `config.json`) — zero pickle.
3. Validates transferred `.npy` embeddings fail-closed (SHA-256, shape, `float32`,
   finiteness, L2 unit norm, `record_uid_order_sha256`, and optional local INT8 parity check).
4. Runs exact local `cosine > 0.95` clustering via `find_near_duplicate_clusters()` without
   ever modifying raw datasets, `t2_primary_cleaned.parquet`, or `t2_future_drift_cleaned.parquet`.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from triage import CANONICAL_CLASSES
from triage.collect.s1_open_github import FORBIDDEN_POST_CREATION_COLUMNS
from triage.config import PROJECT_ROOT, load_all_configs
from triage.dedupe.semantic_dedupe import find_near_duplicate_clusters
from triage.features.embedder import BgeSmallOnnxEmbedder
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import compute_file_sha256
from triage.security.pii import scrub_pii_and_secrets

# Exact upstream Hugging Face SHA-256 digests verified 2026-12-16 for `BAAI/bge-small-en-v1.5`
PINNED_BGE_SMALL_ARTIFACTS: dict[str, dict[str, Any]] = {
    "onnx/model.onnx": {
        "url": "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/onnx/model.onnx",
        "size_bytes": 133_093_490,
        "sha256": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    },
    "model.safetensors": {
        "url": "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/model.safetensors",
        "size_bytes": 133_466_304,
        "sha256": "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
    },
    "tokenizer.json": {
        "url": "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/tokenizer.json",
        "size_bytes": 711_396,
        "sha256": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "config.json": {
        "url": "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/config.json",
        "size_bytes": 743,
        "sha256": "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
    },
}

MINIMAL_EMBED_INPUT_SCHEMA = pa.schema(
    [
        ("row_index", pa.int64()),
        ("record_uid", pa.string()),
        ("text_stripped", pa.string()),
    ]
)

# Defensive secret-leakage scan before allowing any external transfer package
_RAW_SECRET_SCAN_RE = re.compile(
    r"(?:\bgh[pousr]_[A-Za-z0-9]{20,255}\b|"
    r"\bgithub_pat_[A-Za-z0-9_]{22,255}\b|"
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)"
)


def compute_record_uid_order_sha256(record_uids: Sequence[str]) -> str:
    """Deterministic SHA-256 over the exact ordered sequence of issue `record_uid`s."""
    hasher = hashlib.sha256()
    for uid in record_uids:
        hasher.update(uid.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def export_minimal_embedding_input(
    *,
    source_primary_parquet: Path,
    output_dir: Path,
    text_column: str = "text_stripped",
) -> dict[str, Any]:
    """Export minimal C6-scrubbed 3-column transfer Parquet + manifest for Colab/Kaggle T4 GPU.

    Strictly refuses transfer if forbidden post-creation (`t > 0`) columns exist in the
    source schema or if any unredacted secret pattern is detected in `text_stripped`.
    """
    if not source_primary_parquet.is_file():
        raise FileNotFoundError(f"Primary cleaned Parquet not found: {source_primary_parquet}")

    pf = pq.ParquetFile(source_primary_parquet)
    source_cols = set(pf.schema_arrow.names)
    leaked_cols = sorted(source_cols & set(FORBIDDEN_POST_CREATION_COLUMNS))
    if leaked_cols:
        raise ManifestIntegrityError(
            f"Refusing GPU export: forbidden post-creation columns present: {leaked_cols}"
        )

    table = pq.read_table(source_primary_parquet, columns=["record_uid", text_column])
    n_rows = table.num_rows
    record_uids = table.column("record_uid").to_pylist()
    texts = table.column(text_column).to_pylist()

    if len(set(record_uids)) != n_rows:
        raise ManifestIntegrityError("Duplicate record_uid detected in primary cleaned Parquet.")

    # Defense-in-depth C6 scrub pass before external transfer (catches unclosed PEM blocks
    # without mutating the preserved local cleaned Parquet) + strict zero-secret verification
    defense_redacted_rows = 0
    defense_redactions_total = 0
    exported_texts: list[str] = []
    secret_hits = 0
    for txt in texts:
        safe_txt = txt if isinstance(txt, str) else ""
        res = scrub_pii_and_secrets(safe_txt)
        if res.total_redactions > 0:
            defense_redacted_rows += 1
            defense_redactions_total += res.total_redactions
        if _RAW_SECRET_SCAN_RE.search(res.text):
            secret_hits += 1
        exported_texts.append(res.text)

    if secret_hits > 0:
        raise ManifestIntegrityError(
            f"Refusing GPU export: detected {secret_hits} unredacted secret pattern(s)."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = output_dir / "t2_primary_embed_input.parquet"
    out_manifest = output_dir / "t2_primary_embed_input_manifest.json"

    minimal_table = pa.Table.from_pydict(
        {
            "row_index": list(range(n_rows)),
            "record_uid": record_uids,
            "text_stripped": exported_texts,
        },
        schema=MINIMAL_EMBED_INPUT_SCHEMA,
    )
    pq.write_table(minimal_table, out_parquet, compression="zstd")

    train_cfg = load_all_configs().train
    uid_order_sha = compute_record_uid_order_sha256(record_uids)
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "stage": "Stage_D_Option_D1_GPU_Embedding_Input",
        "source_primary_parquet_name": source_primary_parquet.name,
        "source_primary_parquet_sha256": compute_file_sha256(source_primary_parquet),
        "input_parquet_filename": out_parquet.name,
        "input_parquet_bytes": out_parquet.stat().st_size,
        "input_parquet_sha256": compute_file_sha256(out_parquet),
        "row_count": n_rows,
        "record_uid_order_sha256": uid_order_sha,
        "columns_exported": list(MINIMAL_EMBED_INPUT_SCHEMA.names),
        "forbidden_post_creation_columns_present": leaked_cols,
        "defense_in_depth_c6_redacted_rows": defense_redacted_rows,
        "defense_in_depth_c6_redactions_total": defense_redactions_total,
        "unredacted_secret_hits": secret_hits,
        "preprocessing_contract": {
            "model_id": train_cfg.embedder.model_id,
            "pooling": train_cfg.embedder.pooling,
            "l2_normalize": train_cfg.embedder.l2_normalize,
            "max_length": train_cfg.embedder.max_length,
            "head_tokens": 190,
            "tail_tokens": 64,
            "embedding_dim": train_cfg.embedder.embedding_dim,
            "output_dtype": "float32",
            "text_column": text_column,
        },
        "pinned_hf_artifacts": PINNED_BGE_SMALL_ARTIFACTS,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def validate_transferred_embeddings(
    *,
    embeddings_npy_path: Path,
    provenance_json_path: Path,
    source_primary_parquet: Path,
    expected_dim: int = 384,
    norm_tolerance: float = 1e-3,
    local_parity_embedder: BgeSmallOnnxEmbedder | None = None,
    parity_sample_size: int = 16,
    min_parity_mean_cosine: float = 0.98,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fail-closed validation of transferred GPU embeddings (Safeguards #2, #4, #5, #7, #9).

    Checks SHA-256 integrity, pinned upstream model/tokenizer hashes, exact row count and
    `record_uid_order_sha256`, dtype (`float32`), shape `(N, 384)`, finiteness, unit L2 norm,
    and optional local INT8 ONNX cosine parity against sampled rows.
    """
    if not embeddings_npy_path.is_file():
        raise ManifestIntegrityError(f"Transferred embeddings file missing: {embeddings_npy_path}")
    if not provenance_json_path.is_file():
        raise ManifestIntegrityError(f"GPU provenance JSON missing: {provenance_json_path}")
    if not source_primary_parquet.is_file():
        raise ManifestIntegrityError(f"Source primary Parquet missing: {source_primary_parquet}")

    prov = json.loads(provenance_json_path.read_text(encoding="utf-8"))

    # Safeguard #9: Verify SHA-256 after transfer using constant-time comparison
    expected_emb_sha = str(prov.get("embeddings_sha256") or "").strip().lower()
    if len(expected_emb_sha) != 64:
        raise ManifestIntegrityError("Provenance JSON missing valid 64-hex `embeddings_sha256`.")
    actual_emb_sha = compute_file_sha256(embeddings_npy_path)
    if not hmac.compare_digest(actual_emb_sha, expected_emb_sha):
        raise ManifestIntegrityError(
            f"Post-transfer SHA-256 mismatch for {embeddings_npy_path.name}: "
            f"expected {expected_emb_sha}, got {actual_emb_sha}."
        )

    # Safeguard #2: Verify exact upstream model & tokenizer SHA-256 hashes recorded by GPU run
    used_artifacts = prov.get("verified_model_artifacts") or {}
    tok_sha = str(used_artifacts.get("tokenizer.json") or "").strip().lower()
    expected_tok_sha = PINNED_BGE_SMALL_ARTIFACTS["tokenizer.json"]["sha256"]
    if not hmac.compare_digest(tok_sha, expected_tok_sha):
        raise ManifestIntegrityError(
            f"GPU provenance tokenizer.json SHA-256 mismatch: expected {expected_tok_sha}, "
            f"got {tok_sha!r}."
        )
    weights_verified = False
    for weight_name in ("onnx/model.onnx", "model.safetensors"):
        if weight_name in used_artifacts:
            w_sha = str(used_artifacts[weight_name]).strip().lower()
            exp_w_sha = PINNED_BGE_SMALL_ARTIFACTS[weight_name]["sha256"]
            if not hmac.compare_digest(w_sha, exp_w_sha):
                raise ManifestIntegrityError(
                    f"GPU provenance {weight_name} SHA-256 mismatch: expected {exp_w_sha}, "
                    f"got {w_sha!r}."
                )
            weights_verified = True
    if not weights_verified:
        raise ManifestIntegrityError(
            "GPU provenance must record verified SHA-256 for `onnx/model.onnx` or "
            "`model.safetensors` (pickle/unverified weights rejected)."
        )

    # Safeguard #5: Verify exact row alignment & deterministic issue ordering
    src_tbl = pq.read_table(source_primary_parquet, columns=["record_uid", "text_stripped"])
    expected_rows = src_tbl.num_rows
    record_uids = src_tbl.column("record_uid").to_pylist()
    actual_uid_order_sha = compute_record_uid_order_sha256(record_uids)
    prov_uid_order_sha = str(prov.get("record_uid_order_sha256") or "").strip().lower()
    if not hmac.compare_digest(actual_uid_order_sha, prov_uid_order_sha):
        raise ManifestIntegrityError(
            "Row-alignment mismatch (`record_uid_order_sha256`) between GPU embeddings and "
            f"{source_primary_parquet.name}: expected {actual_uid_order_sha}, "
            f"got {prov_uid_order_sha!r}."
        )

    # Safeguards #4 & #7: Validate shape, dtype, finiteness, and L2 normalization
    embeddings = np.load(embeddings_npy_path, mmap_mode="r")
    if embeddings.shape != (expected_rows, expected_dim):
        raise ManifestIntegrityError(
            f"Embedding shape mismatch: expected {(expected_rows, expected_dim)}, "
            f"got {embeddings.shape}."
        )
    if embeddings.dtype != np.float32:
        raise ManifestIntegrityError(
            f"Embedding dtype mismatch: expected float32, got {embeddings.dtype}."
        )

    # Chunked finiteness + L2 norm check (bounded RAM on 228k rows)
    max_norm_err = 0.0
    min_norm = float("inf")
    max_norm = 0.0
    for start in range(0, expected_rows, 16_384):
        chunk = np.asarray(embeddings[start : start + 16_384], dtype=np.float32)
        if not np.all(np.isfinite(chunk)):
            end_row = start + len(chunk)
            raise ManifestIntegrityError(
                f"Non-finite (NaN/Inf) embedding values detected in rows {start}..{end_row}."
            )
        norms = np.linalg.norm(chunk, axis=1)
        min_norm = min(min_norm, float(np.min(norms)))
        max_norm = max(max_norm, float(np.max(norms)))
        max_norm_err = max(max_norm_err, float(np.max(np.abs(norms - 1.0))))

    if max_norm_err > norm_tolerance:
        raise ManifestIntegrityError(
            f"L2 normalization invariant violated: max | ||v||_2 - 1.0 | = {max_norm_err:.6f} "
            f"(tolerance {norm_tolerance})."
        )

    parity_stats: dict[str, Any] | None = None
    if local_parity_embedder is not None and expected_rows > 0:
        sample_n = min(parity_sample_size, expected_rows)
        step = max(1, expected_rows // sample_n)
        idxs = list(range(0, expected_rows, step))[:sample_n]
        texts = src_tbl.column("text_stripped").to_pylist()
        sample_texts = [texts[i] for i in idxs]
        local_vecs = local_parity_embedder.encode(sample_texts, batch_size=8, sort_by_length=False)
        gpu_vecs = np.asarray(embeddings[idxs], dtype=np.float32)
        cosines = np.sum(local_vecs * gpu_vecs, axis=1)
        mean_cos = float(np.mean(cosines))
        min_cos = float(np.min(cosines))
        parity_stats = {
            "sample_count": sample_n,
            "mean_cosine_gpu_vs_local_int8": round(mean_cos, 6),
            "min_cosine_gpu_vs_local_int8": round(min_cos, 6),
        }
        if mean_cos < min_parity_mean_cosine:
            raise ManifestIntegrityError(
                f"GPU-vs-local INT8 parity check failed: mean cosine={mean_cos:.6f} "
                f"< {min_parity_mean_cosine:.4f}. Possible row misalignment or model mismatch."
            )

    validation_report = {
        "validated_at_utc": datetime.now(UTC).isoformat(),
        "embeddings_npy_path": str(embeddings_npy_path),
        "embeddings_sha256_verified": actual_emb_sha,
        "record_uid_order_sha256_verified": actual_uid_order_sha,
        "shape": list(embeddings.shape),
        "dtype": str(embeddings.dtype),
        "all_finite": True,
        "min_l2_norm": round(min_norm, 6),
        "max_l2_norm": round(max_norm, 6),
        "max_l2_norm_error": round(max_norm_err, 6),
        "local_int8_parity": parity_stats,
        "gpu_provenance": prov,
    }
    return embeddings, validation_report


def verify_and_run_local_dedup_from_gpu_embeddings(
    *,
    source_primary_parquet: Path,
    future_drift_parquet: Path,
    embeddings_npy_path: Path,
    provenance_json_path: Path,
    output_deduped_parquet: Path,
    output_clusters_jsonl: Path,
    output_report_json: Path,
    cosine_threshold: float = 0.95,
    search_block_size: int = 512,
    run_local_int8_parity_check: bool = True,
    base_dir: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Verify transferred GPU embeddings and run exact local `cosine > 0.95` clustering.

    Enforces Safeguards #9-#15: never overwrites raw or cleaned Parquets, preserves
    `t2_future_drift_cleaned.parquet` untouched, verifies zero `t > 0` columns, and logs
    complete cluster provenance and exact counts.
    """
    t0 = time.perf_counter()
    if output_deduped_parquet.resolve() == source_primary_parquet.resolve():
        raise ValueError("output_deduped_parquet must NOT overwrite source_primary_parquet.")

    # Verify future-drift dataset exists separately and record hash before clustering
    future_sha_before = (
        compute_file_sha256(future_drift_parquet) if future_drift_parquet.is_file() else None
    )
    source_sha_before = compute_file_sha256(source_primary_parquet)

    parity_embedder = (
        BgeSmallOnnxEmbedder.from_manifest(
            manifest_path=base_dir / "results" / "manifest.json",
            base_dir=base_dir,
        )
        if run_local_int8_parity_check
        else None
    )

    embeddings, val_report = validate_transferred_embeddings(
        embeddings_npy_path=embeddings_npy_path,
        provenance_json_path=provenance_json_path,
        source_primary_parquet=source_primary_parquet,
        local_parity_embedder=parity_embedder,
    )

    table = pq.read_table(source_primary_parquet)
    leaked_cols = sorted(set(table.schema.names) & set(FORBIDDEN_POST_CREATION_COLUMNS))
    if leaked_cols:
        raise ManifestIntegrityError(
            f"Forbidden post-creation columns detected in primary Parquet: {leaked_cols}"
        )

    record_uids = table.column("record_uid").to_pylist()
    repos = table.column("repo_full_name").to_pylist()
    created_at_utcs = table.column("created_at_utc").to_pylist()
    canonical_labels = table.column("canonical_label").to_pylist()
    partitions = table.column("protocol_t1_partition").to_pylist()
    content_sha256s = table.column("content_sha256").to_pylist()
    texts = table.column("text_stripped").to_pylist()

    before_classes: Counter[str] = Counter(canonical_labels)
    before_60d_classes: Counter[str] = Counter(
        lbl
        for lbl, part in zip(canonical_labels, partitions, strict=True)
        if part == "primary_temporal_window"
    )
    before_per_repo: Counter[str] = Counter(repos)

    t_search = time.perf_counter()
    kept_orig_indices, removed_records, dedup_summary = find_near_duplicate_clusters(
        record_uids=record_uids,
        repos=repos,
        created_at_utcs=created_at_utcs,
        canonical_labels=canonical_labels,
        partitions=partitions,
        content_sha256s=content_sha256s,
        texts_stripped=texts,
        embeddings=embeddings,
        cosine_threshold=cosine_threshold,
        block_size=search_block_size,
    )
    search_elapsed = time.perf_counter() - t_search

    output_deduped_parquet.parent.mkdir(parents=True, exist_ok=True)
    output_clusters_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_report_json.parent.mkdir(parents=True, exist_ok=True)

    kept_table = table.take(pa.array(kept_orig_indices, type=pa.int64()))
    pq.write_table(kept_table, output_deduped_parquet, compression="zstd")

    with output_clusters_jsonl.open("w", encoding="utf-8") as fh:
        for rec in removed_records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    # Confirm source primary & future-drift Parquets were untouched
    source_sha_after = compute_file_sha256(source_primary_parquet)
    future_sha_after = (
        compute_file_sha256(future_drift_parquet) if future_drift_parquet.is_file() else None
    )
    if source_sha_after != source_sha_before or future_sha_after != future_sha_before:
        raise ManifestIntegrityError("Source primary or future-drift Parquet mutated unexpectedly.")

    after_labels = kept_table.column("canonical_label").to_pylist()
    after_partitions = kept_table.column("protocol_t1_partition").to_pylist()
    after_repos = kept_table.column("repo_full_name").to_pylist()
    after_classes: Counter[str] = Counter(after_labels)
    after_60d_classes: Counter[str] = Counter(
        lbl
        for lbl, part in zip(after_labels, after_partitions, strict=True)
        if part == "primary_temporal_window"
    )
    after_per_repo: Counter[str] = Counter(after_repos)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "stage": "BP-11_pre_split_semantic_deduplication_option_D1",
        "splits_frozen": False,
        "priority_map_modified": False,
        "forbidden_post_creation_columns_present": leaked_cols,
        "source_primary_parquet": str(source_primary_parquet),
        "source_primary_parquet_sha256": source_sha_after,
        "future_drift_parquet_preserved_sha256": future_sha_after,
        "output_deduped_parquet": str(output_deduped_parquet),
        "output_deduped_parquet_sha256": compute_file_sha256(output_deduped_parquet),
        "output_clusters_jsonl": str(output_clusters_jsonl),
        "output_clusters_jsonl_sha256": compute_file_sha256(output_clusters_jsonl),
        "embedding_validation": val_report,
        "local_clustering_elapsed_seconds": round(search_elapsed, 2),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "dedup_summary": dedup_summary,
        "before_total": table.num_rows,
        "after_total": kept_table.num_rows,
        "before_classes": {c: before_classes[c] for c in CANONICAL_CLASSES},
        "after_classes": {c: after_classes[c] for c in CANONICAL_CLASSES},
        "before_60d_total": sum(before_60d_classes.values()),
        "before_60d_classes": {c: before_60d_classes[c] for c in CANONICAL_CLASSES},
        "after_60d_total": sum(after_60d_classes.values()),
        "after_60d_classes": {c: after_60d_classes[c] for c in CANONICAL_CLASSES},
        "per_repo_delta": {
            repo: {
                "before": before_per_repo[repo],
                "after": after_per_repo[repo],
                "removed": before_per_repo[repo] - after_per_repo[repo],
            }
            for repo in sorted(before_per_repo.keys())
        },
    }
    output_report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m triage.dedupe.gpu_handoff",
        description="GARVIS Stage D Option D1 audited GPU handoff export & local clustering.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export minimal C6-scrubbed Parquet + manifest for GPU.")
    p_exp.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_primary_cleaned.parquet",
    )
    p_exp.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "gpu_handoff",
    )

    p_run = sub.add_parser(
        "verify-and-cluster",
        help="Verify GPU embeddings SHA-256/alignment and run local cosine > 0.95 dedup.",
    )
    p_run.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_primary_cleaned.parquet",
    )
    p_run.add_argument(
        "--future",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_future_drift_cleaned.parquet",
    )
    p_run.add_argument(
        "--embeddings",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff"
        / "t2_primary_bge_embeddings.npy",
    )
    p_run.add_argument(
        "--provenance",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff"
        / "t2_primary_bge_embeddings_provenance.json",
    )
    p_run.add_argument(
        "--out-parquet",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_primary_deduped.parquet",
    )
    p_run.add_argument(
        "--out-clusters",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_semantic_dedup_clusters.jsonl",
    )
    p_run.add_argument(
        "--out-report",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_semantic_dedup_report.json",
    )
    p_run.add_argument("--threshold", type=float, default=0.95)
    p_run.add_argument("--block-size", type=int, default=512)
    p_run.add_argument("--skip-parity-check", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "export":
        manifest = export_minimal_embedding_input(
            source_primary_parquet=args.source,
            output_dir=args.out_dir,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "verify-and-cluster":
        report = verify_and_run_local_dedup_from_gpu_embeddings(
            source_primary_parquet=args.source,
            future_drift_parquet=args.future,
            embeddings_npy_path=args.embeddings,
            provenance_json_path=args.provenance,
            output_deduped_parquet=args.out_parquet,
            output_clusters_jsonl=args.out_clusters,
            output_report_json=args.out_report,
            cosine_threshold=args.threshold,
            search_block_size=args.block_size,
            run_local_int8_parity_check=not args.skip_parity_check,
        )
        print(json.dumps(report, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
