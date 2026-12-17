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
from triage.dedupe.semantic_dedupe import find_near_duplicate_clusters_detailed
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
    output_flagged_jsonl: Path | None = None,
    cosine_threshold: float = 0.95,
    search_block_size: int = 512,
    run_local_int8_parity_check: bool = True,
    base_dir: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Verify transferred GPU embeddings and run star-bounded `cosine > 0.95` clustering.

    Enforces Safeguards #9-#15 & Workstream 2A/2B: never overwrites raw or cleaned Parquets,
    preserves future-drift Parquet untouched, verifies zero `t > 0` columns, enforces the
    hard `cosine_to_canonical > cosine_threshold` invariant, exports flagged false-positive
    candidates, and logs complete cluster provenance.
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
    kept_orig_indices, removed_records, flagged_records, dedup_summary = (
        find_near_duplicate_clusters_detailed(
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
    )
    search_elapsed = time.perf_counter() - t_search

    # Fail-closed acceptance guard: NEVER create deduplicated dataset if any invariant fails
    if dedup_summary["canonical_similarity_stats"]["count_le_threshold"] != 0:
        raise ManifestIntegrityError(
            "Refusing to write deduplicated dataset: canonical similarity <= threshold detected."
        )
    if dedup_summary["removed_with_label_conflict"] != 0:
        raise ManifestIntegrityError(
            "Refusing to write deduplicated dataset: conflicting-label merge detected."
        )
    kept_uid_set = {record_uids[i] for i in kept_orig_indices}
    removed_uid_set = {rec.removed_record_uid for rec in removed_records}
    if (
        len(kept_orig_indices) + len(removed_records) != table.num_rows
        or not kept_uid_set.isdisjoint(removed_uid_set)
        or len(kept_uid_set | removed_uid_set) != table.num_rows
    ):
        raise ManifestIntegrityError(
            "Refusing to write deduplicated dataset: exact partition invariant "
            f"(input={table.num_rows} == kept={len(kept_orig_indices)} + "
            f"removed={len(removed_records)}, disjoint) failed."
        )

    output_deduped_parquet.parent.mkdir(parents=True, exist_ok=True)
    output_clusters_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_report_json.parent.mkdir(parents=True, exist_ok=True)

    kept_table = table.take(pa.array(kept_orig_indices, type=pa.int64()))
    pq.write_table(kept_table, output_deduped_parquet, compression="zstd")

    with output_clusters_jsonl.open("w", encoding="utf-8") as fh:
        for rec in removed_records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    flagged_sha: str | None = None
    if output_flagged_jsonl is not None:
        output_flagged_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with output_flagged_jsonl.open("w", encoding="utf-8") as fh:
            for frec in flagged_records:
                fh.write(json.dumps(frec.to_dict(), ensure_ascii=False) + "\n")
        flagged_sha = compute_file_sha256(output_flagged_jsonl)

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
        "stage": "BP-11_pre_split_semantic_deduplication_star_bounded_v2",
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
        "output_flagged_jsonl": str(output_flagged_jsonl) if output_flagged_jsonl else None,
        "output_flagged_jsonl_sha256": flagged_sha,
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


def export_v2_embedding_handoff(
    *,
    v2_primary_parquet: Path,
    v1_embed_input_parquet: Path,
    v1_embeddings_npy_path: Path,
    output_dir: Path,
    text_column: str = "text_stripped",
) -> dict[str, Any]:
    """Export Workstream 2D dual-mode T4 GPU packages (delta-patch + full-regen) & changed UIDs.

    Compares every defense-in-depth C6-scrubbed v2 `text_stripped` against the exact text
    embedded in v1 (`t2_primary_embed_input.parquet`). Preserves all original v1 artifacts
    untouched while exporting:
    1. `t2_v2_changed_embed_input.parquet` + manifest (ONLY changed/new rows -> ~5-6 min T4 patch)
    2. `t2_v2_full_embed_input.parquet` + manifest (ALL v2 rows -> ~16 min T4 full regen)
    3. `v2_changed_record_uids.jsonl` (exact ordered list of changed `record_uid`s + repos)
    4. `v2_embedding_delta_manifest.json` (complete cryptographic delta provenance)
    """
    for p, label in (
        (v2_primary_parquet, "v2 primary Parquet"),
        (v1_embed_input_parquet, "v1 embed input Parquet"),
        (v1_embeddings_npy_path, "v1 embeddings .npy"),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"{label} not found: {p}")

    pf_v2 = pq.ParquetFile(v2_primary_parquet)
    leaked_cols = sorted(set(pf_v2.schema_arrow.names) & set(FORBIDDEN_POST_CREATION_COLUMNS))
    if leaked_cols:
        raise ManifestIntegrityError(
            f"Refusing v2 GPU export: forbidden post-creation columns present: {leaked_cols}"
        )

    v1_tbl = pq.read_table(v1_embed_input_parquet, columns=["record_uid", "text_stripped"])
    v1_uid_to_text: dict[str, str] = {
        uid: txt
        for uid, txt in zip(
            v1_tbl.column("record_uid").to_pylist(),
            v1_tbl.column("text_stripped").to_pylist(),
            strict=True,
        )
    }
    v1_uids_set = set(v1_uid_to_text.keys())

    v2_tbl = pq.read_table(
        v2_primary_parquet, columns=["record_uid", "repo_full_name", text_column]
    )
    v2_uids = v2_tbl.column("record_uid").to_pylist()
    v2_repos = v2_tbl.column("repo_full_name").to_pylist()
    v2_raw_texts = v2_tbl.column(text_column).to_pylist()
    n_v2 = len(v2_uids)
    if len(set(v2_uids)) != n_v2:
        raise ManifestIntegrityError("Duplicate record_uid detected in v2 primary Parquet.")

    v2_safe_texts: list[str] = []
    secret_hits = 0
    defense_redacted_rows = 0
    for txt in v2_raw_texts:
        safe_txt = txt if isinstance(txt, str) else ""
        res = scrub_pii_and_secrets(safe_txt)
        if res.total_redactions > 0:
            defense_redacted_rows += 1
        if _RAW_SECRET_SCAN_RE.search(res.text):
            secret_hits += 1
        v2_safe_texts.append(res.text)

    if secret_hits > 0:
        raise ManifestIntegrityError(
            f"Refusing v2 GPU export: detected {secret_hits} unredacted secret pattern(s)."
        )

    changed_row_indices: list[int] = []
    changed_uids: list[str] = []
    changed_texts: list[str] = []
    changed_by_repo: Counter[str] = Counter()
    unchanged_count = 0
    new_uid_count = 0

    for idx, (uid, repo, safe_txt) in enumerate(zip(v2_uids, v2_repos, v2_safe_texts, strict=True)):
        v1_txt = v1_uid_to_text.get(uid)
        if v1_txt is not None and v1_txt == safe_txt:
            unchanged_count += 1
        else:
            if v1_txt is None:
                new_uid_count += 1
            changed_row_indices.append(idx)
            changed_uids.append(uid)
            changed_texts.append(safe_txt)
            changed_by_repo[repo] += 1

    dropped_from_v1_uids = sorted(v1_uids_set - set(v2_uids))

    output_dir.mkdir(parents=True, exist_ok=True)
    changed_pq = output_dir / "t2_v2_changed_embed_input.parquet"
    changed_man_path = output_dir / "t2_v2_changed_embed_input_manifest.json"
    full_pq = output_dir / "t2_v2_full_embed_input.parquet"
    full_man_path = output_dir / "t2_v2_full_embed_input_manifest.json"
    changed_uids_jsonl = output_dir / "v2_changed_record_uids.jsonl"
    delta_man_path = output_dir / "v2_embedding_delta_manifest.json"

    pq.write_table(
        pa.Table.from_pydict(
            {
                "row_index": list(range(len(changed_uids))),
                "record_uid": changed_uids,
                "text_stripped": changed_texts,
            },
            schema=MINIMAL_EMBED_INPUT_SCHEMA,
        ),
        changed_pq,
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pydict(
            {
                "row_index": list(range(n_v2)),
                "record_uid": v2_uids,
                "text_stripped": v2_safe_texts,
            },
            schema=MINIMAL_EMBED_INPUT_SCHEMA,
        ),
        full_pq,
        compression="zstd",
    )

    with changed_uids_jsonl.open("w", encoding="utf-8") as fh:
        for delta_idx, (v2_idx, uid) in enumerate(
            zip(changed_row_indices, changed_uids, strict=True)
        ):
            fh.write(
                json.dumps(
                    {
                        "delta_row_index": delta_idx,
                        "v2_row_index": v2_idx,
                        "record_uid": uid,
                        "repo_full_name": v2_repos[v2_idx],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    train_cfg = load_all_configs().train
    preproc_contract = {
        "model_id": train_cfg.embedder.model_id,
        "pooling": train_cfg.embedder.pooling,
        "l2_normalize": train_cfg.embedder.l2_normalize,
        "max_length": train_cfg.embedder.max_length,
        "head_tokens": 190,
        "tail_tokens": 64,
        "embedding_dim": train_cfg.embedder.embedding_dim,
        "output_dtype": "float32",
        "text_column": text_column,
    }
    now_iso = datetime.now(UTC).isoformat()
    v2_src_sha = compute_file_sha256(v2_primary_parquet)
    changed_pq_sha = compute_file_sha256(changed_pq)
    full_pq_sha = compute_file_sha256(full_pq)
    changed_order_sha = compute_record_uid_order_sha256(changed_uids)
    full_order_sha = compute_record_uid_order_sha256(v2_uids)

    changed_manifest = {
        "schema_version": "1.0",
        "generated_at_utc": now_iso,
        "stage": "Stage_D_v2_Delta_Patch_GPU_Embedding_Input",
        "source_primary_parquet_name": v2_primary_parquet.name,
        "source_primary_parquet_sha256": v2_src_sha,
        "input_parquet_filename": changed_pq.name,
        "input_parquet_bytes": changed_pq.stat().st_size,
        "input_parquet_sha256": changed_pq_sha,
        "row_count": len(changed_uids),
        "record_uid_order_sha256": changed_order_sha,
        "columns_exported": list(MINIMAL_EMBED_INPUT_SCHEMA.names),
        "forbidden_post_creation_columns_present": leaked_cols,
        "unredacted_secret_hits": secret_hits,
        "preprocessing_contract": preproc_contract,
        "pinned_hf_artifacts": PINNED_BGE_SMALL_ARTIFACTS,
    }
    full_manifest = {
        "schema_version": "1.0",
        "generated_at_utc": now_iso,
        "stage": "Stage_D_v2_Full_Regen_GPU_Embedding_Input",
        "source_primary_parquet_name": v2_primary_parquet.name,
        "source_primary_parquet_sha256": v2_src_sha,
        "input_parquet_filename": full_pq.name,
        "input_parquet_bytes": full_pq.stat().st_size,
        "input_parquet_sha256": full_pq_sha,
        "row_count": n_v2,
        "record_uid_order_sha256": full_order_sha,
        "columns_exported": list(MINIMAL_EMBED_INPUT_SCHEMA.names),
        "forbidden_post_creation_columns_present": leaked_cols,
        "defense_in_depth_c6_redacted_rows": defense_redacted_rows,
        "unredacted_secret_hits": secret_hits,
        "preprocessing_contract": preproc_contract,
        "pinned_hf_artifacts": PINNED_BGE_SMALL_ARTIFACTS,
    }
    changed_man_path.write_text(json.dumps(changed_manifest, indent=2) + "\n", encoding="utf-8")
    full_man_path.write_text(json.dumps(full_manifest, indent=2) + "\n", encoding="utf-8")

    delta_manifest = {
        "schema_version": "1.0",
        "generated_at_utc": now_iso,
        "stage": "Stage_D_v2_Embedding_Delta_Audit",
        "v1_embed_input_parquet_sha256": compute_file_sha256(v1_embed_input_parquet),
        "v1_embeddings_npy_sha256": compute_file_sha256(v1_embeddings_npy_path),
        "v1_row_count": len(v1_uids_set),
        "v2_primary_parquet_sha256": v2_src_sha,
        "v2_row_count": n_v2,
        "unchanged_reusable_rows": unchanged_count,
        "changed_rows_requiring_reembed": len(changed_uids),
        "changed_rows_pct_of_v2": round(100.0 * len(changed_uids) / max(n_v2, 1), 2),
        "new_uids_not_in_v1": new_uid_count,
        "dropped_uids_from_v1_count": len(dropped_from_v1_uids),
        "changed_rows_by_repo": dict(sorted(changed_by_repo.items(), key=lambda kv: -kv[1])),
        "changed_record_uids_jsonl": changed_uids_jsonl.name,
        "changed_record_uids_jsonl_sha256": compute_file_sha256(changed_uids_jsonl),
        "delta_patch_package": {
            "parquet": changed_pq.name,
            "parquet_bytes": changed_pq.stat().st_size,
            "parquet_sha256": changed_pq_sha,
            "manifest": changed_man_path.name,
            "row_count": len(changed_uids),
            "record_uid_order_sha256": changed_order_sha,
            "estimated_t4_minutes_at_229_iss_s": round(len(changed_uids) / 228.86 / 60.0, 2),
        },
        "full_regen_package": {
            "parquet": full_pq.name,
            "parquet_bytes": full_pq.stat().st_size,
            "parquet_sha256": full_pq_sha,
            "manifest": full_man_path.name,
            "row_count": n_v2,
            "record_uid_order_sha256": full_order_sha,
            "estimated_t4_minutes_at_229_iss_s": round(n_v2 / 228.86 / 60.0, 2),
        },
    }
    delta_man_path.write_text(json.dumps(delta_manifest, indent=2) + "\n", encoding="utf-8")
    return delta_manifest


def assemble_and_verify_v2_embeddings(
    *,
    v2_primary_parquet: Path,
    v1_embed_input_parquet: Path,
    v1_embeddings_npy_path: Path,
    v1_provenance_json_path: Path,
    delta_embed_input_parquet: Path,
    delta_embeddings_npy_path: Path,
    delta_provenance_json_path: Path,
    output_v2_embeddings_npy: Path,
    output_v2_provenance_json: Path,
    expected_dim: int = 384,
    norm_tolerance: float = 1e-3,
    local_parity_embedder: BgeSmallOnnxEmbedder | None = None,
    parity_sample_per_stratum: int = 16,
    min_parity_mean_cosine: float = 0.98,
) -> dict[str, Any]:
    """Fail-closed row-aligned assembly of v2 embeddings from verified v1 reuse + T4 delta patch.

    Verifies BOTH source `.npy` files (SHA-256, pinned HF model/tokenizer hashes, FP32, finiteness,
    L2 norm, UID order), proves every reused v1 row has byte-identical scrubbed `text_stripped`
    to v2, writes row-aligned `output_v2_embeddings_npy` + dual-provenance JSON, and enforces
    `>= 0.98` local INT8 ONNX parity independently on BOTH reused AND newly patched strata.
    """
    # 1. Fail-closed verification of v1 source embeddings & delta patch embeddings
    v1_arr, v1_val = validate_transferred_embeddings(
        embeddings_npy_path=v1_embeddings_npy_path,
        provenance_json_path=v1_provenance_json_path,
        source_primary_parquet=v1_embed_input_parquet,
        expected_dim=expected_dim,
        norm_tolerance=norm_tolerance,
        local_parity_embedder=None,
    )
    delta_arr, delta_val = validate_transferred_embeddings(
        embeddings_npy_path=delta_embeddings_npy_path,
        provenance_json_path=delta_provenance_json_path,
        source_primary_parquet=delta_embed_input_parquet,
        expected_dim=expected_dim,
        norm_tolerance=norm_tolerance,
        local_parity_embedder=None,
    )

    v1_tbl = pq.read_table(v1_embed_input_parquet, columns=["record_uid", "text_stripped"])
    v1_uid_map: dict[str, tuple[int, str]] = {
        uid: (idx, txt)
        for idx, (uid, txt) in enumerate(
            zip(
                v1_tbl.column("record_uid").to_pylist(),
                v1_tbl.column("text_stripped").to_pylist(),
                strict=True,
            )
        )
    }

    d_tbl = pq.read_table(delta_embed_input_parquet, columns=["record_uid", "text_stripped"])
    delta_uid_map: dict[str, tuple[int, str]] = {
        uid: (idx, txt)
        for idx, (uid, txt) in enumerate(
            zip(
                d_tbl.column("record_uid").to_pylist(),
                d_tbl.column("text_stripped").to_pylist(),
                strict=True,
            )
        )
    }

    v2_tbl = pq.read_table(v2_primary_parquet, columns=["record_uid", "text_stripped"])
    v2_uids = v2_tbl.column("record_uid").to_pylist()
    v2_texts = [
        scrub_pii_and_secrets(t or "").text for t in v2_tbl.column("text_stripped").to_pylist()
    ]
    n_v2 = len(v2_uids)

    output_v2_embeddings_npy.parent.mkdir(parents=True, exist_ok=True)
    out_arr = np.empty((n_v2, expected_dim), dtype=np.float32)

    reused_indices: list[int] = []
    patched_indices: list[int] = []

    for v2_i, (uid, safe_txt) in enumerate(zip(v2_uids, v2_texts, strict=True)):
        if uid in delta_uid_map:
            d_i, d_txt = delta_uid_map[uid]
            if d_txt != safe_txt:
                raise ManifestIntegrityError(
                    f"Delta text mismatch for patched record_uid '{uid}' at v2 row {v2_i}."
                )
            out_arr[v2_i] = delta_arr[d_i]
            patched_indices.append(v2_i)
        elif uid in v1_uid_map:
            v1_i, v1_txt = v1_uid_map[uid]
            if v1_txt != safe_txt:
                raise ManifestIntegrityError(
                    f"Modified record_uid '{uid}' at v2 row {v2_i} missing from delta patch!"
                )
            out_arr[v2_i] = v1_arr[v1_i]
            reused_indices.append(v2_i)
        else:
            raise ManifestIntegrityError(
                f"Record_uid '{uid}' at v2 row {v2_i} absent from both v1 and delta embeddings."
            )

    if len(patched_indices) != len(delta_uid_map):
        raise ManifestIntegrityError(
            f"Unused delta patch rows: applied {len(patched_indices)} of {len(delta_uid_map)}."
        )

    norms = np.linalg.norm(out_arr, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0))) if n_v2 else 0.0
    if not np.all(np.isfinite(out_arr)) or max_norm_err > norm_tolerance:
        raise ManifestIntegrityError(
            f"Assembled v2 embeddings failed finite/L2 check (max_norm_err={max_norm_err:.6f})."
        )

    parity_report: dict[str, Any] | None = None
    if local_parity_embedder is not None and n_v2 > 0:
        parity_report = {}
        for stratum_name, idxs_pool in (
            ("reused_v1", reused_indices),
            ("patched_v2", patched_indices),
        ):
            if not idxs_pool:
                parity_report[stratum_name] = {"sample_count": 0}
                continue
            k = min(parity_sample_per_stratum, len(idxs_pool))
            step = max(1, len(idxs_pool) // k)
            chosen = idxs_pool[::step][:k]
            local_vecs = local_parity_embedder.encode(
                [v2_texts[i] for i in chosen], batch_size=8, sort_by_length=False
            )
            cosines = np.sum(local_vecs * out_arr[chosen], axis=1)
            mean_c = float(np.mean(cosines))
            min_c = float(np.min(cosines))
            parity_report[stratum_name] = {
                "sample_count": k,
                "mean_cosine_gpu_vs_local_int8": round(mean_c, 6),
                "min_cosine_gpu_vs_local_int8": round(min_c, 6),
            }
            if mean_c < min_parity_mean_cosine:
                raise ManifestIntegrityError(
                    f"Stratified parity check failed on '{stratum_name}': "
                    f"mean cosine={mean_c:.6f} < {min_parity_mean_cosine:.4f}."
                )

    np.save(output_v2_embeddings_npy, out_arr)
    out_sha = compute_file_sha256(output_v2_embeddings_npy)
    v2_order_sha = compute_record_uid_order_sha256(v2_uids)

    delta_prov = delta_val["gpu_provenance"]
    v2_prov = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "stage": "Stage_D_v2_Assembled_Patched_GPU_Embeddings",
        "assembly_mode": "row_aligned_v1_reuse_plus_t4_delta_patch",
        "model_id": delta_prov.get("model_id", "BAAI/bge-small-en-v1.5"),
        "verified_model_artifacts": delta_prov["verified_model_artifacts"],
        "preprocessing_contract": delta_prov.get("preprocessing_contract"),
        "row_count": n_v2,
        "reused_from_v1_count": len(reused_indices),
        "patched_from_delta_count": len(patched_indices),
        "record_uid_order_sha256": v2_order_sha,
        "embeddings_filename": output_v2_embeddings_npy.name,
        "embeddings_bytes": output_v2_embeddings_npy.stat().st_size,
        "embeddings_sha256": out_sha,
        "source_provenance": {
            "v1_embeddings_sha256": v1_val["embeddings_sha256_verified"],
            "v1_record_uid_order_sha256": v1_val["record_uid_order_sha256_verified"],
            "delta_embeddings_sha256": delta_val["embeddings_sha256_verified"],
            "delta_record_uid_order_sha256": delta_val["record_uid_order_sha256_verified"],
        },
        "validation": {
            "shape": list(out_arr.shape),
            "dtype": str(out_arr.dtype),
            "all_finite": True,
            "min_l2_norm": round(float(np.min(norms)), 6) if n_v2 else None,
            "max_l2_norm": round(float(np.max(norms)), 6) if n_v2 else None,
            "max_l2_norm_error": round(max_norm_err, 7),
            "stratified_local_int8_parity": parity_report,
        },
    }
    output_v2_provenance_json.write_text(json.dumps(v2_prov, indent=2) + "\n", encoding="utf-8")
    return v2_prov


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
        "--out-flagged",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_semantic_dedup_flagged.jsonl",
    )
    p_run.add_argument(
        "--out-report",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_semantic_dedup_report.json",
    )
    p_run.add_argument("--threshold", type=float, default=0.95)
    p_run.add_argument("--block-size", type=int, default=512)
    p_run.add_argument("--skip-parity-check", action="store_true")

    p_v2 = sub.add_parser(
        "export-v2-delta",
        help="Export exact v2 delta-patch & full-regen T4 GPU transfer packages.",
    )
    p_v2.add_argument(
        "--v2-source",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_primary_cleaned_v2.parquet",
    )
    p_v2.add_argument(
        "--v1-embed-input",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff"
        / "t2_primary_embed_input.parquet",
    )
    p_v2.add_argument(
        "--v1-embeddings",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff"
        / "t2_primary_bge_embeddings.npy",
    )
    p_v2.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "gpu_handoff_v2",
    )

    p_asm = sub.add_parser(
        "assemble-v2",
        help="Assemble & verify row-aligned v2 embeddings from v1 reuse + T4 delta patch.",
    )
    p_asm.add_argument(
        "--v2-source",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "t2_primary_cleaned_v2.parquet",
    )
    p_asm.add_argument(
        "--v1-embed-input",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff"
        / "t2_primary_embed_input.parquet",
    )
    p_asm.add_argument(
        "--v1-embeddings",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff"
        / "t2_primary_bge_embeddings.npy",
    )
    p_asm.add_argument(
        "--v1-provenance",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff"
        / "t2_primary_bge_embeddings_provenance.json",
    )
    p_asm.add_argument(
        "--delta-embed-input",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff_v2"
        / "t2_v2_changed_embed_input.parquet",
    )
    p_asm.add_argument(
        "--delta-embeddings",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff_v2"
        / "t2_v2_changed_bge_embeddings.npy",
    )
    p_asm.add_argument(
        "--delta-provenance",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff_v2"
        / "t2_v2_changed_bge_embeddings_provenance.json",
    )
    p_asm.add_argument(
        "--out-embeddings",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff_v2"
        / "t2_v2_primary_bge_embeddings.npy",
    )
    p_asm.add_argument(
        "--out-provenance",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "gpu_handoff_v2"
        / "t2_v2_primary_bge_embeddings_provenance.json",
    )
    p_asm.add_argument("--skip-parity-check", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "export":
        manifest = export_minimal_embedding_input(
            source_primary_parquet=args.source,
            output_dir=args.out_dir,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "export-v2-delta":
        manifest = export_v2_embedding_handoff(
            v2_primary_parquet=args.v2_source,
            v1_embed_input_parquet=args.v1_embed_input,
            v1_embeddings_npy_path=args.v1_embeddings,
            output_dir=args.out_dir,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "assemble-v2":
        embedder = (
            BgeSmallOnnxEmbedder.from_manifest(
                manifest_path=PROJECT_ROOT / "results" / "manifest.json",
                base_dir=PROJECT_ROOT,
            )
            if not args.skip_parity_check
            else None
        )
        prov = assemble_and_verify_v2_embeddings(
            v2_primary_parquet=args.v2_source,
            v1_embed_input_parquet=args.v1_embed_input,
            v1_embeddings_npy_path=args.v1_embeddings,
            v1_provenance_json_path=args.v1_provenance,
            delta_embed_input_parquet=args.delta_embed_input,
            delta_embeddings_npy_path=args.delta_embeddings,
            delta_provenance_json_path=args.delta_provenance,
            output_v2_embeddings_npy=args.out_embeddings,
            output_v2_provenance_json=args.out_provenance,
            local_parity_embedder=embedder,
        )
        print(json.dumps(prov, indent=2))
        return 0

    if args.cmd == "verify-and-cluster":
        report = verify_and_run_local_dedup_from_gpu_embeddings(
            source_primary_parquet=args.source,
            future_drift_parquet=args.future,
            embeddings_npy_path=args.embeddings,
            provenance_json_path=args.provenance,
            output_deduped_parquet=args.out_parquet,
            output_clusters_jsonl=args.out_clusters,
            output_flagged_jsonl=args.out_flagged,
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
