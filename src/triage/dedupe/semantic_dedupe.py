"""Stage D (BP-11) Pre-Split Exact & Semantic Near-Deduplication (`cosine > 0.95`).

Executes strictly BEFORE dataset splitting (Blueprint v4.0 §3 B3 #2 & §6 Step 2 #6):
1. Sorts records canonically by `(created_at_utc ASC, record_uid ASC)` so the earliest
   chronological issue always serves as the cluster representative (preventing
   historical-train -> trailing-60d temporal leakage).
2. Deduplicates exact `content_sha256` and exact `text_stripped` matches first.
3. Runs exact blocked cosine similarity search (`E_block @ E.T > threshold`) over
   L2-normalized `BAAI/bge-small-en-v1.5` int8 ONNX embeddings with Union-Find
   clustering (bounded transient RAM, zero approximation error).
4. Logs complete removed-cluster provenance to JSONL and produces a structured
   before/after deduplication report JSON.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from triage import CANONICAL_CLASSES
from triage.features.embedder import BgeSmallOnnxEmbedder


@dataclass(frozen=True)
class RemovedDuplicateProvenance:
    """Full auditable provenance for a single record removed by pre-split deduplication."""

    cluster_id: str
    cluster_size: int
    match_type: str
    cosine_to_trigger: float
    cosine_to_canonical: float
    canonical_record_uid: str
    canonical_repo: str
    canonical_created_at_utc: str
    canonical_label: str
    canonical_partition: str
    removed_record_uid: str
    removed_repo: str
    removed_created_at_utc: str
    removed_label: str
    removed_partition: str
    is_cross_repo: bool
    label_matches_canonical: bool
    prevented_temporal_boundary_leak: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "cluster_size": self.cluster_size,
            "match_type": self.match_type,
            "cosine_to_trigger": round(float(self.cosine_to_trigger), 6),
            "cosine_to_canonical": round(float(self.cosine_to_canonical), 6),
            "canonical_record_uid": self.canonical_record_uid,
            "canonical_repo": self.canonical_repo,
            "canonical_created_at_utc": self.canonical_created_at_utc,
            "canonical_label": self.canonical_label,
            "canonical_partition": self.canonical_partition,
            "removed_record_uid": self.removed_record_uid,
            "removed_repo": self.removed_repo,
            "removed_created_at_utc": self.removed_created_at_utc,
            "removed_label": self.removed_label,
            "removed_partition": self.removed_partition,
            "is_cross_repo": self.is_cross_repo,
            "label_matches_canonical": self.label_matches_canonical,
            "prevented_temporal_boundary_leak": self.prevented_temporal_boundary_leak,
        }


class _EarliestUnionFind:
    """Disjoint-set union where indices are ordered earliest-first; root is always min index."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> int:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        if ra < rb:
            self.parent[rb] = ra
            return ra
        self.parent[ra] = rb
        return rb


def _ensure_l2_normalized(embeddings: np.ndarray) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"embeddings must be 2D (N, D), got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        raise ValueError("embeddings contain NaN or Inf values.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.ascontiguousarray(arr / np.maximum(norms, 1e-12), dtype=np.float32)


def find_near_duplicate_clusters(
    *,
    record_uids: Sequence[str],
    repos: Sequence[str],
    created_at_utcs: Sequence[str],
    canonical_labels: Sequence[str],
    partitions: Sequence[str],
    content_sha256s: Sequence[str],
    texts_stripped: Sequence[str],
    embeddings: np.ndarray,
    cosine_threshold: float = 0.95,
    block_size: int = 512,
) -> tuple[list[int], list[RemovedDuplicateProvenance], dict[str, Any]]:
    """Deterministic pre-split exact + `cosine > cosine_threshold` Union-Find deduplication.

    Returns `(kept_original_indices, removed_provenance_records, summary_stats)`.
    """
    n = len(record_uids)
    if n == 0:
        return [], [], {"input_count": 0, "kept_count": 0, "removed_count": 0}
    if embeddings.shape[0] != n:
        raise ValueError(
            f"Length mismatch: {n} metadata records vs {embeddings.shape[0]} embeddings."
        )
    if not (0.0 < cosine_threshold < 1.0):
        raise ValueError(f"cosine_threshold must be in (0, 1), got {cosine_threshold}")

    emb_norm = _ensure_l2_normalized(embeddings)

    # Sort canonically by earliest creation timestamp, then record_uid
    order = sorted(range(n), key=lambda idx: (created_at_utcs[idx], record_uids[idx]))
    uf = _EarliestUnionFind(n)

    # Track best trigger match `(match_type, trigger_sorted_idx, cosine_sim)` for non-root items
    trigger_info: dict[int, tuple[str, int, float]] = {}

    # Pass 1: Exact `content_sha256` & exact normalized `text_stripped` SHA-256 deduplication
    seen_content_sha: dict[str, int] = {}
    seen_stripped_sha: dict[str, int] = {}
    exact_unique_sorted_indices: list[int] = []

    for s_idx, orig_idx in enumerate(order):
        c_sha = content_sha256s[orig_idx]
        if c_sha in seen_content_sha:
            prev_s = seen_content_sha[c_sha]
            uf.union(prev_s, s_idx)
            trigger_info[s_idx] = ("exact_content_sha256", prev_s, 1.0)
            continue
        seen_content_sha[c_sha] = s_idx

        s_sha = hashlib.sha256(texts_stripped[orig_idx].encode("utf-8")).hexdigest()
        if s_sha in seen_stripped_sha:
            prev_s = seen_stripped_sha[s_sha]
            uf.union(prev_s, s_idx)
            trigger_info[s_idx] = ("exact_text_stripped_sha256", prev_s, 1.0)
            continue
        seen_stripped_sha[s_sha] = s_idx
        exact_unique_sorted_indices.append(s_idx)

    # Pass 2: Exact blocked matrix multiplication on exact-unique representatives
    m = len(exact_unique_sorted_indices)
    unique_orig_idx = np.asarray([order[s] for s in exact_unique_sorted_indices], dtype=np.int64)
    emb_unique = np.ascontiguousarray(emb_norm[unique_orig_idx], dtype=np.float32)

    semantic_pairs_found = 0
    for i_start in range(0, m, block_size):
        i_end = min(i_start + block_size, m)
        block = emb_unique[i_start:i_end]
        # Compare block against all candidates j >= i_start (upper triangle only)
        right = emb_unique[i_start:]
        sims = block @ right.T  # shape (i_end - i_start, m - i_start)

        # Mask lower triangle + diagonal within the square sub-block [0:rows, 0:rows]
        rows = i_end - i_start
        tril_r, tril_c = np.tril_indices(rows)
        sims[tril_r, tril_c] = -1.0

        hit_r, hit_c = np.where(sims > cosine_threshold)
        if hit_r.size == 0:
            continue

        for r_loc, c_loc in zip(hit_r.tolist(), hit_c.tolist(), strict=True):
            u_i = i_start + r_loc
            u_j = i_start + c_loc
            sim_val = float(sims[r_loc, c_loc])
            s_i = exact_unique_sorted_indices[u_i]
            s_j = exact_unique_sorted_indices[u_j]
            semantic_pairs_found += 1
            uf.union(s_i, s_j)
            prev_trig_j = trigger_info.get(s_j)
            if prev_trig_j is None or sim_val > prev_trig_j[2]:
                trigger_info[s_j] = ("semantic_cosine", s_i, sim_val)
            prev_trig_i = trigger_info.get(s_i)
            if prev_trig_i is None or sim_val > prev_trig_i[2]:
                trigger_info[s_i] = ("semantic_cosine", s_j, sim_val)

    # Group clusters by canonical root (earliest sorted index in cluster)
    clusters: dict[int, list[int]] = defaultdict(list)
    for s_idx in range(n):
        clusters[uf.find(s_idx)].append(s_idx)

    kept_orig_indices: list[int] = []
    removed_records: list[RemovedDuplicateProvenance] = []

    removed_by_match_type: Counter[str] = Counter()
    cross_repo_removed = 0
    within_repo_removed = 0
    label_conflict_removed = 0
    temporal_boundary_prevented = 0
    non_singleton_clusters = 0
    max_cluster_size = 1

    for root_s in sorted(clusters.keys()):
        members = clusters[root_s]
        c_size = len(members)
        if c_size > 1:
            non_singleton_clusters += 1
            if c_size > max_cluster_size:
                max_cluster_size = c_size

        root_orig = order[root_s]
        kept_orig_indices.append(root_orig)
        root_vec = emb_norm[root_orig]

        for mem_s in members:
            if mem_s == root_s:
                continue
            mem_orig = order[mem_s]
            m_type, _trig_s, trig_sim = trigger_info.get(
                mem_s,
                (
                    "semantic_cosine_transitive",
                    root_s,
                    float(np.dot(root_vec, emb_norm[mem_orig])),
                ),
            )
            cos_to_canon = float(np.dot(root_vec, emb_norm[mem_orig]))
            is_cross = repos[mem_orig] != repos[root_orig]
            lbl_match = canonical_labels[mem_orig] == canonical_labels[root_orig]
            prevented_t_leak = (
                partitions[root_orig] == "primary_historical"
                and partitions[mem_orig] == "primary_temporal_window"
            )

            removed_by_match_type[m_type] += 1
            if is_cross:
                cross_repo_removed += 1
            else:
                within_repo_removed += 1
            if not lbl_match:
                label_conflict_removed += 1
            if prevented_t_leak:
                temporal_boundary_prevented += 1

            removed_records.append(
                RemovedDuplicateProvenance(
                    cluster_id=record_uids[root_orig],
                    cluster_size=c_size,
                    match_type=m_type,
                    cosine_to_trigger=trig_sim,
                    cosine_to_canonical=cos_to_canon,
                    canonical_record_uid=record_uids[root_orig],
                    canonical_repo=repos[root_orig],
                    canonical_created_at_utc=created_at_utcs[root_orig],
                    canonical_label=canonical_labels[root_orig],
                    canonical_partition=partitions[root_orig],
                    removed_record_uid=record_uids[mem_orig],
                    removed_repo=repos[mem_orig],
                    removed_created_at_utc=created_at_utcs[mem_orig],
                    removed_label=canonical_labels[mem_orig],
                    removed_partition=partitions[mem_orig],
                    is_cross_repo=is_cross,
                    label_matches_canonical=lbl_match,
                    prevented_temporal_boundary_leak=prevented_t_leak,
                )
            )

    summary = {
        "input_count": n,
        "kept_count": len(kept_orig_indices),
        "removed_count": len(removed_records),
        "removal_rate_pct": round(100.0 * len(removed_records) / n, 4),
        "cosine_threshold": cosine_threshold,
        "non_singleton_clusters": non_singleton_clusters,
        "max_cluster_size": max_cluster_size,
        "semantic_pairs_above_threshold": semantic_pairs_found,
        "removed_by_match_type": dict(removed_by_match_type),
        "removed_within_repo": within_repo_removed,
        "removed_cross_repo": cross_repo_removed,
        "removed_with_label_conflict": label_conflict_removed,
        "prevented_temporal_boundary_leaks": temporal_boundary_prevented,
    }
    return kept_orig_indices, removed_records, summary


def compute_embeddings_resumable(
    embedder: BgeSmallOnnxEmbedder,
    texts: Sequence[str],
    *,
    output_npy_path: Path,
    checkpoint_json_path: Path,
    batch_size: int = 32,
    chunk_size: int = 2048,
    progress_every_chunks: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute `(N, 384)` float32 embeddings with crash-safe resumable `.npy` checkpoints on D:.

    Uses `numpy.lib.format.open_memmap` so interrupted long CPU runs resume cleanly
    from the last completed chunk without recomputing earlier rows.
    """
    n = len(texts)
    dim = embedder.embedding_dim
    output_npy_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_json_path.parent.mkdir(parents=True, exist_ok=True)

    start_idx = 0
    if output_npy_path.is_file() and checkpoint_json_path.is_file():
        ckpt = json.loads(checkpoint_json_path.read_text(encoding="utf-8"))
        if (
            ckpt.get("total_rows") == n
            and ckpt.get("embedding_dim") == dim
            and ckpt.get("onnx_path") == str(embedder.onnx_path)
            and isinstance(ckpt.get("completed_rows"), int)
            and 0 <= ckpt["completed_rows"] <= n
        ):
            start_idx = ckpt["completed_rows"]

    if start_idx == 0:
        mmap = np.lib.format.open_memmap(
            output_npy_path,
            mode="w+",
            dtype=np.float32,
            shape=(n, dim),
        )
    else:
        mmap = np.lib.format.open_memmap(
            output_npy_path,
            mode="r+",
            dtype=np.float32,
            shape=(n, dim),
        )

    t0 = time.perf_counter()
    newly_encoded = 0

    for chunk_counter, chunk_start in enumerate(range(start_idx, n, chunk_size), start=1):
        chunk_end = min(chunk_start + chunk_size, n)
        chunk_vecs = embedder.encode(
            texts[chunk_start:chunk_end],
            batch_size=batch_size,
            sort_by_length=True,
        )
        mmap[chunk_start:chunk_end] = chunk_vecs
        mmap.flush()
        newly_encoded += chunk_end - chunk_start

        ckpt_payload = {
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "total_rows": n,
            "completed_rows": chunk_end,
            "embedding_dim": dim,
            "onnx_path": str(embedder.onnx_path),
            "completed": chunk_end == n,
        }
        tmp = checkpoint_json_path.with_suffix(".json.part")
        tmp.write_text(json.dumps(ckpt_payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(checkpoint_json_path)

        if progress_every_chunks > 0 and chunk_counter % progress_every_chunks == 0:
            elapsed = time.perf_counter() - t0
            rate = newly_encoded / max(elapsed, 1e-6)
            eta_s = (n - chunk_end) / max(rate, 1e-6)
            print(
                f"[embed] {chunk_end:,}/{n:,} ({100.0 * chunk_end / max(n, 1):.1f}%) "
                f"| {rate:.1f} issues/s | ETA {eta_s / 60.0:.1f} min",
                flush=True,
            )

    elapsed_total = time.perf_counter() - t0
    del mmap
    arr = np.load(output_npy_path, mmap_mode="r")
    stats = {
        "total_rows": n,
        "resumed_from_row": start_idx,
        "newly_encoded_rows": newly_encoded,
        "encoding_elapsed_seconds": round(elapsed_total, 2),
        "effective_issues_per_second": round(newly_encoded / max(elapsed_total, 1e-6), 2),
        "embeddings_npy_path": str(output_npy_path),
    }
    return arr, stats


def run_presplit_semantic_deduplication(
    *,
    input_parquet: Path,
    output_parquet: Path,
    clusters_jsonl_path: Path,
    report_json_path: Path,
    embeddings_npy_path: Path,
    embeddings_checkpoint_path: Path,
    embedder: BgeSmallOnnxEmbedder,
    text_column: str = "text_stripped",
    cosine_threshold: float = 0.95,
    batch_size: int = 32,
    encode_chunk_size: int = 2048,
    search_block_size: int = 512,
) -> dict[str, Any]:
    """Run complete BP-11 pre-split semantic near-deduplication on cleaned Scenario T2 Parquet."""
    t_total = time.perf_counter()
    table = pq.read_table(input_parquet)
    n = table.num_rows

    record_uids = table.column("record_uid").to_pylist()
    repos = table.column("repo_full_name").to_pylist()
    created_at_utcs = table.column("created_at_utc").to_pylist()
    canonical_labels = table.column("canonical_label").to_pylist()
    partitions = table.column("protocol_t1_partition").to_pylist()
    content_sha256s = table.column("content_sha256").to_pylist()
    texts = table.column(text_column).to_pylist()

    before_classes: Counter[str] = Counter(canonical_labels)
    before_60d_classes: Counter[str] = Counter(
        lbl
        for lbl, part in zip(canonical_labels, partitions, strict=True)
        if part == "primary_temporal_window"
    )
    before_per_repo: Counter[str] = Counter(repos)

    embeddings, embed_stats = compute_embeddings_resumable(
        embedder,
        texts,
        output_npy_path=embeddings_npy_path,
        checkpoint_json_path=embeddings_checkpoint_path,
        batch_size=batch_size,
        chunk_size=encode_chunk_size,
    )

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

    # Write deduplicated Parquet preserving original schema and canonical earliest ordering
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    clusters_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.parent.mkdir(parents=True, exist_ok=True)

    kept_table = table.take(pa.array(kept_orig_indices, type=pa.int64()))
    pq.write_table(kept_table, output_parquet, compression="zstd")

    with clusters_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in removed_records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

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

    per_repo_delta = {
        repo: {
            "before": before_per_repo[repo],
            "after": after_per_repo[repo],
            "removed": before_per_repo[repo] - after_per_repo[repo],
        }
        for repo in sorted(before_per_repo.keys())
    }

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "stage": "BP-11_pre_split_semantic_deduplication",
        "splits_frozen": False,
        "input_parquet": str(input_parquet),
        "output_parquet": str(output_parquet),
        "clusters_jsonl_path": str(clusters_jsonl_path),
        "text_column": text_column,
        "embedding_model_onnx": str(embedder.onnx_path),
        "embedding_stats": embed_stats,
        "search_elapsed_seconds": round(search_elapsed, 2),
        "total_elapsed_seconds": round(time.perf_counter() - t_total, 2),
        "dedup_summary": dedup_summary,
        "before_total": n,
        "after_total": kept_table.num_rows,
        "before_classes": {c: before_classes[c] for c in CANONICAL_CLASSES},
        "after_classes": {c: after_classes[c] for c in CANONICAL_CLASSES},
        "before_60d_total": sum(before_60d_classes.values()),
        "before_60d_classes": {c: before_60d_classes[c] for c in CANONICAL_CLASSES},
        "after_60d_total": sum(after_60d_classes.values()),
        "after_60d_classes": {c: after_60d_classes[c] for c in CANONICAL_CLASSES},
        "per_repo_delta": per_repo_delta,
    }
    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
