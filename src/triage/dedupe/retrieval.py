"""Semantic Duplicate Search (`cosine > 0.82`, Top-3) & Causal Slice Evaluator (Blueprint §3 A5).

Uses unit-norm 384-D `BAAI/bge-small-en-v1.5` embeddings strictly within the same repository
and enforcing causality (`candidate.created_at < query.created_at`) during offline evaluation
on `eval_slices_v2_1/linked_duplicate_eval_slice_v2_1.jsonl`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from triage.models.dataset import DEFAULT_CLEANED_PARQUET, DEFAULT_DEDUPED_PARQUET


@dataclass(frozen=True)
class DuplicateCandidate:
    """Single duplicate issue candidate surfaced above `cosine_threshold`."""

    record_uid: str
    issue_number: int
    title: str
    similarity: float


def search_top_k_duplicates(
    query_embedding: np.ndarray,
    candidate_embeddings: np.ndarray,
    candidate_metadata: Sequence[dict[str, Any]],
    *,
    cosine_threshold: float = 0.82,
    top_k: int = 3,
    exclude_uid: str | None = None,
) -> list[DuplicateCandidate]:
    """Return top-k candidates with cosine similarity > `cosine_threshold`."""
    if len(candidate_metadata) == 0 or candidate_embeddings.shape[0] == 0:
        return []
    q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q = q / q_norm
    sims = np.asarray(candidate_embeddings, dtype=np.float32) @ q

    # Sort descending by similarity
    order = np.argsort(-sims)
    results: list[DuplicateCandidate] = []
    for idx in order:
        sim = float(sims[idx])
        if sim <= cosine_threshold:
            break
        meta = candidate_metadata[int(idx)]
        uid = str(meta["record_uid"])
        if exclude_uid is not None and uid == exclude_uid:
            continue
        results.append(
            DuplicateCandidate(
                record_uid=uid,
                issue_number=int(meta.get("issue_number", 0)),
                title=str(meta.get("title", "")),
                similarity=round(sim, 6),
            )
        )
        if len(results) >= top_k:
            break
    return results


def evaluate_linked_duplicate_slice(
    linked_pairs: Sequence[dict[str, Any]],
    *,
    embeddings_path: Path,
    deduped_parquet: Path = DEFAULT_DEDUPED_PARQUET,
    cleaned_parquet: Path = DEFAULT_CLEANED_PARQUET,
    cosine_threshold: float = 0.82,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate causal same-repo duplicate retrieval on held-out linked-duplicate pairs.

    For each `(source_record_uid -> target_record_uid)` pair, the candidate pool consists
    of all same-repository deduped issues strictly earlier than `source_created_at_utc`.
    Computes HitRate@1, HitRate@3 (Recall@3 for single-target links), Precision@3 at
    threshold `> 0.82`, MRR, and similarity distribution of true linked pairs.
    """
    if not linked_pairs:
        return {"pair_count": 0, "error": "Empty linked-duplicate slice."}

    repos_needed = {str(p["repo_full_name"]) for p in linked_pairs}

    cleaned_uids = pq.read_table(cleaned_parquet, columns=["record_uid"])["record_uid"].to_pylist()
    uid_to_emb = {u: i for i, u in enumerate(cleaned_uids)}
    emb_mmap = np.load(embeddings_path, mmap_mode="r")

    tbl = pq.read_table(
        deduped_parquet,
        columns=[
            "record_uid",
            "repo_full_name",
            "issue_number",
            "created_at_utc",
            "title_sanitized",
        ],
    )
    uids = tbl["record_uid"].to_pylist()
    repos = tbl["repo_full_name"].to_pylist()
    nums = tbl["issue_number"].to_pylist()
    dates = tbl["created_at_utc"].to_pylist()
    titles = tbl["title_sanitized"].to_pylist()

    repo_pools: dict[str, list[dict[str, Any]]] = {r: [] for r in repos_needed}
    uid_lookup: dict[str, dict[str, Any]] = {}
    for u, r, n, d, t in zip(uids, repos, nums, dates, titles, strict=True):
        if r in repo_pools:
            entry = {
                "record_uid": u,
                "repo_full_name": r,
                "issue_number": int(n),
                "created_at_utc": str(d),
                "title": str(t or ""),
                "emb_idx": uid_to_emb[u],
            }
            repo_pools[r].append(entry)
            uid_lookup[u] = entry

    # Pre-load embeddings per repo for fast matrix dot product
    repo_matrices: dict[str, tuple[list[dict[str, Any]], np.ndarray]] = {}
    for r, entries in repo_pools.items():
        idxs = [e["emb_idx"] for e in entries]
        mat = (
            np.ascontiguousarray(emb_mmap[idxs], dtype=np.float32)
            if idxs
            else np.empty((0, 384), dtype=np.float32)
        )
        repo_matrices[r] = (entries, mat)

    hits_at_1_unconstrained = 0
    hits_at_3_unconstrained = 0
    hits_at_1_thresh = 0
    hits_at_3_thresh = 0
    returned_total_thresh = 0
    reciprocal_ranks: list[float] = []
    true_pair_sims: list[float] = []
    pair_details: list[dict[str, Any]] = []
    evaluated = 0

    for pair in linked_pairs:
        src_uid = str(pair.get("query_record_uid") or pair["source_record_uid"])
        tgt_uid = str(pair["target_record_uid"])
        repo = str(pair["repo_full_name"])
        if src_uid not in uid_lookup or tgt_uid not in uid_lookup:
            continue
        src = uid_lookup[src_uid]
        tgt = uid_lookup[tgt_uid]
        entries, mat = repo_matrices[repo]

        q_vec = np.asarray(emb_mmap[src["emb_idx"]], dtype=np.float32)
        tgt_vec = np.asarray(emb_mmap[tgt["emb_idx"]], dtype=np.float32)
        true_sim = float(np.dot(q_vec, tgt_vec))
        true_pair_sims.append(true_sim)

        # Strictly causal pool: created strictly before source issue
        causal_idxs = [
            i
            for i, e in enumerate(entries)
            if e["record_uid"] != src_uid and e["created_at_utc"] < src["created_at_utc"]
        ]
        if not causal_idxs:
            continue
        evaluated += 1
        c_mat = mat[causal_idxs]
        sims = c_mat @ q_vec
        order = np.argsort(-sims)
        ordered_uids = [entries[causal_idxs[int(k)]]["record_uid"] for k in order]
        ordered_sims = [float(sims[int(k)]) for k in order]

        rank = ordered_uids.index(tgt_uid) + 1 if tgt_uid in ordered_uids else None
        rr = (1.0 / rank) if rank is not None else 0.0
        reciprocal_ranks.append(rr)

        if rank == 1:
            hits_at_1_unconstrained += 1
        if rank is not None and rank <= top_k:
            hits_at_3_unconstrained += 1

        above_thresh = [
            (u, s)
            for u, s in zip(ordered_uids[:top_k], ordered_sims[:top_k], strict=True)
            if s > cosine_threshold
        ]
        returned_total_thresh += len(above_thresh)
        thresh_uids = [u for u, _ in above_thresh]
        if thresh_uids and thresh_uids[0] == tgt_uid:
            hits_at_1_thresh += 1
        if tgt_uid in thresh_uids:
            hits_at_3_thresh += 1

        pair_details.append(
            {
                "repo_full_name": repo,
                "source_record_uid": src_uid,
                "target_record_uid": tgt_uid,
                "causal_pool_size": len(causal_idxs),
                "true_pair_cosine": round(true_sim, 6),
                "rank": rank,
                "returned_above_threshold": len(above_thresh),
                "hit_at_3_threshold": tgt_uid in thresh_uids,
            }
        )

    denom = max(evaluated, 1)
    # Standard Precision@3 over queries returning >=1 candidate at >0.82 AND over fixed 3*N slots
    precision_at_returned = (
        hits_at_3_thresh / float(returned_total_thresh) if returned_total_thresh > 0 else 0.0
    )
    return {
        "pair_count_total": len(linked_pairs),
        "pair_count_evaluated": evaluated,
        "cosine_threshold": cosine_threshold,
        "top_k": top_k,
        "hit_rate_at_1_unconstrained": round(hits_at_1_unconstrained / denom, 6),
        "hit_rate_at_3_unconstrained": round(hits_at_3_unconstrained / denom, 6),
        "hit_rate_at_1_threshold": round(hits_at_1_thresh / denom, 6),
        "hit_rate_at_3_threshold": round(hits_at_3_thresh / denom, 6),
        "precision_at_returned_threshold": round(precision_at_returned, 6),
        "mean_reciprocal_rank": round(
            float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0, 6
        ),
        "returned_candidates_total_above_threshold": returned_total_thresh,
        "true_pair_cosine_mean": round(float(np.mean(true_pair_sims)), 6)
        if true_pair_sims
        else None,
        "true_pair_cosine_median": round(float(np.median(true_pair_sims)), 6)
        if true_pair_sims
        else None,
        "true_pair_cosine_min": round(float(np.min(true_pair_sims)), 6) if true_pair_sims else None,
        "true_pair_cosine_max": round(float(np.max(true_pair_sims)), 6) if true_pair_sims else None,
        "pairs_above_082_count": sum(1 for s in true_pair_sims if s > cosine_threshold),
        "note": (
            f"Small held-out sample (n={evaluated} causal linked pairs); interpret with wide "
            "binomial confidence intervals per DATASHEET.md."
        ),
        "pair_details": pair_details,
    }
