"""Stage D (BP-11) Pre-Split Deterministic Star-Bounded Semantic Deduplication (`cosine > 0.95`).

Replaces the defective single-linkage Union-Find implementation (which suffered catastrophic
transitive chaining across CPython BPO and telemetry templates) with deterministic
earliest-first canonical/star-bounded clustering strictly BEFORE dataset splitting:

1. Sorts all records canonically by `(created_at_utc ASC, record_uid ASC)` so results are
   100% invariant to input ordering and the earliest issue is always the canonical root.
2. Enforces the hard canonical similarity invariant: EVERY merged member MUST independently
   satisfy `cosine(member, canonical_root) > cosine_threshold` (`0.95`) directly against its
   cluster's canonical representative — ZERO transitive chaining is structurally possible.
3. Enforces Workstream 2B false-positive safeguards:
   - Conflicting canonical class labels are flagged for review and NEVER silently merged.
   - Repetitive telemetry / crash / migration boilerplate clusters are guarded against
     merging distinct signatures.
   - Borderline matches (`0.95 < cosine < 0.985`) with distinct technical identifiers or
     materially different body descriptions are flagged rather than merged.
   - Large clusters (`>= suspicious_cluster_size`) are explicitly flagged and capped against
     borderline absorption.
4. Logs complete removed-cluster provenance and flagged-candidate audit records.
"""

from __future__ import annotations

import hashlib
import json
import re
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

# Known repetitive crash-dump, telemetry, or migration boilerplate phrases that can artificially
# inflate embedding cosine between genuinely distinct issues.
_BOILERPLATE_TELEMETRY_RE = re.compile(
    r"(?:"
    r"this issue comes from crash dumps in telemetry|"
    r"commit tree (?:already contains|does not contain) fiber|"
    r"cannot (?:add|remove) node .* (?:already in|no matching node was found in) the store|"
    r"could not find node with id .* in commit tree|"
    r"friendly neighborhood mergebot|"
    r"these values reflect the state of the issue at the time it was migrated|"
    r"additional detail from jira"
    r")",
    re.IGNORECASE,
)

# Distinctive technical identifiers in issue titles (snake_case, camelCase, dotted/path names,
# backticked symbols, or uppercase error/rule codes like UP036 / SR-1234).
_TECH_IDENTIFIER_RE = re.compile(
    r"(?:"
    r"`[^`\n]{2,80}`|"
    r"\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b|"
    r"\b[a-z]+[A-Z][A-Za-z0-9]*\b|"
    r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b|"
    r"\b[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)+\b|"
    r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*\b|"
    r"\b[A-Z]{2,6}[-_]?\d{2,6}\b"
    r")"
)

_CONTENT_WORD_RE = re.compile(r"[a-z][a-z0-9_]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "not",
        "but",
        "have",
        "has",
        "had",
        "was",
        "were",
        "when",
        "what",
        "how",
        "can",
        "could",
        "should",
        "would",
        "will",
        "into",
        "about",
        "there",
        "their",
        "they",
        "them",
        "then",
        "than",
        "also",
        "just",
        "only",
        "some",
        "more",
        "does",
        "did",
        "been",
        "being",
        "using",
        "used",
        "use",
        "code",
        "url",
        "user",
        "hash",
        "error",
        "bug",
        "issue",
        "expected",
        "actual",
        "steps",
        "reproduce",
        "version",
        "please",
        "thanks",
        "hello",
    }
)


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


@dataclass(frozen=True)
class FlaggedDuplicateCandidate:
    """Audit record for a high-similarity candidate kept (NOT merged) due to a safety guard."""

    flag_reason: str
    cosine_to_canonical: float
    lexical_overlap_score: float
    cluster_size_at_flag: int
    canonical_record_uid: str
    canonical_repo: str
    canonical_label: str
    candidate_record_uid: str
    candidate_repo: str
    candidate_label: str
    is_cross_repo: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "flag_reason": self.flag_reason,
            "cosine_to_canonical": round(float(self.cosine_to_canonical), 6),
            "lexical_overlap_score": round(float(self.lexical_overlap_score), 4),
            "cluster_size_at_flag": self.cluster_size_at_flag,
            "canonical_record_uid": self.canonical_record_uid,
            "canonical_repo": self.canonical_repo,
            "canonical_label": self.canonical_label,
            "candidate_record_uid": self.candidate_record_uid,
            "candidate_repo": self.candidate_repo,
            "candidate_label": self.candidate_label,
            "is_cross_repo": self.is_cross_repo,
        }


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


def _split_title_and_body(text: str) -> tuple[str, str]:
    parts = text.split("\n\n", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    lines = text.split("\n", 1)
    if len(lines) == 2:
        return lines[0].strip(), lines[1].strip()
    return text.strip(), ""


def _extract_distinctive_identifiers(title: str) -> set[str]:
    found = set()
    for m in _TECH_IDENTIFIER_RE.finditer(title):
        tok = m.group(0).strip("`").lower()
        if len(tok) >= 3 and tok not in _STOPWORDS:
            found.add(tok)
    return found


def _extract_content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _CONTENT_WORD_RE.findall(text.lower()[:4000])
        if tok not in _STOPWORDS and not tok.isdigit()
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _evaluate_merge_safeguards(
    *,
    canonical_text: str,
    candidate_text: str,
    canonical_label: str,
    candidate_label: str,
    cosine_to_canonical: float,
    current_cluster_size: int,
    flag_conflicting_labels: bool,
    protect_boilerplate_and_telemetry: bool,
    borderline_cosine_ceiling: float,
    min_body_token_jaccard: float,
    min_title_identifier_jaccard: float,
    min_boilerplate_token_jaccard: float,
    suspicious_cluster_size: int,
    cap_borderline_large_clusters: bool,
) -> tuple[str | None, float]:
    """Return `(flag_reason, lexical_overlap)` if candidate must not merge, else `(None, 1.0)`."""
    # 1. Conflicting canonical classes MUST be flagged for review rather than silently merged
    if flag_conflicting_labels and candidate_label != canonical_label:
        return "conflicting_canonical_label", -1.0

    # 2. Repetitive telemetry / crash / migration boilerplate divergence safeguard
    if (
        protect_boilerplate_and_telemetry
        and cosine_to_canonical < 0.995
        and (
            _BOILERPLATE_TELEMETRY_RE.search(canonical_text)
            or _BOILERPLATE_TELEMETRY_RE.search(candidate_text)
        )
    ):
        tok_a = _extract_content_tokens(canonical_text)
        tok_b = _extract_content_tokens(candidate_text)
        jacc = _jaccard(tok_a, tok_b)
        if jacc < min_boilerplate_token_jaccard:
            return "repetitive_telemetry_or_boilerplate_divergence", jacc

    # 3. Borderline similarity safeguards (`threshold < cosine < borderline_cosine_ceiling`)
    if cosine_to_canonical < borderline_cosine_ceiling:
        title_a, body_a = _split_title_and_body(canonical_text)
        title_b, body_b = _split_title_and_body(candidate_text)

        # 3a. Distinct technical identifiers in titles (e.g. different function/file/rule names)
        ids_a = _extract_distinctive_identifiers(title_a)
        ids_b = _extract_distinctive_identifiers(title_b)
        if ids_a and ids_b and ids_a != ids_b:
            id_jacc = _jaccard(ids_a, ids_b)
            if id_jacc < min_title_identifier_jaccard:
                return "distinct_technical_identifiers", id_jacc

        # 3b. Similar title / shared terminology with materially different issue descriptions
        body_toks_a = _extract_content_tokens(body_a)
        body_toks_b = _extract_content_tokens(body_b)
        if len(body_toks_a) >= 15 and len(body_toks_b) >= 15:
            body_jacc = _jaccard(body_toks_a, body_toks_b)
            if body_jacc < min_body_token_jaccard:
                return "materially_different_body_description", body_jacc

    # 4. Suspicious large-cluster guardrail against borderline absorption
    if (
        cap_borderline_large_clusters
        and current_cluster_size >= suspicious_cluster_size
        and cosine_to_canonical < 0.995
    ):
        return "suspicious_large_cluster_cap", 1.0

    return None, 1.0


def find_near_duplicate_clusters_detailed(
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
    flag_conflicting_labels: bool = True,
    protect_boilerplate_and_telemetry: bool = True,
    borderline_cosine_ceiling: float = 0.985,
    min_body_token_jaccard: float = 0.25,
    min_title_identifier_jaccard: float = 0.50,
    min_boilerplate_token_jaccard: float = 0.80,
    suspicious_cluster_size: int = 25,
    cap_borderline_large_clusters: bool = True,
) -> tuple[
    list[int],
    list[RemovedDuplicateProvenance],
    list[FlaggedDuplicateCandidate],
    dict[str, Any],
]:
    """Deterministic earliest-first star-bounded deduplication with false-positive safeguards.

    Guarantees:
    - Permutation invariance via canonical `(created_at_utc ASC, record_uid ASC)` ordering.
    - Hard canonical similarity invariant: EVERY merged member independently satisfies
      `cosine_to_canonical > cosine_threshold` directly against its canonical representative.
    - Zero transitive chaining (non-canonical members are never indexed as cluster anchors).
    - Conflicting-label and false-positive candidates are flagged rather than silently merged.
    """
    n = len(record_uids)
    if n == 0:
        return [], [], [], {"input_count": 0, "kept_count": 0, "removed_count": 0}
    if embeddings.shape[0] != n:
        raise ValueError(
            f"Length mismatch: {n} metadata records vs {embeddings.shape[0]} embeddings."
        )
    if not (0.0 < cosine_threshold < 1.0):
        raise ValueError(f"cosine_threshold must be in (0, 1), got {cosine_threshold}")

    emb_norm = _ensure_l2_normalized(embeddings)
    dim = int(emb_norm.shape[1])

    # Canonical deterministic ordering guarantees 100% permutation invariance
    order = sorted(range(n), key=lambda idx: (created_at_utcs[idx], record_uids[idx]))

    # Track cluster assignments: `member_s -> (canonical_s, match_type, cosine_to_canonical)`
    merged_to: dict[int, tuple[int, str, float]] = {}
    cluster_sizes: Counter[int] = Counter()
    flagged_candidates: list[FlaggedDuplicateCandidate] = []
    flagged_by_reason: Counter[str] = Counter()

    # Pass 1: Exact `content_sha256` & exact normalized `text_stripped` SHA-256 deduplication
    # Keyed by `(hash, label)` when `flag_conflicting_labels=True`, while also tracking first-seen
    # hash across all labels so conflicting-label exact matches are explicitly flagged!
    seen_content_by_key: dict[tuple[str, str], int] = {}
    seen_content_any: dict[str, int] = {}
    seen_stripped_by_key: dict[tuple[str, str], int] = {}
    seen_stripped_any: dict[str, int] = {}
    exact_unique_sorted_indices: list[int] = []

    for s_idx, orig_idx in enumerate(order):
        c_sha = content_sha256s[orig_idx]
        lbl = canonical_labels[orig_idx]
        c_key = (c_sha, lbl if flag_conflicting_labels else "*")

        if c_key in seen_content_by_key:
            root_s = seen_content_by_key[c_key]
            merged_to[s_idx] = (root_s, "exact_content_sha256", 1.0)
            cluster_sizes[root_s] += 1
            continue
        if flag_conflicting_labels and c_sha in seen_content_any:
            other_s = seen_content_any[c_sha]
            other_orig = order[other_s]
            flagged_by_reason["conflicting_canonical_label"] += 1
            flagged_candidates.append(
                FlaggedDuplicateCandidate(
                    flag_reason="conflicting_canonical_label",
                    cosine_to_canonical=1.0,
                    lexical_overlap_score=1.0,
                    cluster_size_at_flag=cluster_sizes[other_s] or 1,
                    canonical_record_uid=record_uids[other_orig],
                    canonical_repo=repos[other_orig],
                    canonical_label=canonical_labels[other_orig],
                    candidate_record_uid=record_uids[orig_idx],
                    candidate_repo=repos[orig_idx],
                    candidate_label=lbl,
                    is_cross_repo=repos[orig_idx] != repos[other_orig],
                )
            )

        s_sha = hashlib.sha256(texts_stripped[orig_idx].encode("utf-8")).hexdigest()
        s_key = (s_sha, lbl if flag_conflicting_labels else "*")
        if s_key in seen_stripped_by_key:
            root_s = seen_stripped_by_key[s_key]
            merged_to[s_idx] = (root_s, "exact_text_stripped_sha256", 1.0)
            cluster_sizes[root_s] += 1
            continue
        if flag_conflicting_labels and s_sha in seen_stripped_any:
            other_s = seen_stripped_any[s_sha]
            other_orig = order[other_s]
            flagged_by_reason["conflicting_canonical_label"] += 1
            flagged_candidates.append(
                FlaggedDuplicateCandidate(
                    flag_reason="conflicting_canonical_label",
                    cosine_to_canonical=1.0,
                    lexical_overlap_score=1.0,
                    cluster_size_at_flag=cluster_sizes[other_s] or 1,
                    canonical_record_uid=record_uids[other_orig],
                    canonical_repo=repos[other_orig],
                    canonical_label=canonical_labels[other_orig],
                    candidate_record_uid=record_uids[orig_idx],
                    candidate_repo=repos[orig_idx],
                    candidate_label=lbl,
                    is_cross_repo=repos[orig_idx] != repos[other_orig],
                )
            )

        seen_content_by_key[c_key] = s_idx
        seen_content_any.setdefault(c_sha, s_idx)
        seen_stripped_by_key[s_key] = s_idx
        seen_stripped_any.setdefault(s_sha, s_idx)
        cluster_sizes[s_idx] = 1
        exact_unique_sorted_indices.append(s_idx)

    # Pass 2: Exact blocked earliest-first star clustering on exact-unique representatives.
    # ONLY canonical representatives are stored in `canon_vecs`; merged members are NEVER added,
    # making transitive chaining mathematically impossible while matching sequential earliest-first
    # star clustering bit-for-bit regardless of `block_size` or input order.
    m = len(exact_unique_sorted_indices)
    unique_orig_idx = np.asarray([order[s] for s in exact_unique_sorted_indices], dtype=np.int64)
    emb_unique = np.ascontiguousarray(emb_norm[unique_orig_idx], dtype=np.float32)

    canon_vecs = np.empty((m, dim), dtype=np.float32)
    canon_s_idxs: list[int] = []
    n_canons = 0
    semantic_candidate_pairs = 0

    for b_start in range(0, m, block_size):
        b_end = min(b_start + block_size, m)
        block_vecs = emb_unique[b_start:b_end]
        rows = b_end - b_start

        # Exact dot product against all earlier canonical representatives
        sims_prev = block_vecs @ canon_vecs[:n_canons].T if n_canons > 0 else None
        # Exact intra-block dot product for chronological resolution within the current block
        sims_intra = block_vecs @ block_vecs.T

        # Pre-filter rows with any hit against earlier canonicals to avoid Python overhead
        prev_hits_by_row: dict[int, list[tuple[float, int]]] = defaultdict(list)
        if sims_prev is not None:
            hr, hc = np.where(sims_prev > cosine_threshold)
            for r_loc, c_loc in zip(hr.tolist(), hc.tolist(), strict=True):
                prev_hits_by_row[r_loc].append(
                    (float(sims_prev[r_loc, c_loc]), canon_s_idxs[c_loc])
                )

        local_canon_rows: list[int] = []

        for r_loc in range(rows):
            u_idx = b_start + r_loc
            cand_s = exact_unique_sorted_indices[u_idx]
            cand_orig = order[cand_s]

            matches: list[tuple[float, int]] = list(prev_hits_by_row.get(r_loc, ()))
            if local_canon_rows:
                row_intra = sims_intra[r_loc]
                for prev_r in local_canon_rows:
                    sim_val = float(row_intra[prev_r])
                    if sim_val > cosine_threshold:
                        matches.append((sim_val, exact_unique_sorted_indices[b_start + prev_r]))

            if not matches:
                canon_vecs[n_canons] = block_vecs[r_loc]
                canon_s_idxs.append(cand_s)
                n_canons += 1
                local_canon_rows.append(r_loc)
                continue

            semantic_candidate_pairs += len(matches)
            # Deterministic tie-breaking: highest cosine_to_canonical DESC, earliest canon_s ASC
            matches.sort(key=lambda pair: (-pair[0], pair[1]))

            merged = False
            recorded_flag: tuple[str, float, int, float] | None = None
            cand_text = texts_stripped[cand_orig]
            cand_lbl = canonical_labels[cand_orig]

            for sim_val, canon_s in matches:
                canon_orig = order[canon_s]
                flag_reason, lex_score = _evaluate_merge_safeguards(
                    canonical_text=texts_stripped[canon_orig],
                    candidate_text=cand_text,
                    canonical_label=canonical_labels[canon_orig],
                    candidate_label=cand_lbl,
                    cosine_to_canonical=sim_val,
                    current_cluster_size=cluster_sizes[canon_s],
                    flag_conflicting_labels=flag_conflicting_labels,
                    protect_boilerplate_and_telemetry=protect_boilerplate_and_telemetry,
                    borderline_cosine_ceiling=borderline_cosine_ceiling,
                    min_body_token_jaccard=min_body_token_jaccard,
                    min_title_identifier_jaccard=min_title_identifier_jaccard,
                    min_boilerplate_token_jaccard=min_boilerplate_token_jaccard,
                    suspicious_cluster_size=suspicious_cluster_size,
                    cap_borderline_large_clusters=cap_borderline_large_clusters,
                )
                if flag_reason is None:
                    # Re-verify exact dot product directly against canonical vector (fail-closed)
                    exact_cos = float(np.dot(emb_norm[canon_orig], emb_norm[cand_orig]))
                    if exact_cos <= cosine_threshold:
                        continue
                    merged_to[cand_s] = (canon_s, "semantic_cosine", exact_cos)
                    # Carry along all Pass-1 exact duplicates attached to `cand_s`
                    cluster_sizes[canon_s] += cluster_sizes[cand_s]
                    merged = True
                    break
                if recorded_flag is None:
                    recorded_flag = (flag_reason, lex_score, canon_s, sim_val)

            if not merged:
                if recorded_flag is not None:
                    f_reason, f_lex, f_canon_s, f_sim = recorded_flag
                    f_canon_orig = order[f_canon_s]
                    flagged_by_reason[f_reason] += 1
                    flagged_candidates.append(
                        FlaggedDuplicateCandidate(
                            flag_reason=f_reason,
                            cosine_to_canonical=f_sim,
                            lexical_overlap_score=f_lex,
                            cluster_size_at_flag=cluster_sizes[f_canon_s],
                            canonical_record_uid=record_uids[f_canon_orig],
                            canonical_repo=repos[f_canon_orig],
                            canonical_label=canonical_labels[f_canon_orig],
                            candidate_record_uid=record_uids[cand_orig],
                            candidate_repo=repos[cand_orig],
                            candidate_label=cand_lbl,
                            is_cross_repo=repos[cand_orig] != repos[f_canon_orig],
                        )
                    )
                canon_vecs[n_canons] = block_vecs[r_loc]
                canon_s_idxs.append(cand_s)
                n_canons += 1
                local_canon_rows.append(r_loc)

    # Resolve multi-hop Pass-1 (exact) -> Pass-2 (semantic) chains to their terminal canonical
    # root before cluster assembly. Without this collapse, a Pass-1 exact root `mid_s` that
    # later merges semantically into `grand_s` creates a phantom cluster `clusters[mid_s]` and
    # gets emitted into BOTH `kept_orig_indices` and `removed_records`.
    def _resolve_terminal_root(start_s: int) -> int:
        cur = start_s
        visited: set[int] = set()
        while cur in merged_to:
            if cur in visited:
                raise RuntimeError(
                    f"Cycle detected in deduplication merge graph at sorted index {cur}"
                )
            visited.add(cur)
            cur = merged_to[cur][0]
        return cur

    # Assemble canonical clusters and enforce canonical similarity & partition invariants
    clusters: dict[int, list[int]] = defaultdict(list)
    for s_idx in range(n):
        if s_idx in merged_to:
            root_s = _resolve_terminal_root(s_idx)
            clusters[root_s].append(s_idx)
        else:
            clusters[s_idx].append(s_idx)

    kept_orig_indices: list[int] = []
    removed_records: list[RemovedDuplicateProvenance] = []

    removed_by_match_type: Counter[str] = Counter()
    cross_repo_removed = 0
    within_repo_removed = 0
    label_conflict_removed = 0
    temporal_boundary_prevented = 0
    non_singleton_clusters = 0
    max_cluster_size = 1
    cluster_size_hist: Counter[str] = Counter()
    suspicious_large_clusters: list[dict[str, Any]] = []
    cos_to_canon_values: list[float] = []

    for root_s in sorted(clusters.keys()):
        members = sorted(clusters[root_s])
        c_size = len(members)
        root_orig = order[root_s]
        kept_orig_indices.append(root_orig)

        if c_size > 1:
            non_singleton_clusters += 1
            if c_size > max_cluster_size:
                max_cluster_size = c_size
            if c_size == 2:
                cluster_size_hist["2"] += 1
            elif c_size <= 5:
                cluster_size_hist["3-5"] += 1
            elif c_size <= 10:
                cluster_size_hist["6-10"] += 1
            elif c_size <= 25:
                cluster_size_hist["11-25"] += 1
            else:
                cluster_size_hist[">25"] += 1
            if c_size >= suspicious_cluster_size:
                suspicious_large_clusters.append(
                    {
                        "cluster_id": record_uids[root_orig],
                        "repo": repos[root_orig],
                        "label": canonical_labels[root_orig],
                        "cluster_size": c_size,
                        "canonical_text_head": texts_stripped[root_orig][:160],
                    }
                )

        root_vec = emb_norm[root_orig]
        for mem_s in members:
            if mem_s == root_s:
                continue
            mem_orig = order[mem_s]
            direct_parent_s, orig_m_type, rec_cos = merged_to[mem_s]
            was_collapsed_two_hop = direct_parent_s != root_s
            if was_collapsed_two_hop:
                # Exact duplicate of `mid_s` that collapsed into `mid_s`'s semantic canonical.
                # Verify cosine directly against terminal canonical `root_s` (fail-closed).
                m_type = "exact_collapsed_to_semantic_canonical"
                cos_to_canon = float(np.dot(root_vec, emb_norm[mem_orig]))
            else:
                m_type = orig_m_type
                cos_to_canon = (
                    1.0
                    if m_type != "semantic_cosine"
                    else float(np.dot(root_vec, emb_norm[mem_orig]))
                )

            # Fail-closed BP-11 invariant: ZERO members may have cosine_to_canonical <= threshold
            if (
                m_type in ("semantic_cosine", "exact_collapsed_to_semantic_canonical")
                and cos_to_canon <= cosine_threshold
            ):
                raise RuntimeError(
                    f"Canonical similarity invariant violated for {record_uids[mem_orig]} -> "
                    f"{record_uids[root_orig]}: cosine={cos_to_canon:.6f} <= {cosine_threshold}"
                )

            cos_to_canon_values.append(cos_to_canon)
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
                    cosine_to_trigger=rec_cos,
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

    # Fail-closed exact-partition invariants: every input record MUST be accounted for
    # strictly once as either retained (canonical) or removed (duplicate), with zero overlap.
    input_uid_set = set(record_uids)
    if len(input_uid_set) != n:
        raise RuntimeError(
            f"Input contains duplicate record_uids: {n} rows vs {len(input_uid_set)} unique"
        )
    if len(set(kept_orig_indices)) != len(kept_orig_indices):
        raise RuntimeError(
            f"Duplicate kept indices detected: {len(kept_orig_indices)} vs "
            f"{len(set(kept_orig_indices))} unique"
        )
    removed_uid_list = [rec.removed_record_uid for rec in removed_records]
    removed_uid_set = set(removed_uid_list)
    if len(removed_uid_set) != len(removed_uid_list):
        raise RuntimeError(
            f"Duplicate removed_record_uid entries detected: {len(removed_uid_list)} vs "
            f"{len(removed_uid_set)} unique"
        )
    kept_uid_set = {record_uids[i] for i in kept_orig_indices}
    if len(kept_orig_indices) + len(removed_records) != n:
        raise RuntimeError(
            f"Partition cardinality invariant violated: kept({len(kept_orig_indices)}) + "
            f"removed({len(removed_records)}) != input({n})"
        )
    overlap_uids = kept_uid_set & removed_uid_set
    if overlap_uids:
        raise RuntimeError(
            f"Partition disjointness invariant violated: {len(overlap_uids)} UID(s) in both "
            f"kept and removed (first={sorted(overlap_uids)[0]!r})"
        )
    if (kept_uid_set | removed_uid_set) != input_uid_set:
        raise RuntimeError(
            "Partition completeness invariant violated: kept U removed != input record_uids"
        )
    for rec in removed_records:
        if rec.cluster_size < 2:
            raise RuntimeError(
                f"Invalid cluster_size={rec.cluster_size} < 2 for removed {rec.removed_record_uid}"
            )
        if rec.canonical_record_uid in removed_uid_set:
            raise RuntimeError(f"Canonical {rec.canonical_record_uid} is itself listed as removed")
        if rec.canonical_record_uid not in kept_uid_set:
            raise RuntimeError(
                f"Canonical {rec.canonical_record_uid} is missing from kept_orig_indices"
            )

    cos_stats: dict[str, Any]
    if cos_to_canon_values:
        arr_c = np.asarray(cos_to_canon_values, dtype=np.float64)
        cos_stats = {
            "count": int(arr_c.size),
            "min": round(float(np.min(arr_c)), 6),
            "p10": round(float(np.percentile(arr_c, 10)), 6),
            "median": round(float(np.median(arr_c)), 6),
            "max": round(float(np.max(arr_c)), 6),
            "count_le_threshold": int(np.sum(arr_c <= cosine_threshold)),
        }
    else:
        cos_stats = {
            "count": 0,
            "min": None,
            "p10": None,
            "median": None,
            "max": None,
            "count_le_threshold": 0,
        }

    summary = {
        "clustering_algorithm": "earliest_first_star_bounded_canonical",
        "input_count": n,
        "kept_count": len(kept_orig_indices),
        "removed_count": len(removed_records),
        "removal_rate_pct": round(100.0 * len(removed_records) / n, 4),
        "cosine_threshold": cosine_threshold,
        "non_singleton_clusters": non_singleton_clusters,
        "max_cluster_size": max_cluster_size,
        "cluster_size_histogram": dict(cluster_size_hist),
        "semantic_pairs_above_threshold": semantic_candidate_pairs,
        "removed_by_match_type": dict(removed_by_match_type),
        "removed_within_repo": within_repo_removed,
        "removed_cross_repo": cross_repo_removed,
        "removed_with_label_conflict": label_conflict_removed,
        "prevented_temporal_boundary_leaks": temporal_boundary_prevented,
        "canonical_similarity_stats": cos_stats,
        "flagged_candidates_count": len(flagged_candidates),
        "flagged_by_reason": dict(flagged_by_reason),
        "suspicious_large_clusters": suspicious_large_clusters,
        "safeguards_config": {
            "flag_conflicting_labels": flag_conflicting_labels,
            "protect_boilerplate_and_telemetry": protect_boilerplate_and_telemetry,
            "borderline_cosine_ceiling": borderline_cosine_ceiling,
            "min_body_token_jaccard": min_body_token_jaccard,
            "min_title_identifier_jaccard": min_title_identifier_jaccard,
            "min_boilerplate_token_jaccard": min_boilerplate_token_jaccard,
            "suspicious_cluster_size": suspicious_cluster_size,
            "cap_borderline_large_clusters": cap_borderline_large_clusters,
        },
    }
    return kept_orig_indices, removed_records, flagged_candidates, summary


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
    flag_conflicting_labels: bool = True,
    protect_boilerplate_and_telemetry: bool = True,
    borderline_cosine_ceiling: float = 0.985,
    min_body_token_jaccard: float = 0.25,
    min_title_identifier_jaccard: float = 0.50,
    min_boilerplate_token_jaccard: float = 0.80,
    suspicious_cluster_size: int = 25,
    cap_borderline_large_clusters: bool = True,
) -> tuple[list[int], list[RemovedDuplicateProvenance], dict[str, Any]]:
    """Backward-compatible wrapper returning `(kept_orig_indices, removed_records, summary)`."""
    kept, removed, _flagged, summary = find_near_duplicate_clusters_detailed(
        record_uids=record_uids,
        repos=repos,
        created_at_utcs=created_at_utcs,
        canonical_labels=canonical_labels,
        partitions=partitions,
        content_sha256s=content_sha256s,
        texts_stripped=texts_stripped,
        embeddings=embeddings,
        cosine_threshold=cosine_threshold,
        block_size=block_size,
        flag_conflicting_labels=flag_conflicting_labels,
        protect_boilerplate_and_telemetry=protect_boilerplate_and_telemetry,
        borderline_cosine_ceiling=borderline_cosine_ceiling,
        min_body_token_jaccard=min_body_token_jaccard,
        min_title_identifier_jaccard=min_title_identifier_jaccard,
        min_boilerplate_token_jaccard=min_boilerplate_token_jaccard,
        suspicious_cluster_size=suspicious_cluster_size,
        cap_borderline_large_clusters=cap_borderline_large_clusters,
    )
    return kept, removed, summary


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
    flagged_jsonl_path: Path | None = None,
) -> dict[str, Any]:
    """Run complete BP-11 pre-split star-bounded semantic deduplication on cleaned Parquet."""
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

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    clusters_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.parent.mkdir(parents=True, exist_ok=True)

    kept_table = table.take(pa.array(kept_orig_indices, type=pa.int64()))
    pq.write_table(kept_table, output_parquet, compression="zstd")

    with clusters_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in removed_records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    if flagged_jsonl_path is not None:
        flagged_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with flagged_jsonl_path.open("w", encoding="utf-8") as fh:
            for frec in flagged_records:
                fh.write(json.dumps(frec.to_dict(), ensure_ascii=False) + "\n")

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
        "stage": "BP-11_pre_split_semantic_deduplication_star_bounded",
        "splits_frozen": False,
        "input_parquet": str(input_parquet),
        "output_parquet": str(output_parquet),
        "clusters_jsonl_path": str(clusters_jsonl_path),
        "flagged_jsonl_path": str(flagged_jsonl_path) if flagged_jsonl_path else None,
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
