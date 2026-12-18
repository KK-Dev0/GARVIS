"""Frozen Phase 2 dataset loader with fail-closed integrity and split isolation checks.

Loads verified `t2_primary_deduped_v2_1.parquet`, `data/splits/frozen_splits.json`,
and aligned `t2_v2_primary_bge_embeddings.npy` without ever mutating frozen Phase 2 files
or allowing cross-split, removed-UID, or forbidden post-creation (`t > 0`) feature leakage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from triage import CANONICAL_CLASSES
from triage.config import PROJECT_ROOT, load_all_configs
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import compute_file_sha256

EXPECTED_FROZEN_SPLITS_SHA256 = "b8939f93619c79865e3c7f2b2c4afa8d42e3251288f94906633a95b7f41470a5"
EXPECTED_DEDUPED_PARQUET_SHA256 = "1f96f721b58731163c426b78b90d9ffaebbe23d3ea1b111d98bb57c1d443fcb6"
EXPECTED_EMBEDDINGS_SHA256 = "3793481def00896d72116b916782c3359da13e6815a313e49945ca37cca883ad"
EXPECTED_REMOVED_CLUSTERS_SHA256 = (
    "0989a2511820fb499bd882312d666749cbdca4aefbc39b84813e0e1bc46dcb69"
)

PROTOCOL_T1_CUTOFF_UTC = "2026-04-04T20:01:15Z"
PROTOCOL_T1_HORIZON_UTC = "2026-06-03T23:59:59Z"

CLASS_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}
INDEX_TO_CLASS: tuple[str, ...] = CANONICAL_CLASSES

SPLIT_NAMES: tuple[str, ...] = (
    "train_repos",
    "val_cal",
    "val_select",
    "test_repos",
    "test_temporal",
)

DEFAULT_DEDUPED_PARQUET = PROJECT_ROOT / "data/processed/t2_primary_deduped_v2_1.parquet"
DEFAULT_CLEANED_PARQUET = PROJECT_ROOT / "data/processed/t2_primary_cleaned_v2.parquet"
DEFAULT_FROZEN_SPLITS = PROJECT_ROOT / "data/splits/frozen_splits.json"
DEFAULT_REMOVED_CLUSTERS = PROJECT_ROOT / "data/processed/t2_semantic_dedup_clusters_v2_1.jsonl"
DEFAULT_BGE_EMBEDDINGS = (
    PROJECT_ROOT / "data/processed/gpu_handoff_v2/t2_v2_primary_bge_embeddings.npy"
)
DEFAULT_NON_ENGLISH_SLICE = (
    PROJECT_ROOT / "data/processed/eval_slices_v2_1/non_english_eval_slice_v2_1.jsonl"
)
DEFAULT_LINKED_DUP_SLICE = (
    PROJECT_ROOT / "data/processed/eval_slices_v2_1/linked_duplicate_eval_slice_v2_1.jsonl"
)


@dataclass(frozen=True)
class SplitData:
    """Immutable view of a single frozen split with aligned text, t=0 features, and embeddings."""

    name: str
    record_uids: tuple[str, ...]
    repos: tuple[str, ...]
    created_at_utc: tuple[str, ...]
    y: np.ndarray
    text_raw: tuple[str, ...]
    text_stripped: tuple[str, ...]
    title_sanitized: tuple[str, ...]
    title_stripped: tuple[str, ...]
    has_traceback: np.ndarray
    has_code_block: np.ndarray
    log_line_count: np.ndarray
    char_len: np.ndarray
    lang_code: tuple[str, ...]
    raw_labels: tuple[tuple[str, ...], ...]
    embeddings: np.ndarray

    @property
    def size(self) -> int:
        return int(self.y.shape[0])

    def get_texts(self, column: str = "text_stripped") -> tuple[str, ...]:
        if column == "text_stripped":
            return self.text_stripped
        if column == "text_raw":
            return self.text_raw
        raise ValueError(f"Unsupported text column: {column!r}")

    def structural_matrix(self) -> np.ndarray:
        """Return strictly t=0 numerical structural feature matrix `(N, 4)`."""
        return np.column_stack(
            [
                self.has_traceback.astype(np.float32),
                self.has_code_block.astype(np.float32),
                np.log1p(np.maximum(self.log_line_count.astype(np.float32), 0.0)),
                np.log1p(np.maximum(self.char_len.astype(np.float32), 0.0)),
            ]
        ).astype(np.float32)


@dataclass(frozen=True)
class FrozenDatasetBundle:
    """Verified collection of all 5 frozen Protocol T1 splits plus provenance hashes."""

    splits: dict[str, SplitData]
    hashes: dict[str, str]
    integrity_summary: dict[str, Any]

    @property
    def train(self) -> SplitData:
        return self.splits["train_repos"]

    @property
    def val_cal(self) -> SplitData:
        return self.splits["val_cal"]

    @property
    def val_select(self) -> SplitData:
        return self.splits["val_select"]

    @property
    def test_repos(self) -> SplitData:
        return self.splits["test_repos"]

    @property
    def test_temporal(self) -> SplitData:
        return self.splits["test_temporal"]


def _verify_hash(path: Path, expected: str | None, label: str) -> str:
    actual = compute_file_sha256(path)
    if expected is not None and actual.lower() != expected.lower():
        raise ManifestIntegrityError(
            f"Frozen artifact hash mismatch for {label} ({path}): "
            f"expected {expected}, got {actual}."
        )
    return actual


def load_frozen_splits_bundle(
    *,
    deduped_parquet: Path = DEFAULT_DEDUPED_PARQUET,
    cleaned_parquet: Path = DEFAULT_CLEANED_PARQUET,
    frozen_splits_path: Path = DEFAULT_FROZEN_SPLITS,
    removed_clusters_path: Path = DEFAULT_REMOVED_CLUSTERS,
    embeddings_path: Path = DEFAULT_BGE_EMBEDDINGS,
    verify_pinned_hashes: bool = True,
) -> FrozenDatasetBundle:
    """Verify frozen Phase 2 invariants and load all 5 orthogonal Protocol T1 splits."""
    cfg = load_all_configs()

    hashes = {
        "frozen_splits_json": _verify_hash(
            frozen_splits_path,
            EXPECTED_FROZEN_SPLITS_SHA256 if verify_pinned_hashes else None,
            "frozen_splits.json",
        ),
        "deduped_parquet": _verify_hash(
            deduped_parquet,
            EXPECTED_DEDUPED_PARQUET_SHA256 if verify_pinned_hashes else None,
            "t2_primary_deduped_v2_1.parquet",
        ),
        "bge_embeddings_npy": _verify_hash(
            embeddings_path,
            EXPECTED_EMBEDDINGS_SHA256 if verify_pinned_hashes else None,
            "t2_v2_primary_bge_embeddings.npy",
        ),
        "removed_clusters_jsonl": _verify_hash(
            removed_clusters_path,
            EXPECTED_REMOVED_CLUSTERS_SHA256 if verify_pinned_hashes else None,
            "t2_semantic_dedup_clusters_v2_1.jsonl",
        ),
    }

    # Check schema for zero forbidden post-creation columns
    schema_cols = set(pq.read_schema(deduped_parquet).names)
    forbidden = set(cfg.priority_rules.forbidden_post_creation_features)
    leaked_cols = sorted(schema_cols & forbidden)
    if leaked_cols:
        raise ManifestIntegrityError(
            f"Forbidden post-creation columns found in deduped parquet: {leaked_cols}"
        )

    splits_payload = json.loads(frozen_splits_path.read_text(encoding="utf-8"))
    splits_map: dict[str, list[str]] = splits_payload["splits"]
    if set(splits_map.keys()) != set(SPLIT_NAMES):
        raise ManifestIntegrityError(
            f"Unexpected split keys in {frozen_splits_path}: {sorted(splits_map.keys())}"
        )

    # Disjointness across splits
    all_split_uids: list[str] = []
    for s_name in SPLIT_NAMES:
        all_split_uids.extend(splits_map[s_name])
    unique_split_uids = set(all_split_uids)
    if len(all_split_uids) != len(unique_split_uids):
        raise ManifestIntegrityError("Duplicate record_uid found across frozen splits.")

    # Removed-UID leak check
    removed_uids: set[str] = set()
    with removed_clusters_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                removed_uids.add(json.loads(line)["removed_record_uid"])
    if unique_split_uids & removed_uids:
        raise ManifestIntegrityError("Removed duplicate record_uid leaked into frozen splits.")

    # Load required columns from deduped parquet
    needed_cols = [
        "record_uid",
        "repo_full_name",
        "created_at_utc",
        "canonical_label",
        "raw_labels_json",
        "title_sanitized",
        "title_stripped",
        "text_raw",
        "text_stripped",
        "has_traceback",
        "has_code_block",
        "log_line_count",
        "char_len",
        "lang_code",
    ]
    tbl = pq.read_table(deduped_parquet, columns=needed_cols)
    dedup_uids = tbl["record_uid"].to_pylist()
    if len(dedup_uids) != len(set(dedup_uids)):
        raise ManifestIntegrityError("Non-unique record_uid detected in deduped parquet.")
    uid_to_row = {u: idx for idx, u in enumerate(dedup_uids)}
    if not unique_split_uids.issubset(uid_to_row.keys()):
        missing = len(unique_split_uids - uid_to_row.keys())
        raise ManifestIntegrityError(f"{missing} frozen split UIDs missing from deduped parquet.")
    if set(dedup_uids) & removed_uids:
        raise ManifestIntegrityError("Removed duplicate record_uid detected in deduped parquet.")

    # Map record_uid -> row in cleaned_v2 parquet to slice verified precomputed BGE embeddings
    cleaned_uids = pq.read_table(cleaned_parquet, columns=["record_uid"])["record_uid"].to_pylist()
    emb_mmap = np.load(embeddings_path, mmap_mode="r")
    if emb_mmap.ndim != 2 or emb_mmap.shape != (len(cleaned_uids), 384):
        raise ManifestIntegrityError(
            f"Embeddings shape mismatch: got {emb_mmap.shape}, expected ({len(cleaned_uids)}, 384)."
        )
    if emb_mmap.dtype != np.float32:
        raise ManifestIntegrityError(f"Expected float32 embeddings, got {emb_mmap.dtype}.")
    uid_to_emb_row = {u: idx for idx, u in enumerate(cleaned_uids)}

    repos_col = tbl["repo_full_name"].to_pylist()
    created_col = tbl["created_at_utc"].to_pylist()
    labels_col = tbl["canonical_label"].to_pylist()
    raw_lbl_col = tbl["raw_labels_json"].to_pylist()
    title_san_col = tbl["title_sanitized"].to_pylist()
    title_str_col = tbl["title_stripped"].to_pylist()
    text_raw_col = tbl["text_raw"].to_pylist()
    text_str_col = tbl["text_stripped"].to_pylist()
    tb_col = tbl["has_traceback"].to_pylist()
    cb_col = tbl["has_code_block"].to_pylist()
    log_col = tbl["log_line_count"].to_pylist()
    clen_col = tbl["char_len"].to_pylist()
    lang_col = tbl["lang_code"].to_pylist()

    built_splits: dict[str, SplitData] = {}
    repo_sets: dict[str, set[str]] = {}
    date_bounds: dict[str, tuple[str, str]] = {}

    for split_name in SPLIT_NAMES:
        s_uids = tuple(splits_map[split_name])
        p_idxs = [uid_to_row[u] for u in s_uids]
        e_idxs = [uid_to_emb_row[u] for u in s_uids]

        s_repos = tuple(repos_col[i] for i in p_idxs)
        s_dates = tuple(created_col[i] for i in p_idxs)
        s_labels = np.array([CLASS_TO_INDEX[labels_col[i]] for i in p_idxs], dtype=np.int32)
        s_raw_labels = tuple(
            tuple(json.loads(raw_lbl_col[i])) if raw_lbl_col[i] else () for i in p_idxs
        )
        s_emb = np.ascontiguousarray(emb_mmap[e_idxs], dtype=np.float32)
        if not np.all(np.isfinite(s_emb)):
            raise ManifestIntegrityError(f"Non-finite BGE embeddings found in split {split_name}.")

        built_splits[split_name] = SplitData(
            name=split_name,
            record_uids=s_uids,
            repos=s_repos,
            created_at_utc=s_dates,
            y=s_labels,
            text_raw=tuple(text_raw_col[i] or "" for i in p_idxs),
            text_stripped=tuple(text_str_col[i] or "" for i in p_idxs),
            title_sanitized=tuple(title_san_col[i] or "" for i in p_idxs),
            title_stripped=tuple(title_str_col[i] or "" for i in p_idxs),
            has_traceback=np.array([bool(tb_col[i]) for i in p_idxs], dtype=np.bool_),
            has_code_block=np.array([bool(cb_col[i]) for i in p_idxs], dtype=np.bool_),
            log_line_count=np.array([int(log_col[i] or 0) for i in p_idxs], dtype=np.int32),
            char_len=np.array([int(clen_col[i] or 0) for i in p_idxs], dtype=np.int32),
            lang_code=tuple(lang_col[i] or "unknown" for i in p_idxs),
            raw_labels=s_raw_labels,
            embeddings=s_emb,
        )
        repo_sets[split_name] = set(s_repos)
        date_bounds[split_name] = (min(s_dates), max(s_dates))

    # Verify strict 2D orthogonal repo & temporal isolation
    disjoint_pairs = (
        ("train_repos", "val_cal"),
        ("train_repos", "val_select"),
        ("train_repos", "test_repos"),
        ("val_cal", "val_select"),
        ("val_cal", "test_repos"),
        ("val_select", "test_repos"),
        ("test_temporal", "test_repos"),
    )
    for a, b in disjoint_pairs:
        ov = repo_sets[a] & repo_sets[b]
        if ov:
            raise ManifestIntegrityError(
                f"Repository isolation violation between {a} and {b}: {sorted(ov)}"
            )

    for hist_split in ("train_repos", "val_cal", "val_select"):
        if date_bounds[hist_split][1] >= PROTOCOL_T1_CUTOFF_UTC:
            raise ManifestIntegrityError(
                f"Temporal leak in {hist_split}: max date {date_bounds[hist_split][1]} "
                f">= {PROTOCOL_T1_CUTOFF_UTC}."
            )
    if date_bounds["test_temporal"][0] < PROTOCOL_T1_CUTOFF_UTC:
        raise ManifestIntegrityError(
            f"Temporal leak in test_temporal: min date {date_bounds['test_temporal'][0]} "
            f"< {PROTOCOL_T1_CUTOFF_UTC}."
        )

    integrity_summary = {
        "dedup_row_count": len(dedup_uids),
        "removed_row_count": len(removed_uids),
        "assigned_uid_count": len(unique_split_uids),
        "forbidden_columns_present": leaked_cols,
        "split_sizes": {k: v.size for k, v in built_splits.items()},
        "split_repo_counts": {k: len(repo_sets[k]) for k in SPLIT_NAMES},
        "split_date_bounds": date_bounds,
        "zero_repo_overlap_verified": True,
        "temporal_cutoff_verified": PROTOCOL_T1_CUTOFF_UTC,
        "zero_removed_uid_leakage_verified": True,
    }
    return FrozenDatasetBundle(
        splits=built_splits,
        hashes=hashes,
        integrity_summary=integrity_summary,
    )


def load_non_english_eval_slice(
    bundle: FrozenDatasetBundle,
    *,
    slice_path: Path = DEFAULT_NON_ENGLISH_SLICE,
) -> dict[str, Any]:
    """Load the held-out non-English evaluation slice with zero train/val_cal overlap check."""
    protected = set(bundle.train.record_uids) | set(bundle.val_cal.record_uids)
    rows = [
        json.loads(line)
        for line in slice_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    overlap = [r["record_uid"] for r in rows if r["record_uid"] in protected]
    if overlap:
        raise ManifestIntegrityError(
            f"Non-English eval slice leaked {len(overlap)} protected UIDs."
        )
    return {
        "sha256": compute_file_sha256(slice_path),
        "rows": rows,
        "count": len(rows),
    }


def load_linked_duplicate_eval_slice(
    bundle: FrozenDatasetBundle,
    *,
    slice_path: Path = DEFAULT_LINKED_DUP_SLICE,
) -> dict[str, Any]:
    """Load the held-out causal linked-duplicate slice with zero train/val_cal overlap check."""
    protected = set(bundle.train.record_uids) | set(bundle.val_cal.record_uids)
    rows = [
        json.loads(line)
        for line in slice_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in rows:
        q_uid = r.get("query_record_uid") or r.get("source_record_uid")
        if q_uid in protected or r.get("target_record_uid") in protected:
            raise ManifestIntegrityError("Linked-duplicate eval slice leaked a protected UID.")
    return {
        "sha256": compute_file_sha256(slice_path),
        "rows": rows,
        "count": len(rows),
    }
