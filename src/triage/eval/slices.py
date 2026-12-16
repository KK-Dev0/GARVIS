"""Stage G — Linked-Duplicate Eval Subset & Non-English Slice Parsers (Zero Leakage).

Builds auditable, provenance-tracked evaluation slices directly from the cleaned primary
Scenario T2 corpus (`t2_primary_cleaned.parquet` / post-dedup Parquet):
1. Linked-Duplicate Evaluation Subset (`build_linked_duplicate_slice`):
   Extracts explicit creation-time duplicate references (`duplicate of #123`, `dup of #123`,
   `duplicates #123`, `same as #123`) resolved strictly against an EARLIER issue `#123` in
   the same repository, for honest Recall@3 / MRR benchmarking of `bge-small` cosine > 0.82
   duplicate retrieval.
2. Non-English Evaluation Slice (`build_non_english_slice`):
   Extracts all `lang_code not in {"en", "unknown"}` issues (Blueprint §3 B9) for non-English
   slice accuracy and lower-threshold abstention evaluation.
3. Zero-Leakage Verifier (`verify_slice_zero_leakage`):
   Fails closed if any held-out slice evaluation item overlaps `train_repos` or `val_cal`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from triage import CANONICAL_CLASSES
from triage.clean.splits import RepoSplitPlan, build_orthogonal_split_assignments
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import compute_file_sha256

# ReDoS-safe explicit duplicate cross-reference pattern (same-repo `#<issue_number>`)
_EXPLICIT_DUP_REF_RE = re.compile(
    r"(?i)\b(?:duplicate\s+of|duplicates|dup\s+of|duplicated\s+by|same\s+as|same\s+issue\s+as)"
    r"\s+(?:issue\s+)?#(\d{1,7})\b"
)

HELD_OUT_EVAL_SPLITS: frozenset[str] = frozenset({"val_select", "test_repos", "test_temporal"})


def parse_explicit_duplicate_refs(text: str) -> list[int]:
    """Return unique issue numbers explicitly referenced as duplicates in creation-time text."""
    if not text:
        return []
    seen: list[int] = []
    for match in _EXPLICIT_DUP_REF_RE.finditer(text):
        num = int(match.group(1))
        if num > 0 and num not in seen:
            seen.append(num)
    return seen


def verify_slice_zero_leakage(
    *,
    eval_record_uids: Iterable[str],
    protected_train_val_uids: Iterable[str],
    slice_name: str,
) -> dict[str, Any]:
    """Fail closed if any held-out slice evaluation UID overlaps protected train/val_cal UIDs."""
    eval_set = set(eval_record_uids)
    protected_set = set(protected_train_val_uids)
    overlap = sorted(eval_set & protected_set)
    if overlap:
        raise ManifestIntegrityError(
            f"Slice '{slice_name}' leaked {len(overlap)} record(s) into train/val_cal: "
            f"{overlap[:5]}"
        )
    return {
        "slice_name": slice_name,
        "verified_zero_leakage": True,
        "eval_count": len(eval_set),
        "protected_count": len(protected_set),
        "overlap_count": 0,
    }


def _assign_uid_split_lookup(
    *,
    record_uids: list[str],
    repos: list[str],
    created_at_utcs: list[str],
    canonical_labels: list[str],
    content_sha256s: list[str],
    plan: RepoSplitPlan | None = None,
    seed: int = 42,
) -> tuple[RepoSplitPlan, dict[str, str], dict[str, list[str]]]:
    active_plan, split_uids, _ = build_orthogonal_split_assignments(
        record_uids=record_uids,
        repos=repos,
        created_at_utcs=created_at_utcs,
        canonical_labels=canonical_labels,
        content_sha256s=content_sha256s,
        plan=plan,
        seed=seed,
    )
    uid_to_split: dict[str, str] = {}
    for s_name, uids in split_uids.items():
        for u in uids:
            uid_to_split[u] = s_name
    return active_plan, uid_to_split, split_uids


def build_non_english_slice(
    *,
    primary_parquet: Path,
    output_jsonl: Path,
    output_manifest_json: Path,
    plan: RepoSplitPlan | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract Blueprint §3 B9 non-English evaluation slice with zero train/val_cal leakage."""
    tbl = pq.read_table(
        primary_parquet,
        columns=[
            "record_uid",
            "repo_full_name",
            "issue_number",
            "created_at_utc",
            "canonical_label",
            "content_sha256",
            "lang_code",
        ],
    )
    uids = tbl.column("record_uid").to_pylist()
    repos = tbl.column("repo_full_name").to_pylist()
    nums = tbl.column("issue_number").to_pylist()
    dts = tbl.column("created_at_utc").to_pylist()
    labels = tbl.column("canonical_label").to_pylist()
    shas = tbl.column("content_sha256").to_pylist()
    langs = tbl.column("lang_code").to_pylist()

    active_plan, uid_to_split, split_uids = _assign_uid_split_lookup(
        record_uids=uids,
        repos=repos,
        created_at_utcs=dts,
        canonical_labels=labels,
        content_sha256s=shas,
        plan=plan,
        seed=seed,
    )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_manifest_json.parent.mkdir(parents=True, exist_ok=True)

    eval_records: list[dict[str, Any]] = []
    all_lang_counts: Counter[str] = Counter()
    eval_lang_counts: Counter[str] = Counter()
    eval_split_counts: Counter[str] = Counter()
    eval_class_counts: Counter[str] = Counter()
    skipped_non_eval = 0

    for uid, repo, num, dt, lbl, lang in zip(uids, repos, nums, dts, labels, langs, strict=True):
        if lang in ("en", "unknown", ""):
            continue
        all_lang_counts[lang] += 1
        split_role = uid_to_split.get(uid, "unassigned_capped_or_train_only")
        if split_role not in HELD_OUT_EVAL_SPLITS:
            skipped_non_eval += 1
            continue
        eval_lang_counts[lang] += 1
        eval_split_counts[split_role] += 1
        eval_class_counts[lbl] += 1
        eval_records.append(
            {
                "record_uid": uid,
                "repo_full_name": repo,
                "issue_number": int(num),
                "created_at_utc": dt,
                "canonical_label": lbl,
                "lang_code": lang,
                "planned_split_role": split_role,
            }
        )

    protected = set(split_uids["train_repos"]) | set(split_uids["val_cal"])
    leak_audit = verify_slice_zero_leakage(
        eval_record_uids=[r["record_uid"] for r in eval_records],
        protected_train_val_uids=protected,
        slice_name="non_english_eval_slice",
    )

    with output_jsonl.open("w", encoding="utf-8") as fh:
        for rec in eval_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "slice": "non_english_eval_slice",
        "source_parquet": primary_parquet.name,
        "source_parquet_sha256": compute_file_sha256(primary_parquet),
        "output_jsonl": str(output_jsonl),
        "output_jsonl_sha256": compute_file_sha256(output_jsonl),
        "total_non_english_in_corpus": sum(all_lang_counts.values()),
        "excluded_train_or_val_cal_count": skipped_non_eval,
        "held_out_eval_count": len(eval_records),
        "all_corpus_language_counts": dict(all_lang_counts.most_common()),
        "held_out_eval_language_counts": dict(eval_lang_counts.most_common()),
        "held_out_eval_split_counts": dict(eval_split_counts),
        "held_out_eval_class_counts": {c: eval_class_counts[c] for c in CANONICAL_CLASSES},
        "planned_test_repos": list(active_plan.test_repos),
        "leakage_audit": leak_audit,
    }
    output_manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_linked_duplicate_slice(
    *,
    primary_parquet: Path,
    output_jsonl: Path,
    output_manifest_json: Path,
    plan: RepoSplitPlan | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract held-out explicit linked-duplicate `(query, target)` pairs with zero train leak."""
    tbl = pq.read_table(
        primary_parquet,
        columns=[
            "record_uid",
            "repo_full_name",
            "issue_number",
            "created_at_utc",
            "canonical_label",
            "content_sha256",
            "text_raw",
        ],
    )
    uids = tbl.column("record_uid").to_pylist()
    repos = tbl.column("repo_full_name").to_pylist()
    nums = tbl.column("issue_number").to_pylist()
    dts = tbl.column("created_at_utc").to_pylist()
    labels = tbl.column("canonical_label").to_pylist()
    shas = tbl.column("content_sha256").to_pylist()
    texts_raw = tbl.column("text_raw").to_pylist()

    active_plan, uid_to_split, split_uids = _assign_uid_split_lookup(
        record_uids=uids,
        repos=repos,
        created_at_utcs=dts,
        canonical_labels=labels,
        content_sha256s=shas,
        plan=plan,
        seed=seed,
    )

    # Index `(repo, issue_number) -> row idx` for resolving earlier same-repo targets
    repo_num_to_idx: dict[tuple[str, int], int] = {}
    for idx, (r, n) in enumerate(zip(repos, nums, strict=True)):
        repo_num_to_idx[(r, int(n))] = idx

    protected = set(split_uids["train_repos"]) | set(split_uids["val_cal"])

    total_resolved_pairs = 0
    excluded_non_eval_pairs = 0
    eval_pairs: list[dict[str, Any]] = []
    per_repo: Counter[str] = Counter()
    per_split: Counter[str] = Counter()

    for idx in range(len(uids)):
        refs = parse_explicit_duplicate_refs(texts_raw[idx])
        if not refs:
            continue
        q_uid = uids[idx]
        q_repo = repos[idx]
        q_num = int(nums[idx])
        q_dt = dts[idx]
        q_split = uid_to_split.get(q_uid, "unassigned_capped_or_train_only")

        for target_num in refs:
            if target_num == q_num:
                continue
            t_idx = repo_num_to_idx.get((q_repo, target_num))
            if t_idx is None:
                continue
            # Strictly require target issue to predate query issue (temporal causality)
            if dts[t_idx] >= q_dt:
                continue
            total_resolved_pairs += 1
            t_uid = uids[t_idx]
            t_split = uid_to_split.get(t_uid, "unassigned_capped_or_train_only")

            # Strict zero-leakage: query MUST be in held-out eval split and neither endpoint
            # may appear in protected train_repos/val_cal when building eval-only pairs
            if q_split not in HELD_OUT_EVAL_SPLITS or q_uid in protected or t_uid in protected:
                excluded_non_eval_pairs += 1
                continue

            per_repo[q_repo] += 1
            per_split[q_split] += 1
            eval_pairs.append(
                {
                    "repo_full_name": q_repo,
                    "query_record_uid": q_uid,
                    "query_issue_number": q_num,
                    "query_created_at_utc": q_dt,
                    "query_canonical_label": labels[idx],
                    "query_split_role": q_split,
                    "target_record_uid": t_uid,
                    "target_issue_number": target_num,
                    "target_created_at_utc": dts[t_idx],
                    "target_canonical_label": labels[t_idx],
                    "target_split_role": t_split,
                }
            )

    all_eval_uids = {p["query_record_uid"] for p in eval_pairs} | {
        p["target_record_uid"] for p in eval_pairs
    }
    leak_audit = verify_slice_zero_leakage(
        eval_record_uids=all_eval_uids,
        protected_train_val_uids=protected,
        slice_name="linked_duplicate_eval_slice",
    )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_manifest_json.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for pair in eval_pairs:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")

    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "slice": "linked_duplicate_eval_slice",
        "source_parquet": primary_parquet.name,
        "source_parquet_sha256": compute_file_sha256(primary_parquet),
        "output_jsonl": str(output_jsonl),
        "output_jsonl_sha256": compute_file_sha256(output_jsonl),
        "total_resolved_causal_pairs_in_corpus": total_resolved_pairs,
        "excluded_train_or_val_cal_pairs": excluded_non_eval_pairs,
        "held_out_eval_pairs_count": len(eval_pairs),
        "held_out_eval_split_counts": dict(per_split),
        "held_out_eval_per_repo": dict(per_repo.most_common()),
        "planned_test_repos": list(active_plan.test_repos),
        "leakage_audit": leak_audit,
    }
    output_manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
