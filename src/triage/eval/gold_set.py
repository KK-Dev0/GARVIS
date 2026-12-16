"""Stage F — S3 150-Issue Gold Set Sampling & 24h Blind Re-Annotation Harness.

Implements Blueprint v4.0 §6 Step 1:
- Stratified 150-issue Gold Set drawn strictly from held-out `test_repos` (~100) and
  `val_select` (~50) repositories — ZERO issues from `train_repos`, `val_cal`, or
  `TRAIN_ONLY_REPOS`, and ZERO post-horizon future-drift items.
- Exports completely blind Pass-1 (`150` issues) and 24-hour Pass-2 (`50` reshuffled issues)
  annotation sheets with EMPTY human annotation columns (NEVER fabricates annotations and
  NEVER exposes GitHub labels inside the annotator sheets).
- Provides exact Cohen's Kappa (4-class type) and Quadratic Weighted Kappa (QWK, ordinal
  P0..P3 priority) evaluators for intra-rater reliability verification.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from triage import CANONICAL_CLASSES, CANONICAL_PRIORITIES
from triage.clean.priority_labels import PriorityLabelMapper
from triage.clean.splits import RepoSplitPlan, build_orthogonal_split_assignments
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import compute_file_sha256

BLIND_CSV_COLUMNS: tuple[str, ...] = (
    "annotation_id",
    "repo_full_name",
    "created_at_utc",
    "title_sanitized",
    "text_raw_excerpt",
    "has_traceback",
    "has_code_block",
    "lang_code",
    "human_type",
    "human_priority",
    "human_security_intent",
    "human_missing_info",
    "annotator_notes",
    "annotated_at_utc",
)


def compute_cohen_kappa(
    y1: Sequence[str],
    y2: Sequence[str],
    *,
    labels: Sequence[str] = CANONICAL_CLASSES,
) -> float:
    """Exact unweighted Cohen's Kappa for categorical inter/intra-rater agreement."""
    if len(y1) != len(y2) or not y1:
        raise ValueError("y1 and y2 must be non-empty sequences of equal length.")
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(y1, y2, strict=True):
        if a not in label_to_idx or b not in label_to_idx:
            raise ValueError(f"Unknown label pair ({a!r}, {b!r}); allowed={list(labels)}")
        cm[label_to_idx[a], label_to_idx[b]] += 1.0

    n = float(np.sum(cm))
    po = float(np.trace(cm)) / n
    row_m = np.sum(cm, axis=1) / n
    col_m = np.sum(cm, axis=0) / n
    pe = float(np.sum(row_m * col_m))
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 6)


def compute_quadratic_weighted_kappa(
    y1: Sequence[str],
    y2: Sequence[str],
    *,
    ordered_labels: Sequence[str] = CANONICAL_PRIORITIES,
) -> float:
    """Exact Quadratic Weighted Kappa (QWK) for ordinal priority (`P0..P3`) agreement."""
    if len(y1) != len(y2) or not y1:
        raise ValueError("y1 and y2 must be non-empty sequences of equal length.")
    k = len(ordered_labels)
    if k < 2:
        raise ValueError("ordered_labels must contain at least 2 levels.")
    label_to_idx = {lbl: i for i, lbl in enumerate(ordered_labels)}

    observed = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(y1, y2, strict=True):
        if a not in label_to_idx or b not in label_to_idx:
            raise ValueError(
                f"Unknown ordinal label pair ({a!r}, {b!r}); allowed={list(ordered_labels)}"
            )
        observed[label_to_idx[a], label_to_idx[b]] += 1.0

    n = float(np.sum(observed))
    hist_a = np.sum(observed, axis=1)
    hist_b = np.sum(observed, axis=0)
    expected = np.outer(hist_a, hist_b) / n

    idx = np.arange(k, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / float((k - 1) ** 2)

    denom = float(np.sum(weights * expected))
    if denom < 1e-12:
        return 1.0 if float(np.sum(weights * observed)) < 1e-12 else 0.0
    numer = float(np.sum(weights * observed))
    return round(1.0 - (numer / denom), 6)


def _stratified_sample_pool(
    pool_indices: Sequence[int],
    canonical_labels: Sequence[str],
    repos: Sequence[str],
    weak_priorities: Sequence[str | None],
    *,
    target_n: int,
    seed: int,
) -> list[int]:
    """Deterministically sample `target_n` balanced across classes, repos, and priority labels."""
    if len(pool_indices) < target_n:
        raise ValueError(
            f"Candidate pool size ({len(pool_indices)}) is smaller than target_n ({target_n})."
        )

    rng = np.random.default_rng(seed)
    by_class: dict[str, list[int]] = defaultdict(list)
    for idx in sorted(pool_indices):
        by_class[canonical_labels[idx]].append(idx)

    # Target equal per-class representation (~target_n / 4), spilling if any class is thin
    base_quota = target_n // len(CANONICAL_CLASSES)
    rem = target_n - base_quota * len(CANONICAL_CLASSES)
    quotas: dict[str, int] = {}
    for pos, cls_name in enumerate(CANONICAL_CLASSES):
        desired = base_quota + (1 if pos < rem else 0)
        quotas[cls_name] = min(len(by_class[cls_name]), desired)

    while sum(quotas.values()) < target_n:
        growable = [c for c in CANONICAL_CLASSES if quotas[c] < len(by_class[c])]
        if not growable:
            break
        best_c = max(growable, key=lambda c: (len(by_class[c]) - quotas[c], c))
        quotas[best_c] += 1

    chosen: list[int] = []
    for cls_name in CANONICAL_CLASSES:
        q = quotas[cls_name]
        if q == 0:
            continue
        # Group by repo inside each class and round-robin, preferring ~50% with weak priority labels
        by_repo: dict[str, list[int]] = defaultdict(list)
        for idx in by_class[cls_name]:
            by_repo[repos[idx]].append(idx)

        repo_queues: dict[str, list[int]] = {}
        for r in sorted(by_repo.keys()):
            with_p = [i for i in by_repo[r] if weak_priorities[i] is not None]
            without_p = [i for i in by_repo[r] if weak_priorities[i] is None]
            with_p = [with_p[i] for i in rng.permutation(len(with_p)).tolist()]
            without_p = [without_p[i] for i in rng.permutation(len(without_p)).tolist()]
            # Interleave priority-labeled and unlabeled items so priority eval has rich coverage
            interleaved: list[int] = []
            for k in range(max(len(with_p), len(without_p))):
                if k < len(with_p):
                    interleaved.append(with_p[k])
                if k < len(without_p):
                    interleaved.append(without_p[k])
            repo_queues[r] = interleaved

        sorted_repos = sorted(repo_queues.keys())
        repo_order = [sorted_repos[i] for i in rng.permutation(len(sorted_repos)).tolist()]
        picked_cls: list[int] = []
        pos = 0
        while len(picked_cls) < q:
            added = False
            for r in repo_order:
                if pos < len(repo_queues[r]):
                    picked_cls.append(repo_queues[r][pos])
                    added = True
                    if len(picked_cls) >= q:
                        break
            if not added:
                break
            pos += 1
        chosen.extend(picked_cls)

    return [chosen[i] for i in rng.permutation(len(chosen)).tolist()]


def export_s3_gold_annotation_sheets(
    *,
    primary_parquet: Path,
    output_dir: Path,
    plan: RepoSplitPlan | None = None,
    target_total: int = 150,
    test_repos_count: int = 100,
    val_select_count: int = 50,
    pass2_reannotation_count: int = 50,
    seed: int = 42,
    excerpt_max_chars: int = 2500,
) -> dict[str, Any]:
    """Export blind S3 Pass-1 (150) and Pass-2 (50) annotation sheets strictly from held-out splits.

    NEVER pre-fills or fabricates human labels and NEVER leaks GitHub labels into annotator CSVs.
    """
    if test_repos_count + val_select_count != target_total:
        raise ValueError("test_repos_count + val_select_count must equal target_total.")
    if pass2_reannotation_count > target_total:
        raise ValueError("pass2_reannotation_count cannot exceed target_total.")

    tbl = pq.read_table(
        primary_parquet,
        columns=[
            "record_uid",
            "repo_full_name",
            "created_at_utc",
            "canonical_label",
            "raw_labels_json",
            "content_sha256",
            "title_sanitized",
            "text_raw",
            "has_traceback",
            "has_code_block",
            "lang_code",
        ],
    )
    record_uids = tbl.column("record_uid").to_pylist()
    repos = tbl.column("repo_full_name").to_pylist()
    created_at_utcs = tbl.column("created_at_utc").to_pylist()
    canonical_labels = tbl.column("canonical_label").to_pylist()
    raw_labels_jsons = tbl.column("raw_labels_json").to_pylist()
    content_sha256s = tbl.column("content_sha256").to_pylist()
    titles = tbl.column("title_sanitized").to_pylist()
    texts_raw = tbl.column("text_raw").to_pylist()
    has_tbs = tbl.column("has_traceback").to_pylist()
    has_codes = tbl.column("has_code_block").to_pylist()
    lang_codes = tbl.column("lang_code").to_pylist()

    active_plan, split_uids, _ = build_orthogonal_split_assignments(
        record_uids=record_uids,
        repos=repos,
        created_at_utcs=created_at_utcs,
        canonical_labels=canonical_labels,
        content_sha256s=content_sha256s,
        plan=plan,
        seed=seed,
    )

    uid_to_idx = {u: i for i, u in enumerate(record_uids)}
    test_pool = [uid_to_idx[u] for u in split_uids["test_repos"]]
    val_sel_pool = [uid_to_idx[u] for u in split_uids["val_select"]]
    train_uid_set = set(split_uids["train_repos"])

    pmapper = PriorityLabelMapper()
    weak_priorities: list[str | None] = [
        pmapper.map_labels(r, json.loads(rj)).canonical_priority
        for r, rj in zip(repos, raw_labels_jsons, strict=True)
    ]

    picked_test = _stratified_sample_pool(
        test_pool,
        canonical_labels,
        repos,
        weak_priorities,
        target_n=test_repos_count,
        seed=seed + 101,
    )
    picked_val = _stratified_sample_pool(
        val_sel_pool,
        canonical_labels,
        repos,
        weak_priorities,
        target_n=val_select_count,
        seed=seed + 202,
    )

    combined = [(idx, "test_repos") for idx in picked_test] + [
        (idx, "val_select") for idx in picked_val
    ]
    rng = np.random.default_rng(seed + 303)
    combined = [combined[i] for i in rng.permutation(len(combined)).tolist()]

    # Hard zero-leakage assertion: ZERO selected issues in train_repos or val_cal
    for idx, _role in combined:
        if record_uids[idx] in train_uid_set:
            raise ManifestIntegrityError(
                f"Gold set leak: '{record_uids[idx]}' found in train_repos!"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    pass1_csv = output_dir / "s3_gold_pass1_blind_sheet.csv"
    pass1_jsonl = output_dir / "s3_gold_pass1_blind_fulltext.jsonl"
    pass2_csv = output_dir / "s3_gold_pass2_blind_reannotation_50.csv"
    sealed_key_json = output_dir / "s3_gold_key_SEALED.json"

    pass1_entries: list[dict[str, Any]] = []
    with (
        pass1_csv.open("w", encoding="utf-8", newline="") as csv_fh,
        pass1_jsonl.open("w", encoding="utf-8") as jl_fh,
    ):
        writer = csv.DictWriter(csv_fh, fieldnames=list(BLIND_CSV_COLUMNS))
        writer.writeheader()

        for num, (idx, split_role) in enumerate(combined, start=1):
            ann_id = f"G-{num:03d}"
            full_txt = texts_raw[idx]
            excerpt = (
                full_txt
                if len(full_txt) <= excerpt_max_chars
                else full_txt[:excerpt_max_chars] + "\n...[TRUNCATED_SEE_FULLTEXT_JSONL]"
            )
            blind_row = {
                "annotation_id": ann_id,
                "repo_full_name": repos[idx],
                "created_at_utc": created_at_utcs[idx],
                "title_sanitized": titles[idx],
                "text_raw_excerpt": excerpt,
                "has_traceback": str(bool(has_tbs[idx])).lower(),
                "has_code_block": str(bool(has_codes[idx])).lower(),
                "lang_code": lang_codes[idx],
                "human_type": "",
                "human_priority": "",
                "human_security_intent": "",
                "human_missing_info": "",
                "annotator_notes": "",
                "annotated_at_utc": "",
            }
            writer.writerow(blind_row)
            jl_fh.write(
                json.dumps(
                    {
                        "annotation_id": ann_id,
                        "repo_full_name": repos[idx],
                        "created_at_utc": created_at_utcs[idx],
                        "title_sanitized": titles[idx],
                        "text_raw": full_txt,
                        "has_traceback": bool(has_tbs[idx]),
                        "has_code_block": bool(has_codes[idx]),
                        "lang_code": lang_codes[idx],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            pass1_entries.append(
                {
                    "annotation_id": ann_id,
                    "record_uid": record_uids[idx],
                    "planned_split_role": split_role,
                    "repo_full_name": repos[idx],
                    "github_canonical_label": canonical_labels[idx],
                    "github_cf5_weak_priority": weak_priorities[idx],
                    "row_idx": idx,
                }
            )

    # Select stratified 50-issue subset for 24-hour blind Pass-2 re-annotation
    pass1_indices = [e["row_idx"] for e in pass1_entries]
    row_to_pass1 = {e["row_idx"]: e for e in pass1_entries}
    pass2_row_idxs = _stratified_sample_pool(
        pass1_indices,
        canonical_labels,
        repos,
        weak_priorities,
        target_n=pass2_reannotation_count,
        seed=seed + 2400,
    )

    pass2_key: list[dict[str, Any]] = []
    with pass2_csv.open("w", encoding="utf-8", newline="") as csv_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=list(BLIND_CSV_COLUMNS))
        writer.writeheader()
        for num, idx in enumerate(pass2_row_idxs, start=1):
            r2_id = f"R2-{num:03d}"
            full_txt = texts_raw[idx]
            excerpt = (
                full_txt
                if len(full_txt) <= excerpt_max_chars
                else full_txt[:excerpt_max_chars] + "\n...[TRUNCATED_SEE_FULLTEXT_JSONL]"
            )
            writer.writerow(
                {
                    "annotation_id": r2_id,
                    "repo_full_name": repos[idx],
                    "created_at_utc": created_at_utcs[idx],
                    "title_sanitized": titles[idx],
                    "text_raw_excerpt": excerpt,
                    "has_traceback": str(bool(has_tbs[idx])).lower(),
                    "has_code_block": str(bool(has_codes[idx])).lower(),
                    "lang_code": lang_codes[idx],
                    "human_type": "",
                    "human_priority": "",
                    "human_security_intent": "",
                    "human_missing_info": "",
                    "annotator_notes": "",
                    "annotated_at_utc": "",
                }
            )
            p1_ref = row_to_pass1[idx]
            pass2_key.append(
                {
                    "reannotation_id": r2_id,
                    "pass1_annotation_id": p1_ref["annotation_id"],
                    "record_uid": p1_ref["record_uid"],
                }
            )

    class_dist = Counter(e["github_canonical_label"] for e in pass1_entries)
    prio_dist = Counter(e["github_cf5_weak_priority"] or "unlabeled" for e in pass1_entries)
    split_dist = Counter(e["planned_split_role"] for e in pass1_entries)

    key_payload = {
        "schema_version": "1.0",
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "reannotation_min_gap_hours": 24,
        "human_annotations_completed": False,
        "planned_test_repos": list(active_plan.test_repos),
        "planned_val_select_repos": list(active_plan.val_select_repos),
        "pass1_total": len(pass1_entries),
        "pass2_total": len(pass2_key),
        "pass1_split_counts": dict(split_dist),
        "pass1_hidden_github_class_counts": {c: class_dist[c] for c in CANONICAL_CLASSES},
        "pass1_hidden_cf5_priority_counts": dict(prio_dist),
        "pass1_csv_sha256": compute_file_sha256(pass1_csv),
        "pass1_jsonl_sha256": compute_file_sha256(pass1_jsonl),
        "pass2_csv_sha256": compute_file_sha256(pass2_csv),
        "pass1_entries": [{k: v for k, v in e.items() if k != "row_idx"} for e in pass1_entries],
        "pass2_mapping": pass2_key,
    }
    sealed_key_json.write_text(json.dumps(key_payload, indent=2) + "\n", encoding="utf-8")
    return {
        "pass1_csv": str(pass1_csv),
        "pass1_jsonl": str(pass1_jsonl),
        "pass2_csv": str(pass2_csv),
        "sealed_key_json": str(sealed_key_json),
        "pass1_total": len(pass1_entries),
        "pass2_total": len(pass2_key),
        "pass1_split_counts": dict(split_dist),
        "pass1_hidden_github_class_counts": {c: class_dist[c] for c in CANONICAL_CLASSES},
        "pass1_hidden_cf5_priority_counts": dict(prio_dist),
        "pass1_csv_sha256": key_payload["pass1_csv_sha256"],
        "pass2_csv_sha256": key_payload["pass2_csv_sha256"],
    }


def evaluate_blind_reannotation_agreement(
    *,
    pass1_completed_csv: Path,
    pass2_completed_csv: Path,
    sealed_key_json: Path,
    min_gap_hours: float = 24.0,
) -> dict[str, Any]:
    """Compute intra-rater Cohen's Kappa (type) & QWK (priority) on completed Pass-1/Pass-2 CSVs."""
    key = json.loads(sealed_key_json.read_text(encoding="utf-8"))

    def _read_ann(path: Path) -> dict[str, Mapping[str, str]]:
        rows: dict[str, dict[str, str]] = {}
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                aid = row["annotation_id"].strip()
                htype = row["human_type"].strip().lower()
                hprio = row["human_priority"].strip().upper()
                if htype not in CANONICAL_CLASSES:
                    raise ValueError(
                        f"Incomplete or invalid human_type {htype!r} for {aid} in {path.name}"
                    )
                if hprio not in CANONICAL_PRIORITIES:
                    raise ValueError(
                        f"Incomplete or invalid human_priority {hprio!r} for {aid} in {path.name}"
                    )
                rows[aid] = row
        return rows

    p1 = _read_ann(pass1_completed_csv)
    p2 = _read_ann(pass2_completed_csv)

    t1, t2, pr1, pr2 = [], [], [], []
    gap_violations = 0
    for link in key["pass2_mapping"]:
        a1 = p1[link["pass1_annotation_id"]]
        a2 = p2[link["reannotation_id"]]
        t1.append(a1["human_type"].strip().lower())
        t2.append(a2["human_type"].strip().lower())
        pr1.append(a1["human_priority"].strip().upper())
        pr2.append(a2["human_priority"].strip().upper())

        ts1 = a1.get("annotated_at_utc", "").strip()
        ts2 = a2.get("annotated_at_utc", "").strip()
        if ts1 and ts2:
            dt1 = datetime.fromisoformat(ts1.replace("Z", "+00:00"))
            dt2 = datetime.fromisoformat(ts2.replace("Z", "+00:00"))
            if (dt2 - dt1).total_seconds() < min_gap_hours * 3600.0:
                gap_violations += 1

    type_exact = sum(1 for a, b in zip(t1, t2, strict=True) if a == b) / len(t1)
    prio_exact = sum(1 for a, b in zip(pr1, pr2, strict=True) if a == b) / len(pr1)
    return {
        "paired_count": len(t1),
        "type_exact_agreement_pct": round(100.0 * type_exact, 2),
        "type_cohen_kappa": compute_cohen_kappa(t1, t2),
        "priority_exact_agreement_pct": round(100.0 * prio_exact, 2),
        "priority_qwk": compute_quadratic_weighted_kappa(pr1, pr2),
        "min_gap_hours_required": min_gap_hours,
        "gap_interval_violations": gap_violations,
    }
