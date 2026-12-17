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

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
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
    "annotator_id",
    "annotator_notes",
    "annotated_at_utc",
)

_FORBIDDEN_LEAK_COLUMNS: frozenset[str] = frozenset(
    {
        "canonical_label",
        "raw_labels_json",
        "record_uid",
        "planned_split_role",
        "github_canonical_label",
        "github_cf5_weak_priority",
        "predicted_label",
        "predicted_priority",
    }
)

_PLACEHOLDER_ANNOTATOR_IDS: frozenset[str] = frozenset(
    {"", "primary_annotator", "annotator", "default", "unknown", "test", "todo", "n/a", "none"}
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
                "annotator_id": "",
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
                    "annotator_id": "",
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
        "schema_version": "2.0",
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "source_parquet_name": primary_parquet.name,
        "source_parquet_sha256": compute_file_sha256(primary_parquet),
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

    p1_dts = [
        datetime.fromisoformat(a["annotated_at_utc"].strip().replace("Z", "+00:00"))
        for a in p1.values()
        if a.get("annotated_at_utc", "").strip()
    ]
    earliest_eligible_pass2 = (
        (max(p1_dts) + timedelta(hours=min_gap_hours)).isoformat() if p1_dts else None
    )

    return {
        "paired_count": len(t1),
        "type_exact_agreement_pct": round(100.0 * type_exact, 2),
        "type_cohen_kappa": compute_cohen_kappa(t1, t2),
        "priority_exact_agreement_pct": round(100.0 * prio_exact, 2),
        "priority_qwk": compute_quadratic_weighted_kappa(pr1, pr2),
        "min_gap_hours_required": min_gap_hours,
        "gap_interval_violations": gap_violations,
        "earliest_eligible_pass2_utc": earliest_eligible_pass2,
    }


def validate_completed_gold_sheet(
    *,
    completed_csv: Path,
    sealed_key_json: Path,
    sheet_kind: str = "pass1",
    require_auxiliary_booleans: bool = True,
    require_annotator_id: bool = True,
    min_unique_timestamps: int = 2,
    min_timestamp_span_seconds: float = 60.0,
    max_type_to_priority_dominance_rate: float = 0.85,
    max_documentation_p0_rate: float = 0.30,
) -> dict[str, Any]:
    """Forensic fail-closed audit of a completed Pass-1 or Pass-2 human annotation CSV.

    Rejects: missing/invalid labels, leaked columns, missing/placeholder `annotator_id`,
    batch-stamped constant timestamps, deterministic `human_type -> human_priority` bijections,
    and inverted `documentation -> P0` severity mappings.
    """
    if sheet_kind not in ("pass1", "pass2"):
        raise ValueError(f"sheet_kind must be 'pass1' or 'pass2', got {sheet_kind!r}")

    key = json.loads(sealed_key_json.read_text(encoding="utf-8"))
    expected_ids = (
        [e["annotation_id"] for e in key["pass1_entries"]]
        if sheet_kind == "pass1"
        else [m["reannotation_id"] for m in key["pass2_mapping"]]
    )

    with completed_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or [])
        rows = list(reader)

    failures: list[str] = []
    leaked = sorted(set(headers) & _FORBIDDEN_LEAK_COLUMNS)
    if leaked:
        failures.append(f"Forbidden leaked column(s) present in blind sheet: {leaked}")

    observed_ids = [(r.get("annotation_id") or "").strip() for r in rows]
    if len(rows) != len(expected_ids) or set(observed_ids) != set(expected_ids):
        failures.append(
            f"Annotation ID mismatch: expected {len(expected_ids)} exact IDs, got {len(rows)} rows."
        )

    invalid_type = 0
    invalid_prio = 0
    invalid_sec = 0
    invalid_miss = 0
    bad_annotator = 0
    unparseable_ts = 0
    parsed_dts: list[datetime] = []
    annotator_ids: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    prio_counts: Counter[str] = Counter()
    crosstab: dict[str, Counter[str]] = {c: Counter() for c in CANONICAL_CLASSES}

    for r in rows:
        ht = (r.get("human_type") or "").strip().lower()
        hp = (r.get("human_priority") or "").strip().upper()
        hs = (r.get("human_security_intent") or "").strip().lower()
        hm = (r.get("human_missing_info") or "").strip().lower()
        aid_user = (r.get("annotator_id") or "").strip()
        ts = (r.get("annotated_at_utc") or "").strip()

        if ht not in CANONICAL_CLASSES:
            invalid_type += 1
        else:
            type_counts[ht] += 1
        if hp not in CANONICAL_PRIORITIES:
            invalid_prio += 1
        else:
            prio_counts[hp] += 1
        if ht in CANONICAL_CLASSES and hp in CANONICAL_PRIORITIES:
            crosstab[ht][hp] += 1

        if require_auxiliary_booleans:
            if hs not in ("true", "false"):
                invalid_sec += 1
            if hm not in ("true", "false"):
                invalid_miss += 1

        if require_annotator_id:
            if aid_user.lower() in _PLACEHOLDER_ANNOTATOR_IDS:
                bad_annotator += 1
            else:
                annotator_ids[aid_user] += 1

        if not ts:
            unparseable_ts += 1
        else:
            try:
                parsed_dts.append(datetime.fromisoformat(ts.replace("Z", "+00:00")))
            except ValueError:
                unparseable_ts += 1

    if invalid_type > 0:
        failures.append(f"{invalid_type} row(s) have missing or invalid human_type.")
    if invalid_prio > 0:
        failures.append(f"{invalid_prio} row(s) have missing or invalid human_priority.")
    if invalid_sec > 0:
        failures.append(f"{invalid_sec} row(s) have missing or invalid human_security_intent.")
    if invalid_miss > 0:
        failures.append(f"{invalid_miss} row(s) have missing or invalid human_missing_info.")
    if bad_annotator > 0:
        failures.append(f"{bad_annotator} row(s) have missing or placeholder annotator_id.")
    if unparseable_ts > 0:
        failures.append(f"{unparseable_ts} row(s) have missing or unparseable annotated_at_utc.")

    unique_ts = len({dt.isoformat() for dt in parsed_dts})
    span_sec = (
        round((max(parsed_dts) - min(parsed_dts)).total_seconds(), 2)
        if len(parsed_dts) >= 2
        else 0.0
    )
    if parsed_dts and (unique_ts < min_unique_timestamps or span_sec < min_timestamp_span_seconds):
        failures.append(
            f"Suspected batch-stamped timestamps: unique={unique_ts} (<{min_unique_timestamps}) "
            f"or span={span_sec}s (<{min_timestamp_span_seconds}s)."
        )

    # Anti-bijection check: detect deterministic `human_type -> human_priority` collapse
    valid_pairs = sum(sum(c.values()) for c in crosstab.values())
    dominant_sum = sum(max(c.values()) for c in crosstab.values() if c)
    dominance_rate = round(dominant_sum / valid_pairs, 4) if valid_pairs > 0 else 0.0
    if valid_pairs >= 20 and dominance_rate >= max_type_to_priority_dominance_rate:
        failures.append(
            f"Suspected deterministic type->priority mapping: {dominant_sum}/{valid_pairs} "
            f"({100.0 * dominance_rate:.2f}%) rows collapse to a single priority per issue type."
        )

    doc_total = sum(crosstab["documentation"].values())
    doc_p0 = crosstab["documentation"]["P0"]
    doc_p0_rate = round(doc_p0 / doc_total, 4) if doc_total > 0 else 0.0
    if doc_total >= 5 and doc_p0_rate > max_documentation_p0_rate:
        failures.append(
            f"Inverted priority scale detected: {doc_p0}/{doc_total} ({100.0 * doc_p0_rate:.1f}%) "
            "documentation issues labeled P0 Critical "
            f"(max allowed {100.0 * max_documentation_p0_rate:.0f}%)."
        )

    earliest_pass2_utc = (
        (
            max(parsed_dts) + timedelta(hours=float(key.get("reannotation_min_gap_hours", 24)))
        ).isoformat()
        if parsed_dts and sheet_kind == "pass1"
        else None
    )

    return {
        "sheet_kind": sheet_kind,
        "valid": len(failures) == 0,
        "failures": failures,
        "row_count": len(rows),
        "annotator_ids": dict(annotator_ids),
        "unique_timestamps": unique_ts,
        "timestamp_span_seconds": span_sec,
        "timestamp_min_utc": min(parsed_dts).isoformat() if parsed_dts else None,
        "timestamp_max_utc": max(parsed_dts).isoformat() if parsed_dts else None,
        "earliest_eligible_pass2_utc": earliest_pass2_utc,
        "human_type_counts": {c: type_counts[c] for c in CANONICAL_CLASSES},
        "human_priority_counts": {p: prio_counts[p] for p in CANONICAL_PRIORITIES},
        "type_x_priority_crosstab": {
            c: {p: crosstab[c][p] for p in CANONICAL_PRIORITIES} for c in CANONICAL_CLASSES
        },
        "type_to_priority_dominance_rate": dominance_rate,
        "documentation_p0_rate": doc_p0_rate,
    }


def evaluate_priority_against_cf5(
    *,
    pass1_completed_csv: Path,
    sealed_key_json: Path,
) -> dict[str, Any]:
    """Workstream 6D: Independently evaluate human priority & type vs sealed CF5/GitHub labels."""
    val = validate_completed_gold_sheet(
        completed_csv=pass1_completed_csv,
        sealed_key_json=sealed_key_json,
        sheet_kind="pass1",
    )
    key = json.loads(sealed_key_json.read_text(encoding="utf-8"))
    ref_by_id = {e["annotation_id"]: e for e in key["pass1_entries"]}

    gh_types, hu_types = [], []
    gh_prios, hu_prios = [], []
    type_cm: dict[str, Counter[str]] = {c: Counter() for c in CANONICAL_CLASSES}
    prio_cm: dict[str, Counter[str]] = {p: Counter() for p in CANONICAL_PRIORITIES}

    with pass1_completed_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            aid = (r.get("annotation_id") or "").strip()
            ref = ref_by_id.get(aid)
            if ref is None:
                continue
            ht = (r.get("human_type") or "").strip().lower()
            hp = (r.get("human_priority") or "").strip().upper()
            if ht in CANONICAL_CLASSES:
                gt = ref["github_canonical_label"]
                gh_types.append(gt)
                hu_types.append(ht)
                type_cm[gt][ht] += 1
            gp = ref.get("github_cf5_weak_priority")
            if gp in CANONICAL_PRIORITIES and hp in CANONICAL_PRIORITIES:
                gh_prios.append(gp)
                hu_prios.append(hp)
                prio_cm[gp][hp] += 1

    return {
        "pass1_forensic_validation": val,
        "priority_benchmark_valid": val["valid"],
        "type_comparable_count": len(gh_types),
        "type_exact_agreement_pct": round(
            100.0 * sum(a == b for a, b in zip(gh_types, hu_types, strict=True)) / len(gh_types), 2
        )
        if gh_types
        else None,
        "type_cohen_kappa_vs_github": compute_cohen_kappa(gh_types, hu_types) if gh_types else None,
        "type_confusion_matrix_github_vs_human": {
            r: {c: type_cm[r][c] for c in CANONICAL_CLASSES} for r in CANONICAL_CLASSES
        },
        "cf5_priority_comparable_count": len(gh_prios),
        "cf5_priority_exact_agreement_pct": round(
            100.0 * sum(a == b for a, b in zip(gh_prios, hu_prios, strict=True)) / len(gh_prios), 2
        )
        if gh_prios
        else None,
        "cf5_priority_qwk_vs_human": compute_quadratic_weighted_kappa(gh_prios, hu_prios)
        if gh_prios
        else None,
        "cf5_priority_confusion_matrix_cf5_vs_human": {
            r: {c: prio_cm[r][c] for c in CANONICAL_PRIORITIES} for r in CANONICAL_PRIORITIES
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m triage.eval.gold_set",
        description="GARVIS Stage F — S3 Blind Gold Set Export & Forensic Validation CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export blank blind Pass-1 (150) & Pass-2 (50) sheets.")
    p_exp.add_argument("--primary", type=Path, required=True)
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--seed", type=int, default=42)

    p_v1 = sub.add_parser("validate-pass1", help="Forensically validate completed Pass-1 CSV.")
    p_v1.add_argument("--pass1", type=Path, required=True)
    p_v1.add_argument("--sealed-key", type=Path, required=True)

    p_ag = sub.add_parser(
        "evaluate-agreement",
        help="Validate Pass-1 & Pass-2, enforce >=24h gap, and score Cohen's Kappa + QWK + CF5.",
    )
    p_ag.add_argument("--pass1", type=Path, required=True)
    p_ag.add_argument("--pass2", type=Path, required=True)
    p_ag.add_argument("--sealed-key", type=Path, required=True)
    p_ag.add_argument("--min-gap-hours", type=float, default=24.0)

    args = parser.parse_args(argv)
    if args.cmd == "export":
        res = export_s3_gold_annotation_sheets(
            primary_parquet=args.primary,
            output_dir=args.out_dir,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "validate-pass1":
        res = evaluate_priority_against_cf5(
            pass1_completed_csv=args.pass1,
            sealed_key_json=args.sealed_key,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["priority_benchmark_valid"] else 2
    if args.cmd == "evaluate-agreement":
        v1 = validate_completed_gold_sheet(
            completed_csv=args.pass1, sealed_key_json=args.sealed_key, sheet_kind="pass1"
        )
        v2 = validate_completed_gold_sheet(
            completed_csv=args.pass2, sealed_key_json=args.sealed_key, sheet_kind="pass2"
        )
        ag = evaluate_blind_reannotation_agreement(
            pass1_completed_csv=args.pass1,
            pass2_completed_csv=args.pass2,
            sealed_key_json=args.sealed_key,
            min_gap_hours=args.min_gap_hours,
        )
        cf5 = evaluate_priority_against_cf5(
            pass1_completed_csv=args.pass1, sealed_key_json=args.sealed_key
        )
        ok = v1["valid"] and v2["valid"] and ag["gap_interval_violations"] == 0
        print(
            json.dumps(
                {
                    "accepted": ok,
                    "pass1_validation": v1,
                    "pass2_validation": v2,
                    "intra_rater_agreement": ag,
                    "cf5_evaluation": cf5,
                },
                indent=2,
            )
        )
        return 0 if ok else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
