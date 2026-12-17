"""Unit & adversarial tests for Stage F (S3 Gold Set QWK/Kappa) & Stage G (eval slices)."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from triage.clean.pipeline import CLEANED_CORPUS_SCHEMA
from triage.clean.splits import RepoSplitPlan
from triage.eval.gold_set import (
    compute_cohen_kappa,
    compute_quadratic_weighted_kappa,
    evaluate_blind_reannotation_agreement,
    evaluate_priority_against_cf5,
    export_s3_gold_annotation_sheets,
    validate_completed_gold_sheet,
)
from triage.eval.slices import (
    build_linked_duplicate_slice,
    build_non_english_slice,
    parse_explicit_duplicate_refs,
    verify_slice_zero_leakage,
)
from triage.security.errors import ManifestIntegrityError

pytestmark = pytest.mark.unit


def _build_synthetic_primary_parquet(path: Path) -> RepoSplitPlan:
    repos = [
        ("org1/train_a", "train_repos"),
        ("org2/val_c", "val_cal"),
        ("org3/val_s", "val_select"),
        ("org4/test_a", "test_repos"),
        ("org5/test_b", "test_repos"),
    ]
    classes = ("bug", "feature", "documentation", "question")
    buf: dict[str, list] = {name: [] for name in CLEANED_CORPUS_SCHEMA.names}
    seq = 0
    for repo, _role in repos:
        for i in range(1, 17):
            seq += 1
            cls_name = classes[(i - 1) % 4]
            lang = "zh" if i == 15 else ("ru" if i == 16 else "en")
            dt = datetime(2026, 2, i, 12, 0, 0, tzinfo=UTC)
            text = (
                f"Duplicate of #1: crash on parser step {i}"
                if i == 10
                else f"Issue {i} in {repo} for {cls_name}"
            )
            raw_lbls = [cls_name, "priority/critical-urgent"] if i % 4 == 1 else [cls_name]
            buf["record_uid"].append(f"{repo}#{i}:I_{seq}")
            buf["source_corpus"].append("s2_graphql_v4")
            buf["repo_full_name"].append(repo)
            buf["issue_number"].append(i)
            buf["node_id"].append(f"I_{seq}")
            buf["created_at"].append(dt.replace(tzinfo=None))
            buf["created_at_utc"].append(dt.isoformat())
            buf["protocol_t1_partition"].append("primary_historical")
            buf["split_role_constraint"].append("any")
            buf["canonical_label"].append(cls_name)
            buf["matched_canonical_count"].append(1)
            buf["raw_labels_json"].append(json.dumps(raw_lbls))
            buf["title_sanitized"].append(text)
            buf["title_stripped"].append(text)
            buf["text_raw"].append(text)
            buf["text_stripped"].append(text)
            buf["content_sha256"].append(f"sha_{seq}")
            buf["has_traceback"].append(False)
            buf["has_code_block"].append(False)
            buf["log_line_count"].append(0)
            buf["char_len"].append(len(text))
            buf["lang_code"].append(lang)
            buf["pii_redaction_count"].append(0)
            buf["had_bidi_or_zw"].append(False)
            buf["title_prefix_stripped"].append(False)
            buf["body_headers_stripped_count"].append(0)
            buf["bpo_blocks_stripped_count"].append(0)
            buf["swift_jira_blocks_stripped_count"].append(0)
            buf["html_comments_stripped_count"].append(0)
            buf["body_empty_after_migration_strip"].append(False)

    pq.write_table(pa.Table.from_pydict(buf, schema=CLEANED_CORPUS_SCHEMA), path)
    return RepoSplitPlan(
        seed=42,
        train_repos=("org1/train_a",),
        val_cal_repos=("org2/val_c",),
        val_select_repos=("org3/val_s",),
        test_repos=("org4/test_a", "org5/test_b"),
        train_only_repos=(),
        max_repos_per_org=2,
    )


def test_kappa_and_qwk_mathematical_invariants() -> None:
    """Verify exact Cohen's Kappa and Quadratic Weighted Kappa (QWK) properties."""
    y = ["bug", "feature", "documentation", "question"] * 5
    assert compute_cohen_kappa(y, y) == 1.0

    p = ["P0", "P1", "P2", "P3"] * 5
    assert compute_quadratic_weighted_kappa(p, p) == 1.0

    # Adjacent disagreement (P0 vs P1) MUST score strictly higher QWK than extreme (P0 vs P3)
    p_adj = ["P1", "P1", "P2", "P3"] * 5
    p_far = ["P3", "P1", "P2", "P3"] * 5
    assert compute_quadratic_weighted_kappa(p, p_adj) > compute_quadratic_weighted_kappa(p, p_far)


def test_s3_gold_export_is_strictly_blind_unfilled_and_scores_reannotation(tmp_path: Path) -> None:
    """Stage F exports blind unfilled sheets (zero GitHub labels, zero fabricated human labels)."""
    prim_pq = tmp_path / "primary.parquet"
    plan = _build_synthetic_primary_parquet(prim_pq)
    out_dir = tmp_path / "gold"

    summary = export_s3_gold_annotation_sheets(
        primary_parquet=prim_pq,
        output_dir=out_dir,
        plan=plan,
        target_total=24,
        test_repos_count=16,
        val_select_count=8,
        pass2_reannotation_count=8,
        seed=42,
    )
    assert summary["pass1_total"] == 24
    assert summary["pass2_total"] == 8

    p1_csv = Path(summary["pass1_csv"])
    p2_csv = Path(summary["pass2_csv"])
    key_json = Path(summary["sealed_key_json"])

    # Verify blind CSV contains ZERO GitHub labels and ZERO pre-filled human annotations
    with p1_csv.open("r", encoding="utf-8", newline="") as fh:
        rows1 = list(csv.DictReader(fh))
    assert len(rows1) == 24
    assert "canonical_label" not in rows1[0]
    assert "raw_labels_json" not in rows1[0]
    assert all(r["human_type"] == "" and r["human_priority"] == "" for r in rows1)
    assert all(r["repo_full_name"] not in ("org1/train_a", "org2/val_c") for r in rows1)

    # Unfilled Pass-1 CSV MUST be rejected by agreement scorer
    with pytest.raises(ValueError, match="Incomplete or invalid human_type"):
        evaluate_blind_reannotation_agreement(
            pass1_completed_csv=p1_csv,
            pass2_completed_csv=p2_csv,
            sealed_key_json=key_json,
        )

    # Simulate completed human annotations separated by 25 hours -> verify Kappa/QWK + 0 violations
    key = json.loads(key_json.read_text(encoding="utf-8"))
    filled1 = tmp_path / "p1_done.csv"
    filled2 = tmp_path / "p2_done.csv"
    types_cycle = ["bug", "feature", "documentation", "question"]
    prios_cycle = ["P0", "P1", "P2", "P3"]
    p1_type_by_id: dict[str, str] = {}
    p1_prio_by_id: dict[str, str] = {}

    with filled1.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows1[0].keys()))
        w.writeheader()
        for i, r in enumerate(rows1):
            r = dict(r)
            r["human_type"] = types_cycle[i % 4]
            r["human_priority"] = prios_cycle[i % 4]
            r["annotated_at_utc"] = "2026-12-16T18:00:00+00:00"
            p1_type_by_id[r["annotation_id"]] = r["human_type"]
            p1_prio_by_id[r["annotation_id"]] = r["human_priority"]
            w.writerow(r)

    r2_to_p1 = {m["reannotation_id"]: m["pass1_annotation_id"] for m in key["pass2_mapping"]}
    with p2_csv.open("r", encoding="utf-8", newline="") as fh:
        rows2 = list(csv.DictReader(fh))
    with filled2.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows2[0].keys()))
        w.writeheader()
        for r in rows2:
            r = dict(r)
            p1_id = r2_to_p1[r["annotation_id"]]
            r["human_type"] = p1_type_by_id[p1_id]
            r["human_priority"] = p1_prio_by_id[p1_id]
            r["annotated_at_utc"] = "2026-12-17T19:00:00+00:00"  # 25h later
            w.writerow(r)

    metrics = evaluate_blind_reannotation_agreement(
        pass1_completed_csv=filled1,
        pass2_completed_csv=filled2,
        sealed_key_json=key_json,
        min_gap_hours=24.0,
    )
    assert metrics["paired_count"] == 8
    assert metrics["type_cohen_kappa"] == 1.0
    assert metrics["priority_qwk"] == 1.0
    assert metrics["gap_interval_violations"] == 0


def test_stage_g_slices_enforce_causality_and_zero_train_leakage(tmp_path: Path) -> None:
    """Linked-duplicate and non-English slices exclude train/val_cal and fail closed on overlap."""
    assert parse_explicit_duplicate_refs("Duplicate of #42 and same as #99 (dup of #42)") == [
        42,
        99,
    ]

    prim_pq = tmp_path / "primary.parquet"
    plan = _build_synthetic_primary_parquet(prim_pq)

    ne_manifest = build_non_english_slice(
        primary_parquet=prim_pq,
        output_jsonl=tmp_path / "ne.jsonl",
        output_manifest_json=tmp_path / "ne_manifest.json",
        plan=plan,
    )
    # 5 repos x 2 non-English = 10 total; 3 held-out repos (val_s, test_a, test_b) -> 6 held-out
    assert ne_manifest["total_non_english_in_corpus"] == 10
    assert ne_manifest["held_out_eval_count"] == 6
    assert ne_manifest["excluded_train_or_val_cal_count"] == 4
    assert ne_manifest["leakage_audit"]["verified_zero_leakage"] is True

    ld_manifest = build_linked_duplicate_slice(
        primary_parquet=prim_pq,
        output_jsonl=tmp_path / "ld.jsonl",
        output_manifest_json=tmp_path / "ld_manifest.json",
        plan=plan,
    )
    # 5 repos each have issue #10 -> #1 (causal), 3 in held-out eval splits
    assert ld_manifest["total_resolved_causal_pairs_in_corpus"] == 5
    assert ld_manifest["held_out_eval_pairs_count"] == 3
    assert ld_manifest["excluded_train_or_val_cal_pairs"] == 2
    assert ld_manifest["leakage_audit"]["verified_zero_leakage"] is True

    with pytest.raises(ManifestIntegrityError, match="leaked 1 record"):
        verify_slice_zero_leakage(
            eval_record_uids=["org1/train_a#1:I_1", "org4/test_a#1:I_49"],
            protected_train_val_uids=["org1/train_a#1:I_1"],
            slice_name="test_slice",
        )


@pytest.mark.adversarial
def test_gold_forensic_validator_rejects_bijection_batch_timestamps_and_placeholder_id(
    tmp_path: Path,
) -> None:
    """Workstream 6: Forensic validator MUST fail closed on Pass-1 defects caught in audit."""
    prim_pq = tmp_path / "primary.parquet"
    plan = _build_synthetic_primary_parquet(prim_pq)
    out_dir = tmp_path / "gold_v2"
    summary = export_s3_gold_annotation_sheets(
        primary_parquet=prim_pq,
        output_dir=out_dir,
        plan=plan,
        target_total=24,
        test_repos_count=16,
        val_select_count=8,
        pass2_reannotation_count=8,
        seed=42,
    )
    p1_csv = Path(summary["pass1_csv"])
    key_json = Path(summary["sealed_key_json"])
    with p1_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert "annotator_id" in rows[0]

    # Case 1: Replicate audit failure (bijection docs->P0, bug->P1, batch timestamp, placeholder)
    bad_csv = tmp_path / "bad_pass1.csv"
    bijection = {"bug": "P1", "feature": "P3", "documentation": "P0", "question": "P2"}
    types_cycle = ["bug", "feature", "documentation", "question"]
    with bad_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for i, r in enumerate(rows):
            r = dict(r)
            t = types_cycle[i % 4]
            r["human_type"] = t
            r["human_priority"] = bijection[t]
            r["annotator_id"] = "primary_annotator"
            r["annotated_at_utc"] = "2026-12-17T14:30:00Z"
            w.writerow(r)

    bad_audit = validate_completed_gold_sheet(
        completed_csv=bad_csv, sealed_key_json=key_json, sheet_kind="pass1"
    )
    assert bad_audit["valid"] is False
    joined_failures = " | ".join(bad_audit["failures"])
    assert "deterministic type->priority" in joined_failures
    assert "Inverted priority scale" in joined_failures
    assert "batch-stamped" in joined_failures
    assert "placeholder annotator_id" in joined_failures
    assert "human_security_intent" in joined_failures

    # Case 2: Valid independent priorities, real annotator_id, staggered timestamps, auxiliary flags
    good_csv = tmp_path / "good_pass1.csv"
    prios_per_type = {
        "bug": ["P0", "P1", "P2", "P1", "P3", "P0"],
        "feature": ["P1", "P2", "P3", "P2", "P3", "P1"],
        "documentation": ["P2", "P3", "P2", "P3", "P2", "P3"],
        "question": ["P2", "P3", "P3", "P2", "P3", "P2"],
    }
    seen_t: dict[str, int] = {k: 0 for k in prios_per_type}
    with good_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for i, r in enumerate(rows):
            r = dict(r)
            t = types_cycle[i % 4]
            p = prios_per_type[t][seen_t[t] % 6]
            seen_t[t] += 1
            r["human_type"] = t
            r["human_priority"] = p
            r["human_security_intent"] = "true" if i == 0 else "false"
            r["human_missing_info"] = "true" if i % 5 == 0 else "false"
            r["annotator_id"] = "tkarmakar"
            r["annotator_notes"] = "Verified independently from description"
            r["annotated_at_utc"] = f"2026-12-18T10:{i:02d}:00Z"
            w.writerow(r)

    good_audit = evaluate_priority_against_cf5(
        pass1_completed_csv=good_csv, sealed_key_json=key_json
    )
    assert good_audit["priority_benchmark_valid"] is True
    assert good_audit["pass1_forensic_validation"]["failures"] == []
    assert good_audit["pass1_forensic_validation"]["earliest_eligible_pass2_utc"] is not None
