"""Unit & adversarial leakage tests for Stage E 2D orthogonal Protocol T1 splits."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from triage.clean.splits import (
    RepoSplitPlan,
    build_orthogonal_split_assignments,
    freeze_orthogonal_splits,
    load_collapsed_cluster_map,
    plan_repo_partitions,
    verify_split_integrity,
)
from triage.security.errors import ManifestIntegrityError

pytestmark = pytest.mark.unit


def _make_synthetic_corpus() -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    """Build a 10-repo multi-org 4-class corpus spanning historical + 60d windows."""
    repos_cfg = [
        ("org1/r1", False),
        ("org2/r2", False),
        ("org3/r3", False),
        ("org4/r4", False),
        ("org5/r5", False),
        ("org6/r6", False),
        ("org7/r7", False),
        ("org7/r7b", False),  # 2 repos in same org (org7) -> must stay in same split!
        ("prometheus/prometheus", True),  # train_only
        ("remix-run/react-router", True),  # train_only
    ]
    uids, repos, dts, labels, shas = [], [], [], [], []
    classes = ("bug", "feature", "documentation", "question")
    seq = 0
    for repo, _ in repos_cfg:
        # 12 historical + 4 trailing-60d issues per repo covering all 4 classes
        for i in range(12):
            seq += 1
            uids.append(f"{repo}#{i + 1}:I_{seq}")
            repos.append(repo)
            dts.append(datetime(2025, 11, 1 + i, tzinfo=UTC).isoformat())
            labels.append(classes[i % 4])
            shas.append(f"sha_hist_{seq}")
        for i in range(4):
            seq += 1
            uids.append(f"{repo}#{100 + i}:I_{seq}")
            repos.append(repo)
            dts.append(datetime(2026, 5, 1 + i, tzinfo=UTC).isoformat())
            labels.append(classes[i % 4])
            shas.append(f"sha_60d_{seq}")
    return uids, repos, dts, labels, shas


def test_orthogonal_splits_enforce_repo_org_temporal_cap_and_train_only() -> None:
    """Valid 2D orthogonal split satisfies all Blueprint + Protocol T1 + Stage A invariants."""
    uids, repos, dts, labels, shas = _make_synthetic_corpus()
    plan, split_uids, meta = build_orthogonal_split_assignments(
        record_uids=uids,
        repos=repos,
        created_at_utcs=dts,
        canonical_labels=labels,
        content_sha256s=shas,
        train_max_issues_per_repo=8,
        seed=42,
        val_cal_repo_count=2,
        val_select_repo_count=2,
        test_repo_count=2,
        max_repos_per_org=2,
        min_eval_class_count=2,
        min_temporal_class_count=2,
    )

    # TRAIN_ONLY repos strictly confined to train_repos (and excluded from test_temporal!)
    assert "prometheus/prometheus" in plan.train_repos
    assert "remix-run/react-router" in plan.train_repos
    assert meta["train_only_60d_rows_excluded_from_test_temporal"] == 8

    # Both org7 repos must be placed in the exact same split (zero org overlap!)
    assert plan.role_for_repo("org7/r7") == plan.role_for_repo("org7/r7b")

    audit = verify_split_integrity(
        plan=plan,
        split_uids=split_uids,
        record_uids=uids,
        repos=repos,
        created_at_utcs=dts,
        canonical_labels=labels,
        content_sha256s=shas,
        train_max_issues_per_repo=8,
    )
    assert audit["verified"] is True
    assert audit["max_train_repo_count"] == 8
    assert audit["max_repos_per_org_observed"] == 2


@pytest.mark.adversarial
def test_split_verifier_rejects_cluster_leak_temporal_leak_and_org_cap() -> None:
    """Adversarial leakage checks fail closed on cluster, temporal, future-drift, or org errors."""
    uids, repos, dts, labels, shas = _make_synthetic_corpus()
    plan, split_uids, _ = build_orthogonal_split_assignments(
        record_uids=uids,
        repos=repos,
        created_at_utcs=dts,
        canonical_labels=labels,
        content_sha256s=shas,
        train_max_issues_per_repo=8,
        seed=42,
        val_cal_repo_count=2,
        val_select_repo_count=2,
        test_repo_count=2,
        min_eval_class_count=2,
        min_temporal_class_count=2,
    )

    # 1. Cross-split semantic cluster leak MUST fail closed
    leaky_cluster = {
        split_uids["train_repos"][0]: "cluster_42",
        split_uids["test_repos"][0]: "cluster_42",
    }
    with pytest.raises(ManifestIntegrityError, match="Semantic cluster"):
        verify_split_integrity(
            plan=plan,
            split_uids=split_uids,
            record_uids=uids,
            repos=repos,
            created_at_utcs=dts,
            canonical_labels=labels,
            content_sha256s=shas,
            cluster_id_by_uid=leaky_cluster,
            train_max_issues_per_repo=8,
        )

    # 2. Future-drift timestamp (> 2026-06-03T23:59:59Z) MUST fail closed
    bad_dts = list(dts)
    bad_dts[0] = "2026-07-01T00:00:00+00:00"
    with pytest.raises(ManifestIntegrityError, match="future-drift"):
        build_orthogonal_split_assignments(
            record_uids=uids,
            repos=repos,
            created_at_utcs=bad_dts,
            canonical_labels=labels,
            content_sha256s=shas,
            plan=plan,
        )

    # 3. Org cap > 2 MUST fail closed in plan_repo_partitions
    too_many_same_org = {
        "sameorg/a": {"bug": 10},
        "sameorg/b": {"bug": 10},
        "sameorg/c": {"bug": 10},
        "o2/d": {"bug": 10},
        "o3/e": {"bug": 10},
    }
    with pytest.raises(ValueError, match="exceeding cap 2"):
        plan_repo_partitions(
            too_many_same_org,
            {},
            val_cal_repo_count=1,
            val_select_repo_count=1,
            test_repo_count=1,
            max_repos_per_org=2,
        )

    # 4. Leaking TRAIN_ONLY repo into test_repos MUST fail closed
    bad_plan = RepoSplitPlan(
        seed=42,
        train_repos=tuple(r for r in plan.train_repos if r != "prometheus/prometheus"),
        val_cal_repos=plan.val_cal_repos,
        val_select_repos=plan.val_select_repos,
        test_repos=(*plan.test_repos, "prometheus/prometheus"),
        train_only_repos=plan.train_only_repos,
        max_repos_per_org=2,
    )
    bad_splits = dict(split_uids)
    prom_uid = next(u for u, r in zip(uids, repos, strict=True) if r == "prometheus/prometheus")
    bad_splits["train_repos"] = [u for u in bad_splits["train_repos"] if u != prom_uid]
    bad_splits["test_repos"] = [*bad_splits["test_repos"], prom_uid]
    with pytest.raises(ManifestIntegrityError, match="TRAIN_ONLY"):
        verify_split_integrity(
            plan=bad_plan,
            split_uids=bad_splits,
            record_uids=uids,
            repos=repos,
            created_at_utcs=dts,
            canonical_labels=labels,
            content_sha256s=shas,
            train_max_issues_per_repo=8,
        )


@pytest.mark.adversarial
def test_collapsed_cluster_map_and_freeze_fail_closed_on_leaked_removed_uid(tmp_path: Path) -> None:
    """Chained cluster JSONL collapses cleanly and freeze_orthogonal_splits rejects leaked UIDs."""
    clusters_jsonl = tmp_path / "chained_clusters.jsonl"
    rows = [
        {
            "cluster_id": "org1/r1#1:I_1",
            "canonical_record_uid": "org1/r1#1:I_1",
            "removed_record_uid": "org1/r1#2:I_2",
        },
        {
            "cluster_id": "org1/r1#2:I_2",
            "canonical_record_uid": "org1/r1#2:I_2",
            "removed_record_uid": "org1/r1#3:I_3",
        },
    ]
    clusters_jsonl.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    cluster_map, removed_uids = load_collapsed_cluster_map(clusters_jsonl)
    # All three nodes must resolve to the SAME collapsed cluster root (no overwrite!)
    assert cluster_map["org1/r1#1:I_1"] == cluster_map["org1/r1#2:I_2"]
    assert cluster_map["org1/r1#2:I_2"] == cluster_map["org1/r1#3:I_3"]
    assert removed_uids == {"org1/r1#2:I_2", "org1/r1#3:I_3"}

    # If a `removed_record_uid` (`org1/r1#2:I_2`) is still present in the deduped Parquet,
    # `freeze_orthogonal_splits` MUST fail closed with ManifestIntegrityError.
    uids, repos, dts, labels, shas = _make_synthetic_corpus()
    bad_pq = tmp_path / "leaky_deduped.parquet"
    pq.write_table(
        pa.Table.from_pydict(
            {
                "record_uid": uids,
                "repo_full_name": repos,
                "created_at_utc": dts,
                "canonical_label": labels,
                "content_sha256": shas,
            }
        ),
        bad_pq,
    )
    with pytest.raises(ManifestIntegrityError, match="marked as removed"):
        freeze_orthogonal_splits(
            deduped_primary_parquet=bad_pq,
            output_frozen_json=tmp_path / "frozen.json",
            clusters_jsonl_path=clusters_jsonl,
            allow_write=False,
        )
