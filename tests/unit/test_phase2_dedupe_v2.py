"""Workstream 2C regression & adversarial test suite for star-bounded semantic deduplication.

Covers all 9 required regression areas:
1. 3,713-row CPython BPO mega-cluster transitive chain pattern.
2. TypeScript TSServer telemetry crash boilerplate cluster.
3. Argo CD HTML-comment template boilerplate cluster.
4. Previously identified Gold Set collateral removals (G-082, G-126, G-010, G-113).
5. Synthetic transitive chains (A-B > 0.95, B-C > 0.95, A-C < 0.95).
6. Exact permutation invariance & block-size invariance.
7. Hard canonical similarity > 0.95 enforcement (zero violations).
8. Conflicting canonical label flagging (never silently merged).
9. Legitimate distinct issues sharing common technical terminology or identifiers.
"""

from __future__ import annotations

import numpy as np
import pytest

from triage.dedupe.semantic_dedupe import find_near_duplicate_clusters_detailed

pytestmark = pytest.mark.unit


def _unit_arc_vectors(angles_rad: list[float], dim: int = 8) -> np.ndarray:
    """Create unit vectors on a 2D circle in R^dim with controllable pairwise cosines."""
    vecs = np.zeros((len(angles_rad), dim), dtype=np.float32)
    for i, theta in enumerate(angles_rad):
        vecs[i, 0] = np.cos(theta)
        vecs[i, 1] = np.sin(theta)
    return vecs


def test_synthetic_transitive_chain_blocked_strictly() -> None:
    """A-B > 0.95 and B-C > 0.95 with A-C < 0.95 MUST NOT pull C into A's cluster."""
    # Step angle = 0.25 rad -> cos(0.25)=0.9689 > 0.95; cos(0.50)=0.8776 < 0.95
    angles = [0.0, 0.25, 0.50, 0.75, 1.00]
    embs = _unit_arc_vectors(angles)
    assert float(np.dot(embs[0], embs[1])) > 0.95
    assert float(np.dot(embs[1], embs[2])) > 0.95
    assert float(np.dot(embs[0], embs[2])) < 0.95

    n = len(angles)
    kept, removed, _flagged, summary = find_near_duplicate_clusters_detailed(
        record_uids=[f"org/repo#{i}" for i in range(n)],
        repos=["org/repo"] * n,
        created_at_utcs=[f"2025-01-0{i + 1}T00:00:00+00:00" for i in range(n)],
        canonical_labels=["bug"] * n,
        partitions=["primary_historical"] * n,
        content_sha256s=[f"sha-{i}" for i in range(n)],
        texts_stripped=[f"memory crash on parser allocation case {i}" for i in range(n)],
        embeddings=embs,
        cosine_threshold=0.95,
        block_size=2,
    )

    # 0 is canonical; 1 merges into 0 (cos=0.9689); 2 cannot merge (0.8776) -> canonical;
    # 3 merges into 2 (cos=0.9689); 4 becomes canonical (cos to 0 is 0.54, to 2 is 0.8776).
    kept_uids = {f"org/repo#{i}" for i in kept}
    assert kept_uids == {"org/repo#0", "org/repo#2", "org/repo#4"}
    assert len(removed) == 2
    assert summary["canonical_similarity_stats"]["count_le_threshold"] == 0
    assert all(r.cosine_to_canonical > 0.95 for r in removed)


def test_cpython_3713_megacluster_chain_and_gold_set_g082_g126_preserved() -> None:
    """Regression for CPython#32593 mega-cluster & Gold Set G-082 / G-126 collateral removals."""
    # Recreate multi-branch 384-D geometry observed in audit:
    # root (#32593 doc) -> branch A bridge (#40000, cos=0.96) -> G-082 (cos_to_root=0.9046)
    # root (#32593 doc) -> branch B bridge (#40001, cos=0.96) -> G-126 (cos_to_root=0.8794)
    # root (#32593 doc) -> branch C bridge (#40002, cos=0.96) -> #84151 bug (cos_to_root=0.7799)
    root = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    b_a = np.array([0.96, np.sqrt(1.0 - 0.96**2), 0.0, 0.0], dtype=np.float32)
    g082 = np.array([0.9046, np.sqrt(1.0 - 0.9046**2), 0.0, 0.0], dtype=np.float32)
    b_b = np.array([0.96, 0.0, np.sqrt(1.0 - 0.96**2), 0.0], dtype=np.float32)
    g126 = np.array([0.8794, 0.0, np.sqrt(1.0 - 0.8794**2), 0.0], dtype=np.float32)
    b_c = np.array([0.96, 0.0, 0.0, np.sqrt(1.0 - 0.96**2)], dtype=np.float32)
    bug84151 = np.array([0.7799, 0.0, 0.0, np.sqrt(1.0 - 0.7799**2)], dtype=np.float32)
    embs = np.vstack([root, b_a, g082, b_b, g126, b_c, bug84151])
    assert float(np.dot(b_a, g082)) > 0.95 and float(np.dot(root, g082)) < 0.95
    assert float(np.dot(b_b, g126)) > 0.95 and float(np.dot(root, g126)) < 0.95
    assert float(np.dot(root, bug84151)) < 0.95

    uids = [
        "python/cpython#32593",
        "python/cpython#40000",
        "python/cpython#47011_G082",
        "python/cpython#40001",
        "python/cpython#38399_G126",
        "python/cpython#40002",
        "python/cpython#84151",
    ]
    labels = [
        "documentation",
        "documentation",
        "documentation",
        "documentation",
        "documentation",
        "documentation",
        "bug",
    ]
    texts = [
        "correcting documentation for in and not in operators",
        "documentation typo in operator precedence table",
        "Language Reference: obsolete 2.x notes need removal",
        "documentation typo in standard library overview",
        "rexec module is not listed as dead in library documentation",
        "documentation typo in datetime module note",
        "Combined behavior of datetime.timestamp and datetime.utcnow on non-UTC machines",
    ]

    kept, removed, _flagged, summary = find_near_duplicate_clusters_detailed(
        record_uids=uids,
        repos=["python/cpython"] * 7,
        created_at_utcs=[
            "2000-07-10T00:00:00+00:00",
            "2004-01-01T00:00:00+00:00",
            "2008-01-01T00:00:00+00:00",
            "2004-06-01T00:00:00+00:00",
            "2009-01-01T00:00:00+00:00",
            "2005-01-01T00:00:00+00:00",
            "2020-03-15T00:00:00+00:00",
        ],
        canonical_labels=labels,
        partitions=["primary_historical"] * 7,
        content_sha256s=[f"cp-{i}" for i in range(7)],
        texts_stripped=texts,
        embeddings=embs,
        cosine_threshold=0.95,
    )

    kept_uids = {uids[i] for i in kept}
    assert "python/cpython#47011_G082" in kept_uids
    assert "python/cpython#38399_G126" in kept_uids
    assert "python/cpython#84151" in kept_uids
    assert summary["removed_with_label_conflict"] == 0
    assert summary["canonical_similarity_stats"]["count_le_threshold"] == 0
    assert all(r.cosine_to_canonical > 0.95 for r in removed)


def test_typescript_telemetry_boilerplate_distinct_crashes_flagged_not_merged() -> None:
    """Regression for TypeScript#21787 252-issue telemetry crash boilerplate cluster."""
    v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([0.975, np.sqrt(1.0 - 0.975**2), 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.972, -np.sqrt(1.0 - 0.972**2), 0.0, 0.0], dtype=np.float32)
    embs = np.vstack([v0, v1, v2])

    texts = [
        "Error: No Project in Object.ThrowNoProject during getApplicableRefactors\n\n"
        "This issue comes from crash dumps in telemetry. "
        "Stack in getApplicableRefactors refactors.ts.",
        "Error in rehydrateCachedInfo during completionInfo\n\n"
        "This issue comes from crash dumps in telemetry. "
        "Stack in rehydrateCachedInfo completions.ts.",
        "Error in close during encodedSemanticClassifications-full\n\n"
        "This issue comes from crash dumps in telemetry. Stack in semanticClassifications.ts.",
    ]

    kept, removed, flagged, summary = find_near_duplicate_clusters_detailed(
        record_uids=["ts#1", "ts#2", "ts#3"],
        repos=["microsoft/TypeScript"] * 3,
        created_at_utcs=[
            "2021-01-01T00:00:00+00:00",
            "2021-02-01T00:00:00+00:00",
            "2021-03-01T00:00:00+00:00",
        ],
        canonical_labels=["bug"] * 3,
        partitions=["primary_historical"] * 3,
        content_sha256s=["ts1", "ts2", "ts3"],
        texts_stripped=texts,
        embeddings=embs,
        cosine_threshold=0.95,
    )

    assert len(kept) == 3
    assert len(removed) == 0
    assert len(flagged) >= 2
    assert summary["flagged_by_reason"]["repetitive_telemetry_or_boilerplate_divergence"] >= 2


def test_argocd_materially_different_descriptions_flagged_not_merged() -> None:
    """Regression for Argo CD template cluster merging distinct bugs with similar short titles."""
    v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([0.962, np.sqrt(1.0 - 0.962**2), 0.0, 0.0], dtype=np.float32)
    embs = np.vstack([v0, v1])

    texts = [
        "Argocd sync failure\n\n"
        "Controller panics when reconciling helm chart hooks with custom CRD finalizers during "
        "automated prune waves on multi-cluster namespace deployments with tls certs enabled.",
        "Argocd sync failure\n\n"
        "Repository server exhausts memory cloning large monorepo git submodules over ssh "
        "when redis cache eviction throttles concurrent manifest generation workers.",
    ]

    kept, removed, flagged, summary = find_near_duplicate_clusters_detailed(
        record_uids=["argo#1", "argo#2"],
        repos=["argoproj/argo-cd", "argoproj/argo-cd"],
        created_at_utcs=["2024-01-01T00:00:00+00:00", "2024-02-01T00:00:00+00:00"],
        canonical_labels=["bug", "bug"],
        partitions=["primary_historical", "primary_historical"],
        content_sha256s=["a1", "a2"],
        texts_stripped=texts,
        embeddings=embs,
        cosine_threshold=0.95,
    )

    assert len(kept) == 2
    assert len(removed) == 0
    assert len(flagged) == 1
    assert summary["flagged_by_reason"]["materially_different_body_description"] == 1


def test_distinct_technical_identifiers_and_shared_terminology_preserved() -> None:
    """Legitimate distinct issues sharing terminology/templates (e.g. Optuna/CPython) are kept."""
    v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([0.960, np.sqrt(1.0 - 0.960**2), 0.0, 0.0], dtype=np.float32)
    embs = np.vstack([v0, v1])

    texts = [
        "Support constraint in `plot_parallel_coordinate`\n\n"
        "Make plot_parallel_coordinate support optimization with constraints from trial attrs.",
        "Support constraint in `plot_rank`\n\n"
        "Make plot_rank support optimization with constraints from trial attrs.",
    ]

    kept, removed, flagged, summary = find_near_duplicate_clusters_detailed(
        record_uids=["optuna#4831", "optuna#4832"],
        repos=["optuna/optuna", "optuna/optuna"],
        created_at_utcs=["2024-01-01T00:00:00+00:00", "2024-01-02T00:00:00+00:00"],
        canonical_labels=["feature", "feature"],
        partitions=["primary_historical", "primary_historical"],
        content_sha256s=["o1", "o2"],
        texts_stripped=texts,
        embeddings=embs,
        cosine_threshold=0.95,
    )

    assert len(kept) == 2
    assert len(removed) == 0
    assert len(flagged) == 1
    assert summary["flagged_by_reason"]["distinct_technical_identifiers"] == 1


def test_conflicting_labels_flagged_never_silently_merged_including_gold_g010_g113() -> None:
    """Conflicting canonical classes (exact or semantic cosine=0.998) are flagged, not merged."""
    v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([0.998, np.sqrt(1.0 - 0.998**2), 0.0, 0.0], dtype=np.float32)
    embs = np.vstack([v0, v1, v0])

    kept, removed, flagged, summary = find_near_duplicate_clusters_detailed(
        record_uids=["etcd#14467", "etcd#14518_G010", "etcd#14519_exact"],
        repos=["etcd-io/etcd"] * 3,
        created_at_utcs=[
            "2023-01-01T00:00:00+00:00",
            "2023-01-10T00:00:00+00:00",
            "2023-01-15T00:00:00+00:00",
        ],
        canonical_labels=["feature", "question", "bug"],
        partitions=["primary_historical"] * 3,
        content_sha256s=["e1", "e2", "e1"],
        texts_stripped=[
            "How does etcd query auto-compaction-retention configuration value?",
            "How does etcd query auto-compaction-retention configuration value?",
            "How does etcd query auto-compaction-retention configuration value?",
        ],
        embeddings=embs,
        cosine_threshold=0.95,
    )

    assert len(kept) == 3
    assert len(removed) == 0
    assert summary["removed_with_label_conflict"] == 0
    assert summary["flagged_by_reason"]["conflicting_canonical_label"] >= 2
    assert any(f.candidate_record_uid == "etcd#14518_G010" for f in flagged)


def test_permutation_invariance_and_block_size_invariance() -> None:
    """Results MUST be bit-for-bit identical across arbitrary input permutations and block sizes."""
    rng = np.random.default_rng(2026)
    base_clusters = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    ]
    vecs, uids, repos, times, labels, parts, shas, texts = [], [], [], [], [], [], [], []
    idx = 0
    for c_i, root in enumerate(base_clusters):
        for m_i in range(6):
            noise = rng.normal(0.0, 0.04 if m_i < 4 else 0.35, size=4).astype(np.float32)
            v = root + noise
            v = v / np.linalg.norm(v)
            vecs.append(v)
            uids.append(f"org/r{c_i}#{idx}")
            repos.append(f"org/r{c_i}")
            times.append(f"2025-01-{idx + 1:02d}T00:00:00+00:00")
            labels.append("bug" if m_i != 3 else "question")
            parts.append("primary_historical")
            shas.append(f"sha-{idx}")
            texts.append(f"crash in worker pool queue processing cluster {c_i}")
            idx += 1
    emb_arr = np.vstack(vecs)

    def _run(
        perm: list[int], blk: int
    ) -> tuple[set[str], list[tuple[str, str]], list[tuple[str, str, str]]]:
        k, rem, flg, _ = find_near_duplicate_clusters_detailed(
            record_uids=[uids[p] for p in perm],
            repos=[repos[p] for p in perm],
            created_at_utcs=[times[p] for p in perm],
            canonical_labels=[labels[p] for p in perm],
            partitions=[parts[p] for p in perm],
            content_sha256s=[shas[p] for p in perm],
            texts_stripped=[texts[p] for p in perm],
            embeddings=emb_arr[perm],
            cosine_threshold=0.95,
            block_size=blk,
        )
        return (
            {uids[perm[i]] for i in k},
            sorted((r.canonical_record_uid, r.removed_record_uid) for r in rem),
            sorted((f.flag_reason, f.canonical_record_uid, f.candidate_record_uid) for f in flg),
        )

    base = _run(list(range(len(uids))), blk=64)
    for seed, blk in [(1, 1), (2, 2), (3, 5), (4, 16), (5, 3)]:
        perm = np.random.default_rng(seed).permutation(len(uids)).tolist()
        assert _run(perm, blk=blk) == base


def test_exact_to_semantic_two_hop_chain_collapses_to_grand_canonical_and_preserves_partition() -> (
    None
):
    """Regression for the 9-record Stage D bug: Pass-1 exact -> Pass-2 semantic two-hop chains.

    When `child1` (exact text_stripped) and `child2` (exact content_sha256) match `mid` in Pass 1,
    and `mid` subsequently merges semantically into `grand` in Pass 2 (`cos=0.97 > 0.95`), all
    three MUST collapse under `grand` so `mid` is NEVER emitted in both `kept` and `removed`.
    """
    grand_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    mid_vec = np.array([0.97, np.sqrt(1.0 - 0.97**2), 0.0, 0.0], dtype=np.float32)
    other_vec = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    # Exact duplicates of `mid` share identical `text_stripped` -> identical embeddings
    embs = np.vstack([grand_vec, mid_vec, mid_vec, mid_vec, other_vec])

    uids = [
        "python/cpython#36384",  # grand canonical
        "python/cpython#36385",  # mid (Pass-1 root for #36398/#36399, Pass-2 semantic into #36384)
        "python/cpython#36398",  # child1: exact text_stripped duplicate of #36385
        "python/cpython#36399",  # child2: exact content_sha256 duplicate of #36385
        "python/cpython#99999",  # unrelated singleton
    ]
    repos = ["python/cpython"] * 5
    times = [
        "2002-04-04T22:25:52+00:00",
        "2002-04-04T22:26:45+00:00",
        "2002-04-08T20:35:24+00:00",
        "2002-04-09T10:00:00+00:00",
        "2020-01-01T00:00:00+00:00",
    ]
    labels = ["documentation", "documentation", "documentation", "documentation", "bug"]
    parts = ["primary_historical"] * 5
    shas = ["sha-grand", "sha-mid", "sha-child1-diff-raw", "sha-mid", "sha-other"]
    texts = [
        "build info documentation from tex sources",
        "build info docs from tex sources",
        "build info docs from tex sources",
        "build info docs from tex sources",
        "unrelated asyncio socket error on android",
    ]

    for perm in ([0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 0, 4, 1, 3]):
        kept, removed, _flagged, summary = find_near_duplicate_clusters_detailed(
            record_uids=[uids[p] for p in perm],
            repos=[repos[p] for p in perm],
            created_at_utcs=[times[p] for p in perm],
            canonical_labels=[labels[p] for p in perm],
            partitions=[parts[p] for p in perm],
            content_sha256s=[shas[p] for p in perm],
            texts_stripped=[texts[p] for p in perm],
            embeddings=embs[perm],
            cosine_threshold=0.95,
            block_size=2,
        )
        kept_uids = {uids[perm[i]] for i in kept}
        removed_uids = {r.removed_record_uid for r in removed}

        # Exact partition invariants: input == kept + removed, zero overlap, full coverage
        assert summary["input_count"] == 5
        assert summary["kept_count"] == 2
        assert summary["removed_count"] == 3
        assert summary["kept_count"] + summary["removed_count"] == summary["input_count"]
        assert kept_uids == {"python/cpython#36384", "python/cpython#99999"}
        assert removed_uids == {
            "python/cpython#36385",
            "python/cpython#36398",
            "python/cpython#36399",
        }
        assert kept_uids.isdisjoint(removed_uids)
        assert kept_uids | removed_uids == set(uids)

        # Every removed record points to `grand` with cluster_size == 4 and cosine > 0.95
        by_rem = {r.removed_record_uid: r for r in removed}
        assert all(r.canonical_record_uid == "python/cpython#36384" for r in removed)
        assert all(r.cluster_size == 4 for r in removed)
        assert by_rem["python/cpython#36385"].match_type == "semantic_cosine"
        assert by_rem["python/cpython#36398"].match_type == "exact_collapsed_to_semantic_canonical"
        assert by_rem["python/cpython#36399"].match_type == "exact_collapsed_to_semantic_canonical"
        assert all(r.cosine_to_canonical == pytest.approx(0.97, abs=1e-4) for r in removed)
        assert summary["canonical_similarity_stats"]["count_le_threshold"] == 0
        assert summary["non_singleton_clusters"] == 1
        assert summary["max_cluster_size"] == 4


def test_two_hop_cluster_size_accounting_updates_large_cluster_guard() -> None:
    """Pass-2 merge must add `cluster_sizes[cand_s]` (not +1) so borderline cap sees true size."""
    grand = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Borderline semantic cosine (0.97 < 0.985 ceiling)
    mid = np.array([0.97, np.sqrt(1.0 - 0.97**2), 0.0, 0.0], dtype=np.float32)
    late = np.array([0.97, -np.sqrt(1.0 - 0.97**2), 0.0, 0.0], dtype=np.float32)
    # 1 grand + 1 mid + 3 exact duplicates of mid (= 5 total) + 1 late borderline candidate
    embs = np.vstack([grand, mid, mid, mid, mid, late])
    uids = [f"org/r#{i}" for i in range(6)]
    texts = [
        "crash on worker queue allocation failure",
        "crash on worker queue allocation error",
        "crash on worker queue allocation error",
        "crash on worker queue allocation error",
        "crash on worker queue allocation error",
        "crash on worker queue allocation bug",
    ]
    kept, removed, flagged, summary = find_near_duplicate_clusters_detailed(
        record_uids=uids,
        repos=["org/r"] * 6,
        created_at_utcs=[f"2025-01-0{i + 1}T00:00:00+00:00" for i in range(6)],
        canonical_labels=["bug"] * 6,
        partitions=["primary_historical"] * 6,
        content_sha256s=[f"sha-{i}" for i in range(6)],
        texts_stripped=texts,
        embeddings=embs,
        cosine_threshold=0.95,
        suspicious_cluster_size=5,
        cap_borderline_large_clusters=True,
    )
    # After `mid` (+ its 3 exact duplicates) merges into `grand`, cluster size is 5 == cap.
    # Therefore `late` (cos=0.97 < 0.985) MUST be flagged by `suspicious_large_cluster_cap`!
    assert {uids[i] for i in kept} == {"org/r#0", "org/r#5"}
    assert len(removed) == 4
    assert summary["kept_count"] + summary["removed_count"] == 6
    assert any(
        f.candidate_record_uid == "org/r#5" and f.flag_reason == "suspicious_large_cluster_cap"
        for f in flagged
    )


@pytest.mark.adversarial
def test_two_hop_fail_closed_when_collapsed_child_violates_canonical_cosine() -> None:
    """Adversarial: inconsistent embedding on a collapsed exact child MUST fail closed."""
    grand = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    mid = np.array([0.97, np.sqrt(1.0 - 0.97**2), 0.0, 0.0], dtype=np.float32)
    # Adversarially supply an orthogonal vector for `child` despite matching `mid`'s text_stripped
    bad_child = np.array([0.80, np.sqrt(1.0 - 0.80**2), 0.0, 0.0], dtype=np.float32)
    embs = np.vstack([grand, mid, bad_child])

    with pytest.raises(RuntimeError, match="Canonical similarity invariant violated"):
        find_near_duplicate_clusters_detailed(
            record_uids=["org/r#1", "org/r#2", "org/r#3"],
            repos=["org/r"] * 3,
            created_at_utcs=[
                "2025-01-01T00:00:00+00:00",
                "2025-01-02T00:00:00+00:00",
                "2025-01-03T00:00:00+00:00",
            ],
            canonical_labels=["bug"] * 3,
            partitions=["primary_historical"] * 3,
            content_sha256s=["s1", "s2", "s3"],
            texts_stripped=[
                "crash on parser allocation failure",
                "crash on parser allocation error",
                "crash on parser allocation error",
            ],
            embeddings=embs,
            cosine_threshold=0.95,
        )
