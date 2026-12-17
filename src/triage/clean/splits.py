"""Stage E — 2D Orthogonal Protocol T1 Split Generator & Leakage Verifier.

Implements Blueprint v4.0 §6 Step 2 #7 + Protocol T1 (`docs/TEMPORAL_PROTOCOL_T1.md`):
- Organization-disjoint & repository-disjoint partitioning into:
  `train_repos` (~65%, capped at <=500 historical issues/repo, stratified by class),
  `val_cal` (~10% historical),
  `val_select` (~10% historical),
  `test_repos` (~15% unseen repos, all primary dates <= T_end_primary),
  `test_temporal` (Dev_Repos excluding TRAIN_ONLY_REPOS, T_split <= created_at <= T_end_primary).
- Enforces org cap (<= 2 repos/org), Stage A `TRAIN_ONLY_REPOS` confinement,
  all-4-class coverage in every split, zero future-drift leakage, exact hash &
  semantic-cluster isolation across splits, and deterministic SHA-256 provenance.

NOTE: `freeze_orthogonal_splits()` NEVER writes `data/splits/frozen_splits.json`
unless `allow_write=True` is passed explicitly after pre-split semantic deduplication.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from triage import CANONICAL_CLASSES
from triage.collect.graphql_collector import (
    PROTOCOL_T1_END_PRIMARY_UTC,
    PROTOCOL_T1_SPLIT_PRIMARY_UTC,
)
from triage.collect.hygiene import TRAIN_ONLY_REPOS
from triage.collect.s1_open_github import FORBIDDEN_POST_CREATION_COLUMNS
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import compute_file_sha256

SPLIT_NAMES: tuple[str, ...] = (
    "train_repos",
    "val_cal",
    "val_select",
    "test_repos",
    "test_temporal",
)


@dataclass(frozen=True)
class RepoSplitPlan:
    """Deterministic repository-to-split assignment across the locked roster."""

    seed: int
    train_repos: tuple[str, ...]
    val_cal_repos: tuple[str, ...]
    val_select_repos: tuple[str, ...]
    test_repos: tuple[str, ...]
    train_only_repos: tuple[str, ...]
    max_repos_per_org: int

    @property
    def dev_repos(self) -> tuple[str, ...]:
        return tuple(sorted((*self.train_repos, *self.val_cal_repos, *self.val_select_repos)))

    def role_for_repo(self, repo_full_name: str) -> str:
        if repo_full_name in self.train_repos:
            return "train_repos"
        if repo_full_name in self.val_cal_repos:
            return "val_cal"
        if repo_full_name in self.val_select_repos:
            return "val_select"
        if repo_full_name in self.test_repos:
            return "test_repos"
        raise KeyError(f"Repository '{repo_full_name}' not assigned in RepoSplitPlan.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "train_repos": list(self.train_repos),
            "val_cal_repos": list(self.val_cal_repos),
            "val_select_repos": list(self.val_select_repos),
            "test_repos": list(self.test_repos),
            "train_only_repos": list(self.train_only_repos),
            "max_repos_per_org": self.max_repos_per_org,
        }


def _repo_org(repo_full_name: str) -> str:
    return repo_full_name.split("/", 1)[0].strip().lower()


def _parse_utc(ts_str: str) -> datetime:
    text = ts_str.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def plan_repo_partitions(
    repo_hist_classes: Mapping[str, Mapping[str, int]],
    repo_60d_classes: Mapping[str, Mapping[str, int]],
    *,
    train_only_repos: frozenset[str] = TRAIN_ONLY_REPOS,
    seed: int = 42,
    val_cal_repo_count: int = 4,
    val_select_repo_count: int = 4,
    test_repo_count: int = 6,
    max_repos_per_org: int = 2,
    min_eval_class_count: int = 50,
    min_temporal_class_count: int = 40,
    search_trials: int = 4000,
) -> RepoSplitPlan:
    """Deterministically search org-grouped repo partitions maximizing 4-class split balance.

    Hard invariants:
    - Every organization has `<= max_repos_per_org` repositories globally.
    - Organizations are assigned as atomic groups (zero org overlap across splits).
    - `train_only_repos` are strictly locked to `train_repos`.
    - Every split (`train_repos`, `val_cal`, `val_select`, `test_repos`, `test_temporal`)
      satisfies 4-class coverage constraints.
    """
    all_repos = sorted(set(repo_hist_classes.keys()) | set(repo_60d_classes.keys()))
    if len(all_repos) < val_cal_repo_count + val_select_repo_count + test_repo_count + 1:
        raise ValueError(
            f"Not enough repositories ({len(all_repos)}) to allocate "
            f"val_cal={val_cal_repo_count}, val_select={val_select_repo_count}, "
            f"test={test_repo_count}, plus >=1 train_repo."
        )

    org_to_repos: dict[str, list[str]] = defaultdict(list)
    for r in all_repos:
        org_to_repos[_repo_org(r)].append(r)
    for org, rlist in org_to_repos.items():
        if len(rlist) > max_repos_per_org:
            raise ValueError(
                f"Organization '{org}' has {len(rlist)} repos exceeding cap {max_repos_per_org}."
            )

    locked_train_orgs = {_repo_org(r) for r in all_repos if r in train_only_repos}
    free_orgs = sorted(org for org in org_to_repos if org not in locked_train_orgs)
    locked_train_repos = sorted(r for org in locked_train_orgs for r in org_to_repos[org])

    def _sum_classes(
        repos_seq: Sequence[str], src: Mapping[str, Mapping[str, int]]
    ) -> dict[str, int]:
        return {c: sum(int(src.get(r, {}).get(c, 0)) for r in repos_seq) for c in CANONICAL_CLASSES}

    def _sum_both(repos_seq: Sequence[str]) -> dict[str, int]:
        return {
            c: sum(
                int(repo_hist_classes.get(r, {}).get(c, 0))
                + int(repo_60d_classes.get(r, {}).get(c, 0))
                for r in repos_seq
            )
            for c in CANONICAL_CLASSES
        }

    rng = np.random.default_rng(seed)
    best_score: tuple[int, float] | None = None
    best_assignment: tuple[list[str], list[str], list[str], list[str]] | None = None

    for _ in range(search_trials):
        perm = [free_orgs[i] for i in rng.permutation(len(free_orgs)).tolist()]

        test_r: list[str] = []
        val_sel_r: list[str] = []
        val_cal_r: list[str] = []
        train_r: list[str] = list(locked_train_repos)

        for org in perm:
            grp = org_to_repos[org]
            if len(test_r) + len(grp) <= test_repo_count:
                test_r.extend(grp)
            elif len(val_sel_r) + len(grp) <= val_select_repo_count:
                val_sel_r.extend(grp)
            elif len(val_cal_r) + len(grp) <= val_cal_repo_count:
                val_cal_r.extend(grp)
            else:
                train_r.extend(grp)

        if (
            len(test_r) != test_repo_count
            or len(val_sel_r) != val_select_repo_count
            or len(val_cal_r) != val_cal_repo_count
        ):
            continue

        tr_c = _sum_classes(train_r, repo_hist_classes)
        vc_c = _sum_classes(val_cal_r, repo_hist_classes)
        vs_c = _sum_classes(val_sel_r, repo_hist_classes)
        te_c = _sum_both(test_r)
        dev_non_train_only = [
            r for r in (*train_r, *val_cal_r, *val_sel_r) if r not in train_only_repos
        ]
        tp_c = _sum_classes(dev_non_train_only, repo_60d_classes)

        min_tr = min(tr_c.values())
        min_vc = min(vc_c.values())
        min_vs = min(vs_c.values())
        min_te = min(te_c.values())
        min_tp = min(tp_c.values())

        # Hard feasibility tier: 1 if all 5 splits satisfy minimums, else 0
        feasible = int(
            min_tr >= min_eval_class_count
            and min_vc >= min_eval_class_count
            and min_vs >= min_eval_class_count
            and min_te >= min_eval_class_count
            and min_tp >= min_temporal_class_count
        )

        # Prefer balanced minimum-class floors across all 5 splits without letting one giant repo
        # starve another evaluation split
        balanced_floor = (
            min(min_te, 400) * 1.5
            + min(min_vs, 350) * 1.3
            + min(min_vc, 350) * 1.3
            + min(min_tp, 120) * 2.0
            + min(min_tr, 1000) * 0.5
        )
        score = (feasible, balanced_floor)
        if best_score is None or score > best_score:
            best_score = score
            best_assignment = (
                sorted(train_r),
                sorted(val_cal_r),
                sorted(val_sel_r),
                sorted(test_r),
            )

    if best_assignment is None:
        raise RuntimeError("Failed to find any valid org-disjoint repository partition.")

    tr_final, vc_final, vs_final, te_final = best_assignment
    return RepoSplitPlan(
        seed=seed,
        train_repos=tuple(tr_final),
        val_cal_repos=tuple(vc_final),
        val_select_repos=tuple(vs_final),
        test_repos=tuple(te_final),
        train_only_repos=tuple(sorted(r for r in train_only_repos if r in all_repos)),
        max_repos_per_org=max_repos_per_org,
    )


def _stratified_cap_indices(
    indices: list[int],
    labels: Sequence[str],
    *,
    cap: int,
    seed: int,
) -> list[int]:
    """Deterministically cap a single repo's train indices at `<= cap`, stratified by class."""
    if len(indices) <= cap:
        return sorted(indices)

    by_cls: dict[str, list[int]] = defaultdict(list)
    for idx in sorted(indices):
        by_cls[labels[idx]].append(idx)

    rng = np.random.default_rng(seed)
    total = len(indices)
    # Allocate proportional quotas while guaranteeing >=1 for every present class
    quotas: dict[str, int] = {}
    for cls_name in sorted(by_cls.keys()):
        raw_q = int(round(cap * len(by_cls[cls_name]) / total))
        quotas[cls_name] = max(1, min(len(by_cls[cls_name]), raw_q))

    # Adjust rounding drift deterministically
    while sum(quotas.values()) > cap:
        largest = max((c for c in quotas if quotas[c] > 1), key=lambda c: (quotas[c], c))
        quotas[largest] -= 1
    while sum(quotas.values()) < cap:
        growable = [c for c in sorted(quotas.keys()) if quotas[c] < len(by_cls[c])]
        if not growable:
            break
        best_c = max(growable, key=lambda c: (len(by_cls[c]) - quotas[c], c))
        quotas[best_c] += 1

    chosen: list[int] = []
    for cls_name in sorted(by_cls.keys()):
        pool = list(by_cls[cls_name])
        perm = rng.permutation(len(pool)).tolist()
        chosen.extend(pool[i] for i in perm[: quotas[cls_name]])
    return sorted(chosen)


def build_orthogonal_split_assignments(
    *,
    record_uids: Sequence[str],
    repos: Sequence[str],
    created_at_utcs: Sequence[str],
    canonical_labels: Sequence[str],
    content_sha256s: Sequence[str],
    plan: RepoSplitPlan | None = None,
    train_only_repos: frozenset[str] = TRAIN_ONLY_REPOS,
    t_split_primary_utc: datetime = PROTOCOL_T1_SPLIT_PRIMARY_UTC,
    t_end_primary_utc: datetime = PROTOCOL_T1_END_PRIMARY_UTC,
    train_max_issues_per_repo: int = 500,
    seed: int = 42,
    val_cal_repo_count: int = 4,
    val_select_repo_count: int = 4,
    test_repo_count: int = 6,
    max_repos_per_org: int = 2,
    min_eval_class_count: int = 50,
    min_temporal_class_count: int = 40,
) -> tuple[RepoSplitPlan, dict[str, list[str]], dict[str, Any]]:
    """Assign primary deduplicated issue `record_uid`s to 2D orthogonal Protocol T1 splits."""
    n = len(record_uids)
    parsed_dts = [_parse_utc(ts) for ts in created_at_utcs]

    for idx, dt in enumerate(parsed_dts):
        if dt > t_end_primary_utc:
            raise ManifestIntegrityError(
                f"Post-horizon future-drift record '{record_uids[idx]}' ({created_at_utcs[idx]}) "
                f"exceeds Protocol T1 end boundary {t_end_primary_utc.isoformat()}."
            )

    repo_hist_cls: dict[str, Counter[str]] = defaultdict(Counter)
    repo_60d_cls: dict[str, Counter[str]] = defaultdict(Counter)
    for idx in range(n):
        if parsed_dts[idx] < t_split_primary_utc:
            repo_hist_cls[repos[idx]][canonical_labels[idx]] += 1
        else:
            repo_60d_cls[repos[idx]][canonical_labels[idx]] += 1

    active_plan = plan or plan_repo_partitions(
        repo_hist_cls,
        repo_60d_cls,
        train_only_repos=train_only_repos,
        seed=seed,
        val_cal_repo_count=val_cal_repo_count,
        val_select_repo_count=val_select_repo_count,
        test_repo_count=test_repo_count,
        max_repos_per_org=max_repos_per_org,
        min_eval_class_count=min_eval_class_count,
        min_temporal_class_count=min_temporal_class_count,
    )

    train_candidates_by_repo: dict[str, list[int]] = defaultdict(list)
    split_indices: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    excluded_train_only_60d = 0

    for idx in range(n):
        repo = repos[idx]
        dt = parsed_dts[idx]
        role = active_plan.role_for_repo(repo)
        if role == "test_repos":
            split_indices["test_repos"].append(idx)
        elif dt >= t_split_primary_utc:
            if repo in train_only_repos:
                excluded_train_only_60d += 1
                continue
            split_indices["test_temporal"].append(idx)
        elif role == "train_repos":
            train_candidates_by_repo[repo].append(idx)
        elif role == "val_cal":
            split_indices["val_cal"].append(idx)
        elif role == "val_select":
            split_indices["val_select"].append(idx)

    # Apply deterministic stratified per-repo cap (`<= 500/repo`) strictly on `train_repos`
    capped_dropped_train = 0
    for repo in sorted(train_candidates_by_repo.keys()):
        raw_idxs = train_candidates_by_repo[repo]
        repo_seed = seed + int(hashlib.sha256(repo.encode("utf-8")).hexdigest()[:8], 16)
        kept = _stratified_cap_indices(
            raw_idxs,
            canonical_labels,
            cap=train_max_issues_per_repo,
            seed=repo_seed,
        )
        capped_dropped_train += len(raw_idxs) - len(kept)
        split_indices["train_repos"].extend(kept)

    split_uids: dict[str, list[str]] = {
        name: [record_uids[i] for i in sorted(idxs)] for name, idxs in split_indices.items()
    }

    split_stats: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        idxs = split_indices[name]
        cls_cnt = Counter(canonical_labels[i] for i in idxs)
        repo_cnt = Counter(repos[i] for i in idxs)
        split_stats[name] = {
            "count": len(idxs),
            "repo_count": len(repo_cnt),
            "classes": {c: cls_cnt[c] for c in CANONICAL_CLASSES},
            "repos": dict(sorted(repo_cnt.items())),
        }

    meta = {
        "t_split_primary_utc": t_split_primary_utc.isoformat(),
        "t_end_primary_utc": t_end_primary_utc.isoformat(),
        "train_max_issues_per_repo": train_max_issues_per_repo,
        "train_rows_excluded_by_500_cap": capped_dropped_train,
        "train_only_60d_rows_excluded_from_test_temporal": excluded_train_only_60d,
        "split_stats": split_stats,
    }
    return active_plan, split_uids, meta


def verify_split_integrity(
    *,
    plan: RepoSplitPlan,
    split_uids: Mapping[str, Sequence[str]],
    record_uids: Sequence[str],
    repos: Sequence[str],
    created_at_utcs: Sequence[str],
    canonical_labels: Sequence[str],
    content_sha256s: Sequence[str],
    cluster_id_by_uid: Mapping[str, str] | None = None,
    train_only_repos: frozenset[str] = TRAIN_ONLY_REPOS,
    t_split_primary_utc: datetime = PROTOCOL_T1_SPLIT_PRIMARY_UTC,
    t_end_primary_utc: datetime = PROTOCOL_T1_END_PRIMARY_UTC,
    train_max_issues_per_repo: int = 500,
    max_repos_per_org: int = 2,
    require_all_four_classes: bool = True,
) -> dict[str, Any]:
    """Fail-closed leakage and structural audit across all 5 orthogonal splits."""
    uid_to_idx = {uid: i for i, uid in enumerate(record_uids)}
    violations: list[str] = []

    # 1. Repo-disjointness & org-disjointness across {train_repos, val_cal, val_select, test_repos}
    repo_groups = {
        "train_repos": set(plan.train_repos),
        "val_cal": set(plan.val_cal_repos),
        "val_select": set(plan.val_select_repos),
        "test_repos": set(plan.test_repos),
    }
    group_names = list(repo_groups.keys())
    for i in range(len(group_names)):
        for j in range(i + 1, len(group_names)):
            a, b = group_names[i], group_names[j]
            overlap = repo_groups[a] & repo_groups[b]
            if overlap:
                violations.append(f"Repo overlap between {a} and {b}: {sorted(overlap)}")
            org_overlap = {_repo_org(r) for r in repo_groups[a]} & {
                _repo_org(r) for r in repo_groups[b]
            }
            if org_overlap:
                violations.append(f"Org overlap between {a} and {b}: {sorted(org_overlap)}")

    # 2. Global org cap <= max_repos_per_org
    all_plan_repos = set().union(*repo_groups.values())
    org_counts = Counter(_repo_org(r) for r in all_plan_repos)
    for org, cnt in org_counts.items():
        if cnt > max_repos_per_org:
            violations.append(f"Org '{org}' has {cnt} repos > cap {max_repos_per_org}")

    # 3. Record-level disjointness, temporal bounds, TRAIN_ONLY & exact/cluster isolation
    seen_uids: dict[str, str] = {}
    seen_shas: dict[str, str] = {}
    seen_clusters: dict[str, str] = {}
    train_repo_counts: Counter[str] = Counter()

    for split_name in SPLIT_NAMES:
        uids = split_uids.get(split_name, ())
        cls_seen: set[str] = set()
        for uid in uids:
            if uid not in uid_to_idx:
                violations.append(f"Unknown record_uid '{uid}' in {split_name}")
                continue
            if uid in seen_uids:
                violations.append(
                    f"Duplicate record_uid '{uid}' in both {seen_uids[uid]} and {split_name}"
                )
            seen_uids[uid] = split_name

            idx = uid_to_idx[uid]
            repo = repos[idx]
            dt = _parse_utc(created_at_utcs[idx])
            sha = content_sha256s[idx]
            cls_seen.add(canonical_labels[idx])

            if dt > t_end_primary_utc:
                violations.append(f"Future-drift record '{uid}' leaked into {split_name}")
            if split_name in ("train_repos", "val_cal", "val_select") and dt >= t_split_primary_utc:
                violations.append(f"Temporal leak: '{uid}' (>= T_split) in {split_name}")
            if split_name == "test_temporal" and dt < t_split_primary_utc:
                violations.append(f"Historical record '{uid}' (< T_split) in test_temporal")
            if split_name in ("test_repos", "test_temporal") and repo in train_only_repos:
                violations.append(f"TRAIN_ONLY repo '{repo}' leaked into {split_name}")
            if split_name == "train_repos":
                train_repo_counts[repo] += 1

            if sha in seen_shas and seen_shas[sha] != split_name:
                prev_s = seen_shas[sha]
                violations.append(
                    f"Exact content_sha256 '{sha[:12]}' leaked between {prev_s} and {split_name}"
                )
            seen_shas[sha] = split_name

            if cluster_id_by_uid is not None and uid in cluster_id_by_uid:
                cid = cluster_id_by_uid[uid]
                if cid in seen_clusters and seen_clusters[cid] != split_name:
                    prev_c = seen_clusters[cid]
                    violations.append(
                        f"Semantic cluster '{cid}' leaked between {prev_c} and {split_name}"
                    )
                seen_clusters[cid] = split_name

        if require_all_four_classes and set(CANONICAL_CLASSES) - cls_seen:
            missing = sorted(set(CANONICAL_CLASSES) - cls_seen)
            violations.append(f"Split '{split_name}' missing canonical class(es): {missing}")

    for repo, cnt in train_repo_counts.items():
        if cnt > train_max_issues_per_repo:
            violations.append(
                f"train_repos cap violated for '{repo}': {cnt} > {train_max_issues_per_repo}"
            )

    if violations:
        raise ManifestIntegrityError(
            f"Split integrity audit failed with {len(violations)} violation(s): "
            + "; ".join(violations[:5])
        )

    return {
        "verified": True,
        "violation_count": 0,
        "total_assigned_records": len(seen_uids),
        "unique_content_hashes": len(seen_shas),
        "max_train_repo_count": max(train_repo_counts.values(), default=0),
        "max_repos_per_org_observed": max(org_counts.values(), default=0),
    }


def load_collapsed_cluster_map(
    clusters_jsonl_path: Path,
) -> tuple[dict[str, str], set[str]]:
    """Load cluster assignments with Union-Find root collapse so chained rows never sever links.

    Returns `(cluster_id_by_uid, removed_uids)` where every member of a connected component
    in `clusters_jsonl_path` shares a single deterministic canonical cluster identifier.
    """
    parent: dict[str, str] = {}
    removed_uids: set[str] = set()

    def _find(x: str) -> str:
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        cur = x
        while parent.get(cur, cur) != cur:
            nxt = parent[cur]
            parent[cur] = root
            cur = nxt
        return root

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        # Deterministic canonical root: prefer `ra` (canonical/cluster_id side) when uniting
        parent[rb] = ra

    with clusters_jsonl_path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            cid = str(rec["cluster_id"])
            canon = str(rec["canonical_record_uid"])
            rem = str(rec["removed_record_uid"])
            parent.setdefault(cid, cid)
            parent.setdefault(canon, canon)
            parent.setdefault(rem, rem)
            _union(cid, canon)
            _union(canon, rem)
            removed_uids.add(rem)

    collapsed = {uid: _find(uid) for uid in parent}
    return collapsed, removed_uids


def freeze_orthogonal_splits(
    *,
    deduped_primary_parquet: Path,
    output_frozen_json: Path,
    clusters_jsonl_path: Path | None = None,
    allow_write: bool = False,
    seed: int = 42,
    train_max_issues_per_repo: int = 500,
) -> dict[str, Any]:
    """Generate, verify, and (ONLY when `allow_write=True`) freeze `frozen_splits.json`."""
    if not deduped_primary_parquet.is_file():
        raise FileNotFoundError(f"Primary Parquet not found: {deduped_primary_parquet}")

    pf = pq.ParquetFile(deduped_primary_parquet)
    leaked_cols = sorted(set(pf.schema_arrow.names) & set(FORBIDDEN_POST_CREATION_COLUMNS))
    if leaked_cols:
        raise ManifestIntegrityError(f"Forbidden post-creation columns present: {leaked_cols}")

    tbl = pq.read_table(
        deduped_primary_parquet,
        columns=[
            "record_uid",
            "repo_full_name",
            "created_at_utc",
            "canonical_label",
            "content_sha256",
        ],
    )
    record_uids = tbl.column("record_uid").to_pylist()
    repos = tbl.column("repo_full_name").to_pylist()
    created_at_utcs = tbl.column("created_at_utc").to_pylist()
    canonical_labels = tbl.column("canonical_label").to_pylist()
    content_sha256s = tbl.column("content_sha256").to_pylist()

    cluster_map: dict[str, str] | None = None
    if clusters_jsonl_path is not None and clusters_jsonl_path.is_file():
        cluster_map, removed_uids_from_clusters = load_collapsed_cluster_map(clusters_jsonl_path)
        leaked_removed = sorted(removed_uids_from_clusters & set(record_uids))
        if leaked_removed:
            raise ManifestIntegrityError(
                f"Refusing to freeze splits: {len(leaked_removed)} record_uid(s) marked as "
                f"removed in {clusters_jsonl_path.name} are still present in "
                f"{deduped_primary_parquet.name} (first={leaked_removed[0]!r})."
            )

    plan, split_uids, meta = build_orthogonal_split_assignments(
        record_uids=record_uids,
        repos=repos,
        created_at_utcs=created_at_utcs,
        canonical_labels=canonical_labels,
        content_sha256s=content_sha256s,
        seed=seed,
        train_max_issues_per_repo=train_max_issues_per_repo,
    )
    audit = verify_split_integrity(
        plan=plan,
        split_uids=split_uids,
        record_uids=record_uids,
        repos=repos,
        created_at_utcs=created_at_utcs,
        canonical_labels=canonical_labels,
        content_sha256s=content_sha256s,
        cluster_id_by_uid=cluster_map,
        train_max_issues_per_repo=train_max_issues_per_repo,
    )

    payload = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol": "T1",
        "source_parquet_name": deduped_primary_parquet.name,
        "source_parquet_sha256": compute_file_sha256(deduped_primary_parquet),
        "plan": plan.to_dict(),
        "metadata": meta,
        "integrity_audit": audit,
        "splits": split_uids,
    }
    serialized = json.dumps(payload, indent=2) + "\n"
    payload["payload_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    if allow_write:
        output_frozen_json.parent.mkdir(parents=True, exist_ok=True)
        output_frozen_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload
