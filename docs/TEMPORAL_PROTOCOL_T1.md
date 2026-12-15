# GARVIS — Temporal Evaluation Protocol T1 Specification

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System*  
**Tagline:** *Your Repository. Our Intelligence.*  
**Status:** **APPROVED** as GARVIS's Primary Temporal & Hybrid Evaluation Strategy  
**Authoritative Reference:** Blueprint v4.0 §6 (`2D Orthogonal Data Splitting & Cleaning Protocol`) & §7 (`Modeling, Calibration & Priority Specification`)  
**Companion Configs:** `configs/data.yaml`, `data/label_map.yaml` (Scenario 4), `data/processed/GARVIS_FINAL_PRE_TAXONOMY_AUDIT.md`  
**Split Freeze Status:** **NOT FROZEN** (`data/splits/frozen_splits.json` remains pending authorized S2 collection and post-collection audit).

---

## 1. Purpose & Problem Statement

GARVIS adopts an **S1 + S2 hybrid dataset strategy (Option A)** combining:
- **S1:** Public benchmark snapshot `open-index/open-github-issues` (`data/issues/**/*.parquet`, `ODC-By-1.0`, commit `f7bdbac081d5c16af1bbd61b3d593dec5caf3b1e`, 17 repositories), whose latest mapped issue timestamp is **`2026-06-03T20:01:15Z`** (corpus maximum `2026-06-04T03:57:28Z`).
- **S2:** Additional vetted, diverse public repositories collected via the read-only GraphQL v4 collector (`src/triage/collect/graphql_collector.py`) upon explicit authorization.

### Why Naive Pooling Breaks Temporal Evaluation
If live S2 collection runs after June 2026 (for example, in December 2026) and S1 + S2 are naively pooled under a single cutoff `T_split = global_max_created_at - 60 days`:
1. **Complete source-time confounding:** Zero S1 issues would fall inside `test_temporal` (`created_at >= T_split`); `test_temporal` would consist of **100% S2 repositories**, conflating temporal concept drift with S1-versus-S2 repository/domain shift.
2. **Broken cross-repo temporal comparability:** S1 `Dev_Repos` would contribute training issues exclusively while contributing zero temporal test issues, violating Blueprint v4.0 §6's 2D orthogonal design (`Dev_Repos` split across `< T_split` and `>= T_split`).

**Protocol T1** resolves this cleanly without sacrificing future-dated S2 observations.

---

## 2. Protocol T1 Specification

### 2.1 Primary Evaluation (Synchronized Historical Horizon)

1. **Synchronized Horizon End Date (`T_end_primary`):**
   ```text
   T_end_primary = 2026-06-03T23:59:59Z
   ```
   All S1 and S2 issues entering the **primary** training, validation, unseen-repository test, and primary temporal test partitions MUST satisfy:
   ```text
   created_at <= 2026-06-03T23:59:59Z
   ```
   Any S2 issue created after `2026-06-03T23:59:59Z` is **strictly excluded** from primary training, calibration, model selection, `test_repos`, and `test_temporal`.

2. **Primary Temporal Split Cutoff (`T_split_primary`):**
   Per `configs/data.yaml` (`temporal_cutoff_days: 60`), the 60-day temporal holdout boundary is fixed deterministically at:
   ```text
   T_split_primary = 2026-04-04T20:01:15Z   (60 days before S1 mapped max 2026-06-03T20:01:15Z)
   ```
   Exact primary 60-day temporal window:
   ```text
   2026-04-04T20:01:15Z <= created_at <= 2026-06-03T23:59:59Z
   ```

3. **2D Orthogonal Repository & Temporal Partitioning (Blueprint v4.0 §6):**
   After unified C1/C6 cleaning, Scenario 4 label mapping, exact SHA-256 deduplication, and pre-split semantic near-deduplication (`BAAI/bge-small-en-v1.5`, `cosine > 0.95`):
   - **Step A — Repository-Disjoint Outer Split (Zero Repo Overlap):**
     - `Dev_Repos` (`~85%` of validated S1 + S2 repositories)
     - `Test_Repos` (`~15%` of validated S1 + S2 repositories, stratified across domains and ensuring `>= 4–5` complete 4-class repositories for `worst_repo_macro_f1`)
   - **Step B — Historical Training & Validation (Strictly `Dev_Repos` AND `created_at < T_split_primary`):**
     - Group-shuffled strictly by repository (zero repo overlap across splits):
       - `train_repos` (`~65%` of total repos; capped at `train_max_issues_per_repo = 500` per repo during model training)
       - `val_cal` (`~10%` of total repos — reserved exclusively for Temperature Scaling and selective abstention threshold tuning)
       - `val_select` (`~10%` of total repos — reserved exclusively for model selection across M0–M4 and paired-bootstrap M4 gating at `p < 0.05`)
     - Inside `train_repos`, **5-fold `GroupKFold` by repository** generates leak-free out-of-fold (OOF) probabilities for M4 stacking and Creation-Time Priority v1.
   - **Step C — Primary Temporal Drift Test (`test_temporal`):**
     - `Dev_Repos` with `T_split_primary <= created_at <= T_end_primary`
     - Evaluates forward-in-time generalization on known development repositories across **both S1 and S2 repositories** over the identical 60-day horizon.
   - **Step D — Primary Unseen-Repository Test (`test_repos`):**
     - `Test_Repos` with `created_at <= T_end_primary`
     - Evaluates zero-shot cross-repository generalization (`Macro-F1`, per-class precision/recall/F1, calibration ECE/Brier, selective precision-coverage, and `worst_repo_macro_f1`).

### 2.2 Secondary Evaluation (Optional Post-June 2026 Future-Drift Benchmark)

- **Scope (`test_future_s2`):** Validated S2 issues with `created_at > 2026-06-03T23:59:59Z` (strictly post-horizon).
- **Strict Separation Rules:**
  1. `test_future_s2` MUST NEVER be merged into `train_repos`, `val_cal`, `val_select`, `test_temporal`, or `test_repos`.
  2. `test_future_s2` MUST NEVER be used for hyperparameter selection, calibration temperature fitting, abstention thresholding, or M4 retention gating.
  3. Results on `test_future_s2` MUST be reported in a clearly separated **"Secondary Future-Drift Benchmark (S2 Post-June 2026 Only)"** panel in the Evaluation Vault and `MODEL_CARD.md`, with explicit disclosure that S1 repositories are not represented in this post-June window.
  4. When evaluated, `test_future_s2` is further stratified into `test_future_s2_dev_repos` (temporal drift on seen S2 repos) and `test_future_s2_test_repos` (simultaneous unseen-repo + future-time shift).

---

## 3. Leakage & Integrity Invariants Enforced by Protocol T1

| Invariant | Verification Gate (Executed Before Split Freeze) |
|---|---|
| **Zero repository leakage** | `repos(train_repos) ∩ repos(val_cal) ∩ repos(val_select) ∩ repos(test_repos) == ∅` |
| **Zero primary temporal leakage** | `max(created_at in train/val_cal/val_select) < T_split_primary <= min(created_at in test_temporal) <= T_end_primary` |
| **Zero future bleed into primary** | `max(created_at in primary splits) <= 2026-06-03T23:59:59Z < min(created_at in test_future_s2)` |
| **Zero post-creation (`t > 0`) features** | Forbidden fields (`state`, `state_reason`, `updated_at`, `closed_at`, `assignees`, `milestone_*`, `reactions`, `comment_count`, `locked`, `author_association`) absent from all cleaned Parquet schemas |
| **Zero cross-split duplicate leakage** | Exact SHA-256 and `BAAI/bge-small-en-v1.5` near-duplicate (`cosine > 0.95`) removal performed strictly BEFORE assigning splits |
| **Zero unverified S2 claims** | Primary split freeze (`data/splits/frozen_splits.json` + SHA-256 checksum) is blocked until post-collection S2 audit confirms minimum class/repo/temporal thresholds |

---

## 4. Audit Trail & Reproducibility

When S2 collection and split freezing are eventually authorized:
- `data/splits/frozen_splits.json` will record: `protocol: "T1"`, `t_end_primary_utc: "2026-06-03T23:59:59+00:00"`, `t_split_primary_utc: "2026-04-04T20:01:15+00:00"`, `label_map_sha256: "554AFDDE88A78008EF75EA297EB6C0DFC3B0668BE969F7C766AC79D710D2F28E"`, exact repository memberships per partition, exact `node_id` lists, and SHA-256 checksums for every input dataset artifact.
- `test_future_s2` (if populated from S2 collection) will be stored as an explicitly tagged optional split key (`"test_future_s2_dev_repos"`, `"test_future_s2_test_repos"`) completely disjoint from all primary split keys.
