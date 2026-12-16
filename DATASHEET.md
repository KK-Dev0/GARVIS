# DATASHEET — GARVIS GitHub Issue Triage Dataset (Scenario T2)

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System* (*Your Repository. Our Intelligence.*)  
**Authoritative Specification:** `Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt` (Blueprint v4.0)  
**Format:** Gebru et al., *Datasheets for Datasets* (2021)  
**Version:** `0.2.0-pre-freeze` (2026-12-16 — Stage C BP-10 Cleaning, CF5 Priority Map, Stage E Split Architecture, Stage F S3 Blind Gold Export, and Stage G Slices Complete; Full `228,869`-Row Stage D Semantic Deduplication & `data/splits/frozen_splits.json` Pending T4 GPU Embedding Return)

---

## 1. Motivation

- **Purpose:** Train, calibrate, and evaluate a deterministic, CPU-quantized (`<= 150 MB` ONNX, zero generative LLM calls, zero `pickle`/`joblib`) GitHub issue auto-triage system that classifies issues into four canonical classes (`bug`, `feature`, `documentation`, `question`), estimates creation-time priority (`P0`–`P3`) without future leakage, detects missing information and semantic duplicates, and abstains cleanly when uncertain.
- **Creators:** GARVIS Engineering Team (Doomsnight ML Sprint 2026 — Tier 3, Problem 03).
- **Primary Evaluation Horizon (Protocol T1):** Synchronized historical horizon ending **`2026-06-03T23:59:59Z`**, with trailing 60-day temporal holdout **`2026-04-04T20:01:15Z .. 2026-06-03T23:59:59Z`**. Post-horizon issues (`> 2026-06-03T23:59:59Z`) are preserved strictly in a separate future-drift partition (`t2_future_drift_cleaned.parquet`, `6,186` rows) and NEVER mixed into primary evaluation.

---

## 2. Provenance, Licensing & S2-Only vs. Combined S1+S2 Reconciliation

### 2.1 Explicit Reconciliation Against Blueprint v4.0 §6 (No Silent Reinterpretation)

Blueprint v4.0 §6 Step 1 specifies combining a verified public benchmark (**S1**) with **35–50 active public GitHub repositories via GraphQL v4 (S2)** across 5 domains (`ml_ai`, `web_frameworks`, `cli_devtools`, `cloud_infra`, `docs_heavy`) plus a 150-issue hand-audited Gold Set (**S3**).

To maintain complete scientific transparency without silently reinterpreting Blueprint v4.0 §6 or running Wave 3 collection (skipped to preserve GPU training runway):

| Source Track | Collected | Quarantined / Excluded After Empirical Audit | Admitted Into Primary Roster (**Scenario T2**) | License Basis |
| :--- | ---: | ---: | ---: | :--- |
| **S1 (`open-index/open-github-issues`, `data/issues/*.parquet` only)** | `17` repos (`389.60 MB`) | `4` single-class / zero-class repos (`duckdb/duckdb` [`32 F` only], `mdn/content` [`0` mapped], `pytorch/pytorch` [`3,134 F` only], `vuejs/core` [`93 B` only]) | **`13` multi-class repos** | **ODC-By-1.0** (Open Data Commons Attribution License) |
| **S2 (Authenticated Read-Only GitHub GraphQL v4, Waves 1 + 2)** | **`39` active public repos** (`126,592` raw issues, `445.47 MB`, `39/39` SHA-256 verified, `0` incomplete paginations) | **`15` repos excluded after post-collection quality audits:** `2` permanently quarantined (`cli/cli` `12.05%` spam + `12.48%` invalid; `Lightning-AI/pytorch-lightning` `76%` Q / `47%` D post-triage contamination) + `13` low-yield / Discussions-diverted / single-class Wave 1–2 repos | **`24` admitted repos** (`15` strictly `VALIDATED` + `9` remediated `CONDITIONAL`, incl. `2` locked `train_only`) | **100% Verified OSI-Approved** (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `BSD-2-Clause`, `MPL-2.0`, `GPL-2.0`, `GPL-3.0`) |
| **Combined Primary Roster (Scenario T2)** | `56` repos | `19` excluded | **`37` multi-class repos (`36` distinct GitHub orgs; max `2` repos/org: `astral-sh`)** | ODC-By-1.0 + OSI-Approved |
| **S3 (Hand-Audited Gold Set)** | `150` sampled from held-out `test_repos` (`100`) & `val_select` (`50`) | `0` from `train_repos`/`val_cal` | `150` Pass-1 + `50` 24h blind Pass-2 sheets exported (**human annotation pending**) | Derived from admitted S1+S2 held-out splits |
| **Offline Demo Bundle (`data/sample/demo_issues.jsonl`)** | `20` synthetic curated issues (`garvis-demo/*`) | `100%` disjoint from all `37` T2 repos | `20` offline demo/adversarial scenarios | MIT (authored for GARVIS; zero real user PII) |

**Explicit Blueprint v4.0 §6 Step 1 Interpretation (No Invented Requirements, No Wave 3):** Blueprint v4.0 §6 Step 1 (lines 303–304) specifies *"S2: 35–50 active public GitHub repositories via GraphQL v4 across 5 domains"* and does **not** specify a separate `35–50` minimum on post-audit S2-only *validated* or *admitted* repositories anywhere in §§3, 6, 8, 9, or 11. S2 GraphQL v4 collection verified and collected **`39`** active public OSI-licensed repositories across all 5 domains (`39 ∈ [35, 50]`), of which **`15`** passed unconditional `VALIDATED` gates and **`24`** (`15` `VALIDATED` + `9` remediated `CONDITIONAL`) were admitted into the primary dataset after excluding `15` spam/contaminated/low-yield repos. Combined with `13` admitted multi-class S1 repositories, Scenario T2 delivers **`37` admitted multi-class repositories across all 5 domains (`36` distinct orgs; `max <= 2/org`)**. Residual domain caveat disclosed explicitly: `web_frameworks` has `3` admitted repositories (`facebook/react`, `remix-run/react-router [train_only]`, `vuejs/docs`).

### 2.2 Locked 37-Repository Scenario T2 Roster & Remediated Admission Policies

- **S1 Admitted (`13`):** `ClickHouse/ClickHouse`, `etcd-io/etcd`, `facebook/react`, `golang/go`, `kubernetes/kubernetes`, `microsoft/TypeScript`, `moby/moby`, `pingcap/tidb`, `python/cpython`, `redis/redis`, `rust-lang/rust`, `swiftlang/swift`, `vuejs/docs`.
- **S2 Admitted (`24`):** `11ty/buildawesome`, `ansible/ansible`, `argoproj/argo-cd`, `astral-sh/ruff`, `astral-sh/uv`, `cert-manager/cert-manager`, `eslint/eslint`, `helm/helm`, `jgm/pandoc`, `junegunn/fzf`, `meta/docusaurus`, `mlflow/mlflow`, `opentofu/opentofu`, `optuna/optuna`, `pandas-dev/pandas`, `prometheus/prometheus` *(train_only)*, `pytest-dev/pytest`, `quarto-dev/quarto-cli`, `ray-project/ray`, `remix-run/react-router` *(train_only)*, `scikit-learn/scikit-learn`, `scipy/scipy`, `typst/typst`, `vllm-project/vllm`.
- **Permanent Quarantines (raw files preserved untouched on `D:`):**
  - `cli/cli` (`12.05%` `suspected-spam` + `12.48%` `invalid`).
  - `Lightning-AI/pytorch-lightning` (`76%` spot-audited `question` and `47%` `docs` post-triage contamination).
- **Remediated Hygiene Policies (non-destructive; raw files untouched):**
  - **Issue-form title prefix stripping** strictly in `text_stripped` (raw prefixes preserved in `text_raw`; `21,191` primary issues stripped; `170` blank prefix-only titles dropped).
  - **Automated CI / Release test tracker exclusion** (`2,624` tracker issues excluded across `ray-project/ray` & matching patterns).
  - **Repository-scoped noisy label exclusions** (global `data/label_map.yaml` unchanged): `quarto-dev/quarto-cli` (`support`, `question`), `eslint/eslint` (`question`), `ray-project/ray` (`question`), `argoproj/argo-cd` (`question`), `pytest-dev/pytest` (`type: question`, `question`) -> `892` issues dropped (`1,088` label hits).
  - **Evaluation-purity confinement (`train_only`):** `remix-run/react-router` and `prometheus/prometheus` are restricted strictly to `train_repos` (excluded from `val_cal`, `val_select`, `test_repos`, and `test_temporal`).

---

## 3. Composition, Taxonomy & Exact Cleaning Funnel (Stage C — BP-10)

### 3.1 Approved Canonical Taxonomies

- **Issue Type (`data/label_map.yaml`, Scenario 4, `SHA-256: 554afdde88a78008ef75ea297eb6c0dfc3b0668be969f7c766ac79d710d2f28e`):**
  - `40` verified portable aliases across `bug`, `feature`, `documentation`, `question`; deterministic precedence `bug > documentation > feature > question`; `help wanted -> question` permanently removed (`97.43%` non-interrogative / `0/51` genuine questions).
- **Weak Priority Supervision (`data/priority_map.yaml`, Approved CF5 + Repo-Scoped Isolation, `SHA-256: 6c30d0d521a38e9a4ebf82c9d04b5832889d81d2ed6d382c91744aeb1de57cdd`):**
  - Baseline `security` **removed** from `P0` (`33.1%` non-bug, `18.55%` conflict rate; handled exclusively by `security_intent` detector + Blueprint `P1` guardrail).
  - `12` strictly portable global aliases added across `P0`–`P3`; `6` clean single-repo aliases strictly isolated under `repo_scoped_mapping` (`rust-lang/rust`: `p-critical`/`p-high`/`p-medium`/`p-low`; `golang/go`: `critical`; `moby/moby`: `priority/p0` — explicitly excluded from `pingcap/tidb` where `priority/P0` was `93.2%` legacy feature epics).
  - Explicitly rejected: `type-security`, `type:security`, `moderate` (contributor difficulty in `scikit-learn`), `release-blocker` (`65.8%` docs in Go), `priority/release-blocker` (`38.2%` conflict), `priority/backlog`, `priority/p4`.
  - **Empirical yield on `228,869` primary rows:** **`21,278`** weak priority labels across `17` repos (`4` full 4-level repos: `moby/moby`, `pingcap/tidb`, `ray-project/ray`, `rust-lang/rust`; `1/HHI = 3.39`; `143` conflicts [`0.67%`]; `P0: 2,682 [95.2% bug]`, `P1: 9,279`, `P2: 6,587`, `P3: 2,730`; `0` cross-repo leaks).

### 3.2 Exact BP-10 Cleaning Funnel (`data/processed/t2_cleaning_funnel_report.json`)

Every drop from raw ingestion is logged with **0 unaccounted rows**:

| Funnel Stage | Exact Count |
| :--- | ---: |
| Total raw rows scanned (`13` S1 Parquets + `24` S2 JSONLs) | **1,065,781** |
| Dropped pull requests (`is_pull_request == True` / `__typename != "Issue"`) | -540,423 |
| Dropped unmapped labels | -221,638 |
| Dropped unlabeled | -60,025 |
| Dropped oversized C1 limits (`title > 300` or `body > 20,000` chars) | -4,275 |
| Dropped automated CI / Release trackers | -2,624 |
| Dropped by repo-scoped label policy | -892 |
| Dropped null or empty body | -539 |
| Dropped blank title after issue-form prefix strip | -170 |
| Dropped exact SHA-256 duplicates (primary, within-repo; `0` cross-repo) | -78 |
| Dropped bot authors | -39 |
| Dropped too short (`< 3` words) | -17 |
| Dropped exact SHA-256 duplicates (future-drift) | -6 |
| **Retained Primary Exact-Unique (`<= 2026-06-03T23:59:59Z`)** | **228,869** |
| **Retained Future-Drift (`> 2026-06-03T23:59:59Z`, separate Parquet)** | **6,186** |

- **Primary Four-Class Distribution (`228,869`):** `bug = 146,112` (`63.84%`), `feature = 47,828` (`20.90%`), `documentation = 18,267` (`7.98%`), `question = 16,662` (`7.28%`).
- **Primary Trailing-60-Day Window (`2026-04-04T20:01:15Z .. 2026-06-03T23:59:59Z`):** `3,825` (`bug: 2,579`, `feature: 895`, `documentation: 217`, `question: 134`).
- **Zero Post-Creation Leakage:** Import-time schema invariant guarantees `0` forbidden `t > 0` columns (`comments`, `reactions`, `closed_at`, `updated_at`, `state`, `state_reason`, `author_association`, `assignees`, `milestone`, `locked`, `pull_request`, `author`) in all cleaned Parquets.

---

## 4. Preprocessing, Privacy, Security & Evaluation Slices

- **C1 Sanitization:** Unicode NFKC normalization, null-byte and Trojan-Source bidi/zero-width stripping (`288` primary issues had bidi/zero-width codepoints stripped), payload length enforcement (`title <= 300`, `body <= 20,000`).
- **C6 PII & Secret Scrubbing:** Deterministic regex scrubbing of GitHub tokens (`gh[pousr]_`, `github_pat_`), AWS keys (`AKIA`/`ASIA`), JWTs, paired & unclosed PEM private keys (`private_key_unclosed` hardened after catching truncated PEM header on `pingcap/tidb#60209`), emails, and IPv4s prior to persistence (`19,583` primary issues redacted). External GPU transfer package (`t2_primary_embed_input.parquet`, `78.31 MB`) exports ONLY `3` C6-scrubbed columns (`row_index`, `record_uid`, `text_stripped`) with `0` unredacted secret patterns.
- **Creation-Time Structural Features (`t = 0`, extracted BEFORE text modification):** `has_code_block` (`167,312` / `73.1%`), `has_traceback` (`26,462` / `11.6%`), `log_line_count`, `char_len`, `lang_code` (`1,632` non-English primary issues detected).
- **Code Collapse & Masking:** Fenced code blocks collapsed to `[CODE]` preserving top-2 and bottom-2 error/meaningful lines; URLs -> `<URL>`, `@mentions` -> `<USER>`, hex hashes -> `<HASH>`. Paired `text_raw` and `text_stripped` (`81,531` body template headers + `21,191` title prefixes stripped) generated for shortcut ablation.
- **Held-Out Evaluation Slices (`Stage G`, `0` overlap with `22,979` protected `train_repos + val_cal` rows):**
  - **Non-English Eval Slice:** `634` held-out non-English issues across `9` languages (`val_select: 395`, `test_repos: 209`, `test_temporal: 30`; `zh=208`, `pt=203`, `ru=193`, `ja=11`, `ko=9`, `fr=4`, `es=2`, `de=2`, `hi=2`).
  - **Linked-Duplicate Eval Slice:** `37` strictly held-out causal explicit `duplicate of #N` pairs across `9` repos (`val_select: 19`, `test_repos: 13`, `test_temporal: 5`; `106` total corpus-wide).

---

## 5. Pending Pre-Phase-3 Milestones & Known Limitations

1. **Pre-Split Semantic Near-Deduplication (`BP-11`, Option D1):** Full `228,869`-row `BAAI/bge-small-en-v1.5` embedding generation is staged for Colab/Kaggle T4 GPU (`notebooks/garvis_stage_d_bge_t4_embed.ipynb`, `docs/STAGE_D_GPU_RUNBOOK.md`). Local post-transfer SHA-256 verification and `cosine > 0.95` clustering (`t2_primary_deduped.parquet`) will execute immediately once `t2_primary_bge_embeddings.npy` returns.
2. **Frozen 2D Orthogonal Splits:** `data/splits/frozen_splits.json` is intentionally **NOT YET WRITTEN**; it will be frozen strictly from `t2_primary_deduped.parquet` after Option D1 clustering completes.
3. **S3 Human Gold Set Annotation:** Blind Pass-1 (`150` issues) and Pass-2 (`50` reshuffled issues) sheets are exported under `data/processed/gold_audit/` with empty human columns; human labeling and 24-hour blind re-annotation QWK verification are pending annotator completion.
4. **Known Limitations:** Class imbalance (`63.84%` bug vs `7.28%` question) requires Blueprint's inverse-sqrt class weighting and Macro-F1 / worst-repo evaluation; GitHub priority labels are weak supervision targets validated independently against the S3 Gold Set; `37` explicit text-linked held-out duplicate pairs is modest and will be reported honestly with confidence intervals.
