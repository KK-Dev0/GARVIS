# DATASHEET — GARVIS GitHub Issue Triage Dataset (Scenario T2)

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System* (*Your Repository. Our Intelligence.*)  
**Authoritative Specification:** `Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt` (Blueprint v4.0)  
**Format:** Gebru et al., *Datasheets for Datasets* (2021)  
**Version:** `0.2.1-remediated-pre-freeze` (2026-12-18 — Stage C v2 Zero-Leakage Hygiene Complete [`227,632` primary rows, `0` BPO/Swift-Jira/mergebot/`closed_at` leaks], Stage D Star-Bounded Canonical Clustering & `91,245`-Row T4 Delta-Patch Handoff Complete, Stage F Rubric & Forensic Validator + Refreshed Blank `gold_audit_v2` Sheets Exported; Awaiting T4 v2 Delta Embedding Return to Freeze `frozen_splits.json` and Human Pass-1/24h-Pass-2 Annotation)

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
  - **Empirical yield on `227,632` v2 primary rows (unchanged from v1):** **`21,278`** weak priority labels across `17` repos (`4` full 4-level repos: `moby/moby`, `pingcap/tidb`, `ray-project/ray`, `rust-lang/rust`; `1/HHI = 3.39`; `143` conflicts [`0.67%`]; `P0: 2,682 [95.15% bug]`, `P1: 9,279`, `P2: 6,587`, `P3: 2,730`; `0` cross-repo leaks). Independent human priority evaluation remains **pending** valid S3 Gold Set completion (`BP-13`).

### 3.2 Exact BP-09 / BP-10 Cleaning Funnel — Version 2 Remediated (`data/processed/t2_cleaning_funnel_report_v2.json`)

*(Original v1 outputs `t2_primary_cleaned.parquet` [`0855f635...`, `228,869` rows] and `t2_future_drift_cleaned.parquet` [`93bf7459...`, `6,186` rows] remain preserved untouched for historical auditability.)*

Every drop from raw ingestion is logged with **0 unaccounted rows**:

| Funnel Stage | Exact Count (`v2`) | Delta vs. `v1` |
| :--- | ---: | ---: |
| Total raw rows scanned (`13` S1 Parquets + `24` S2 JSONLs) | **1,065,781** | `0` |
| Dropped pull requests (`is_pull_request == True` / `__typename != "Issue"`) | -540,423 | `0` |
| Dropped unmapped labels | -221,638 | `0` |
| Dropped unlabeled | -60,025 | `0` |
| Dropped oversized C1 limits (`title > 300` or `body > 20,000` chars) | -4,275 | `0` |
| Dropped automated CI / Release trackers (title rules) | -2,624 | `0` |
| Dropped too short (`< 3` words) after Stage C v2 BPO/Jira/HTML-comment strip | -1,063 | `+1,063` |
| Dropped by repo-scoped label policy | -892 | `0` |
| Dropped null or empty body | -539 | `0` |
| Dropped automated `rust-lang/rust` `mergebot` CI notices (body rule) | -174 | `+174` |
| Dropped blank title after issue-form prefix strip | -170 | `0` |
| Dropped exact SHA-256 duplicates (primary, within-repo; `0` cross-repo) | -78 | `0` |
| Dropped bot authors | -39 | `0` |
| Dropped too short (`< 3` words, pre-hygiene) | -17 | `0` |
| Dropped exact SHA-256 duplicates (future-drift) | -6 | `0` |
| **Retained Primary Exact-Unique `v2` (`<= 2026-06-03T23:59:59Z`, `SHA-256: 283c12a6...`)** | **227,632** | **`-1,237`** |
| **Retained Future-Drift `v2` (`> 2026-06-03T23:59:59Z`, `SHA-256: cb3bdef5...`)** | **6,186** | `0` |

- **Primary `v2` Four-Class Distribution (`227,632`):** `bug = 145,506` (`63.92%`), `feature = 47,417` (`20.83%`), `documentation = 18,048` (`7.93%`), `question = 16,661` (`7.32%`).
- **Primary `v2` Trailing-60-Day Window (`2026-04-04T20:01:15Z .. 2026-06-03T23:59:59Z`):** **`3,825`** (`bug: 2,579`, `feature: 895`, `documentation: 217`, `question: 134` — `100%` preserved).
- **Zero Post-Creation Leakage (Schema + Text-Embedded):** `0` forbidden `t > 0` schema columns AND verified **`0`** surviving CPython BPO tables, **`0`** embedded `closed_at`/`updated_at` dates, **`0`** `gh-linked-prs`/`gh-pr-number` blocks, **`0`** Swift Jira metadata tables/`Additional Detail from JIRA` (`|Type|`, `|Labels|`, `|Priority|`), and **`0`** Rust `mergebot` notices across all `227,632` primary + `6,186` future-drift rows.

---

## 4. Preprocessing, Privacy, Security, Deduplication & Evaluation Slices

- **C1 Sanitization:** Unicode NFKC normalization, null-byte and Trojan-Source bidi/zero-width stripping (`288` primary issues), payload length enforcement (`title <= 300`, `body <= 20,000`).
- **C6 PII & Secret Scrubbing:** Deterministic regex scrubbing of GitHub tokens, AWS keys, JWTs, paired & unclosed PEM private keys, emails, and IPv4s prior to persistence (`19,580` v2 primary issues redacted; `0` unredacted secret hits in both v1 and v2 GPU transfer packages).
- **Stage C v2 Migration & Template Hygiene (`BP-09`/`BP-10`):**
  - CPython BPO migration tables, `<details><summary>Show more details</summary>` post-creation dumps, and `<!-- gh-linked-prs -->`/`<!-- gh-pr-number -->` blocks stripped on **`44,890`** issues (`36,284` title-only after stripping BPO metadata cards).
  - Swift Jira metadata tables, `Additional Detail from JIRA`, and post-creation Jira link lists stripped on **`11,227`** issues (preserving legitimate `<summary>Environment</summary>`, descriptions, and code examples).
  - HTML comments (`<!-- ... -->` outside fenced code blocks, including multiline, nested, and malformed/unclosed template comments) stripped on **`35,387`** issues (`99.43%` reduction; only `254` legitimate XML/HTML code-fence examples or meta-issues about HTML comments remain).
- **Creation-Time Structural Features (`t = 0`, extracted on migration-decontaminated text BEFORE code collapse):** `has_code_block` (`129,976` / `57.1%` — removing `37,336` false positives previously caused by BPO migration bot code fences), `has_traceback` (`26,330` / `11.6%`), `log_line_count`, `char_len`, `lang_code`.
- **Code Collapse & Masking:** Fenced code blocks collapsed to `[CODE]` preserving top-2 and bottom-2 error/meaningful lines; URLs -> `<URL>`, `@mentions` -> `<USER>`, hex hashes -> `<HASH>`. Paired `text_raw` and `text_stripped` (`92,638` body template headers + `21,180` title prefixes stripped) generated for shortcut ablation.
- **Stage D Bounded Semantic Deduplication (`BP-11`):** Replaced single-linkage Union-Find (which failed audit due to `58.97%` transitive chaining) with deterministic **earliest-first star-bounded canonical clustering** enforcing `cosine_to_canonical > 0.95` directly against the canonical root (zero transitive chaining) + false-positive safeguards (conflicting canonical classes flagged never silently merged; repetitive telemetry/boilerplate divergence, distinct technical identifiers, materially different body descriptions, and suspicious large clusters flagged).
- **Held-Out Evaluation Slices (`Stage G`):** Pre-freeze v1 slices (`634` held-out non-English across `9` languages; `37` held-out causal linked-duplicate pairs across `9` repos; `0` overlap with protected `train + val_cal`) are preserved under `data/processed/eval_slices/`; `eval_slices_v2/` will be regenerated strictly from `t2_primary_deduped_v2.parquet` upon post-GPU finalization.

---

## 5. Pending Pre-Phase-3 Milestones & Known Limitations

1. **Stage D v2 T4 GPU Embedding Patch/Regen (`BP-11`):** Exact delta audit proved **`136,387` (`59.92%`)** v2 rows are byte-identical to verified v1 embeddings (`9900b162...`) and **`91,245` (`40.08%`)** require T4 GPU re-embedding. Both transfer packages are exported under `data/processed/gpu_handoff_v2/` (`t2_v2_changed_embed_input.parquet` [`21.73 MB`, `~6.6 min` on T4] and `t2_v2_full_embed_input.parquet` [`77.72 MB`, `~16.6 min` on T4]) with notebook `notebooks/garvis_stage_d_v2_bge_t4_embed.ipynb`.
2. **Frozen 2D Orthogonal Splits & Stage G v2 Reconciliation (`BP-05`, `BP-12`, `BP-15`):** `data/splits/frozen_splits.json` is intentionally **NOT YET WRITTEN**; one-command `python -m triage.clean.remediation_finalize --mode delta_patch` will assemble/verify v2 embeddings (32-row stratified `>= 0.98` parity), execute star-bounded dedup, freeze `frozen_splits.json` (+ SHA-256), and regenerate `eval_slices_v2/` immediately after T4 return.
3. **S3 Human Gold Set Re-Annotation (`BP-13`, `BP-14`):** Previous Pass-1 failed independent audit (`149/150` inverted `type -> priority` bijection, batch timestamps, missing Pass-2). Authoritative rubric (`docs/GOLD_ANNOTATION_RUBRIC.md`), fail-closed forensic validator (`python -m triage.eval.gold_set`), and refreshed blank 150-row/50-row sheets (`data/processed/gold_audit_v2/`, zero pre-filled cells, `annotator_id` added) are ready; genuine human Pass-1 completion + mandatory `>= 24`-hour wait + blind Pass-2 completion remain **pending human execution**.
4. **Known Limitations:** Class imbalance (`63.92%` bug vs `7.32%` question) requires Blueprint's inverse-sqrt class weighting and Macro-F1 / worst-repo evaluation; `web_frameworks` depth is thin (`3` admitted repos, `1` `train_only`); `36,284` legacy CPython BPO issues are title-only after removing post-creation migration metadata; GitHub CF5 priority labels are weak supervision targets pending valid S3 Gold Set validation; linked-duplicate eval subset size is modest (`~37` pairs) and will be reported with confidence intervals.
