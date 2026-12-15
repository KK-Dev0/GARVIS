# GARVIS — S2 Candidate Repository Shortlist & Supplemental Screening Report (v2 — Expanded 65-Repo Pool)

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System*  
**Tagline:** *Your Repository. Our Intelligence.*  
**Status:** **DRAFT SHORTLIST ONLY — ZERO ISSUES DOWNLOADED, ZERO AUTHENTICATED GRAPHQL COLLECTION RUN**  
**Aligned Taxonomy:** Approved Scenario 4 `data/label_map.yaml` (`SHA-256: 554AFDDE88A78008EF75EA297EB6C0DFC3B0668BE969F7C766AC79D710D2F28E`, 40 aliases, `help wanted` removed, zero unapproved aliases added)  
**Aligned Temporal Protocol:** Protocol T1 (`docs/TEMPORAL_PROTOCOL_T1.md`, primary horizon `<= 2026-06-03T23:59:59Z`, primary 60d window `2026-04-04T20:01:15Z .. 2026-06-03T23:59:59Z`)  
**Raw Public Metadata Artifacts (Gitignored on `D:`):**
- `data/processed/s2_public_metadata_screening.json` (Pass 1 — preliminary 55 candidates)
- `data/processed/s2_supplemental_screening.json` (Pass 2 — extra label pages, deferred resolution, 10 new candidates, authoritative `LICENSE`/`COPYRIGHT` file inspection)
- `data/processed/s2_consolidated_65_screening.json` (Unified 65-repo audit consolidation)

---

## 1. Supplemental Screening Methodology & Epistemic Separation

This v2 update strengthens the preliminary 55-repository shortlist (`30` included, `10` verified 4/4) through a strictly read-only, metadata-only Pass 2 audit on `2026-12-15`:
1. **Completed full label-catalog pagination (`pages 2–4`)** for all 5 previously truncated (`TR100=Y`) included repositories (`huggingface/transformers`, `pandas-dev/pandas`, `mlflow/mlflow`, `Lightning-AI/pytorch-lightning`, `quarto-dev/quarto-cli`) plus `scikit-learn/scikit-learn` (`page 2`), reaching `still_truncated == false` on all 6.
2. **Resolved all 4 previously deferred repositories** (`opentofu/opentofu`, `nuxt/nuxt`, `asciidoctor/asciidoctor`, and `facebook/docusaurus` → verified HTTP 301 canonical rename to `meta/docusaurus`).
3. **Verified authoritative upstream `LICENSE`/`COPYRIGHT` files** directly via `raw.githubusercontent.com` (`HEAD`) for every repository reporting `NOASSERTION` or `None` in GitHub's API, plus all 10 new candidates.
4. **Screened 10 additional diverse open-source repositories** across all 5 Blueprint domains (`envoyproxy/envoy`, `argoproj/argo-cd`, `qdrant/qdrant`, `gradio-app/gradio`, `gin-gonic/gin`, `encode/django-rest-framework`, `composer/composer`, `Textualize/rich`, `11ty/eleventy` → resolved HTTP 301 canonical rename to `11ty/buildawesome`, `BookStackApp/BookStack`).
5. **100% live label-catalog verification:** All **65 / 65** screened repositories now have verified live GitHub label catalogs matched strictly against approved Scenario 4 `data/label_map.yaml`. Zero issues were downloaded and zero authenticated GraphQL queries were executed.

### Strict Three-Tier Epistemic Labeling Used Throughout This Document
- **[VERIFIED METADATA]:** Live GitHub REST repository attributes (`full_name`, `language`, `stargazers_count`, `open_issues_count`, `has_issues`, `has_discussions`, `archived`, `pushed_at`, SPDX license), complete live label names and verbatim label descriptions, and verbatim upstream `LICENSE`/`COPYRIGHT` file text.
- **[INFERRED SUITABILITY]:** Semantic purity of `documentation` and `question` labels inferred from verbatim GitHub label descriptions; Discussions diversion risk inferred from `has_discussions`; Protocol T1 temporal suitability inferred from current activity (`open_issues_count`, `pushed_at`, maturity).
- **[UNVERIFIED VOLUME ASSUMPTION]:** Exact historical per-class issue counts (`>= 25` docs, `>= 25` questions, `>= 20` all 4 classes), exact `2026-04-04 .. 2026-06-03` Protocol T1 60-day counts, exact bot/empty-body drop rates, and mandatory post-collection 15-title-per-class semantic spot audits. **Issue-volume targets are NOT claimed to be met based on label catalogs alone.**

---

## 2. Pass 2 Task 1 Findings (Truncated Label Pages, Deferred Resolution & License Verification)

### 2.1 Additional Label Pages (`pages 2–4`, All Reached Complete Catalog)
| Repository | Extra Labels Inspected | Still Truncated? | Newly Discovered Scenario 4 Labels (Verbatim Description) | Impact on Shortlist |
|---|---:|:---:|---|---|
| `huggingface/transformers` | +43 (total 143) | No | `Usage`: *"General questions about the library"* | **UPGRADED `3/4 → 4/4` (Tier-1 Anchor, `Disc=N`)** |
| `quarto-dev/quarto-cli` | +39 (total 139) | No | `regression`: *"Functionality that used to work but now is broken."*; `support`: *"a request for support"*; `question`: *"Further information is requested"* | **UPGRADED `3/4 → 4/4` (Explicit `support` + MIT verified)** |
| `Lightning-AI/pytorch-lightning` | +49 (total 149) | No | `question`: *"Further information is requested"* | **UPGRADED `3/4 → 4/4` (Conditional — boilerplate `question`)** |
| `pandas-dev/pandas` | +58 (total 158) | No | `Regression`: *"Functionality that used to work in a prior pandas version"* | Stays clean **`3/4` (`B/F/D`)** |
| `mlflow/mlflow` | +105 (total 205) | No | *(none)* | Stays clean **`3/4` (`B/F/D`)** |
| `scikit-learn/scikit-learn` | +20 (total 120) | No | `Regression`: *""* | Stays **`4/4`** (complete catalog verified) |

### 2.2 Resolution of All 4 Deferred Repositories
| Original Candidate | Canonical Repo (Verified) | Verified Labels (Complete Catalog) | Authoritative License | Decision |
|---|---|---|---|---|
| `opentofu/opentofu` | `opentofu/opentofu` | **4/4**: `bug`, `enhancement`, `documentation`, `question` (*boilerplate*) | **MPL-2.0** (API + `LICENSE` file) | **PROMOTED → `INCLUDE` (Conditional `4/4`)** |
| `asciidoctor/asciidoctor` | `asciidoctor/asciidoctor` | **3/4**: `bug`, `regression`, `enhancement`, `improvement`, `documentation` (`Disc=N`) | **MIT** (verified via `LICENSE` file; API had `NOASSERTION`) | **PROMOTED → `INCLUDE` (`3/4` `B/F/D`)** |
| `facebook/docusaurus` | **`meta/docusaurus`** *(HTTP 301 redirect resolved)* | **3/4**: `bug`, `feature`, `documentation` (explicit custom descriptions; `closed: question` stays properly excluded) | **MIT** (GitHub API) | **PROMOTED → `INCLUDE` (`3/4` `B/F/D`; zero org overlap with `facebook/react`)** |
| `nuxt/nuxt` | `nuxt/nuxt` | **1/4**: `question` only (no Scenario 4 `bug`/`feature`/`docs`) | **MIT** (API + `LICENSE` file) | **MOVED → `REJECT`** |

### 2.3 Authoritative License Verification Summary (`raw.githubusercontent.com/HEAD/...`)
All **39 included candidates** now have **100% verified OSI-approved licenses**:
- `quarto-dev/quarto-cli` (API: `NOASSERTION`): `COPYRIGHT` explicitly states **MIT License** (*"Copyright (C) 2020-2024 Posit Software, PBC — With the exceptions noted below, this code is released under the MIT License"*).
- `asciidoctor/asciidoctor` (API: `NOASSERTION`): `LICENSE` explicitly states **MIT License** (*"Copyright (C) 2012-present Dan Allen, Sarah White, Ryan Waldron..."*).
- `encode/django-rest-framework` (API: `NOASSERTION`): `LICENSE.md` explicitly states **BSD-3-Clause** (*"Copyright © 2011-present, Encode OSS Ltd"*, verified all 3 standard BSD clauses).
- `hashicorp/terraform` (API: `NOASSERTION`, **REJECTED**): `LICENSE` confirms non-OSI **Business Source License (BSL 1.1)** (IBM/HashiCorp), confirming exclusion in favor of MPL-2.0 `opentofu/opentofu`.
- `matplotlib/matplotlib` (API: `None`, **REJECTED**): `LICENSE/LICENSE` is the custom PSF-based Matplotlib License Agreement (still rejected due to missing Scenario 4 `bug` label).

### 2.4 Semantic Investigation of `question` & `documentation` Labels
Inspecting verbatim GitHub label descriptions across all 65 repositories revealed **three distinct semantic tiers** for `question` labels:
1. **Explicit User-Question Semantics (High Confidence — 9 repos among included 4/4 + 4 among included 3/4):** Custom descriptions unambiguously naming user questions or usage support (e.g., `transformers` `Usage`: *"General questions about the library"*; `ray` `question`: *"Just a question :)"*; `vllm` `usage`: *"How to use vllm"*; `uv` `question`: *"Asking for clarification or support"*; `eslint` `question`: *"This issue asks a question about ESLint"*; `jekyll` `support`: *"This is a question about Jekyll's usage."*; `quarto-cli` `support`: *"a request for support"*; `fastapi` `question`: *"Question or problem"*; `pytest` `type: question`: *"general question..."*; `ruff` `question`: *"An issue asking for support or clarification"*; `optuna` `question`: *"Question about Optuna"*; `argo-cd` `question`: *"Issue is a question or reach for support"*).
2. **GitHub Default Boilerplate (`"Further information is requested"`) — Conditional Flag (4 repos among included 4/4):** `Lightning-AI/pytorch-lightning`, `opentofu/opentofu`, `qdrant/qdrant`, and `Textualize/rich` retain untouched GitHub repository-creation defaults on all 4 labels (`"Something isn't working"`, `"New feature or request"`, `"Improvements or additions to documentation"`, `"Further information is requested"`). Unlike `BurntSushi/ripgrep` (where the maintainer explicitly rewrote `question` to *"An issue that is lacking clarity on one or more points"* → **REJECTED**), these 4 repos may use default `question` either for user questions or `needs-more-info`. They are retained as **Conditional `4/4`** subject to mandatory post-collection 15-title verification (and degrade cleanly to `3/4` `B/F/D` if `question` fails semantic spot-audit).
3. **Confirmed Semantic Traps (Rejected Immediately):** `vercel/next.js` (`Improvement` = *"Report possible improvements to make in our documentation"*), `BurntSushi/ripgrep` (`question` = *"lacking clarity"*), `sharkdp/bat` (`question` = boilerplate + missing `feature`), `BookStackApp/BookStack` / `nestjs/nest` / `caddyserver/caddy` (emoji-decorated labels).

---

## 3. Expanded 65-Repository Funnel Summary (`39 INCLUDE / 24 REJECT / 2 DEFER`)

| Blueprint Domain | Screened | **Included** | Rejected | Deferred | Verified `4/4` Included (Explicit / Cond. Boilerplate) | Verified `docs` Included | Verified `question` Included (`Disc=N`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ml_ai` | 14 | **10** | 3 | 1 | **6** (4 / 2) | 9 | 6 (2) |
| `web_frameworks` | 13 | **7** | 6 | 0 | **3** (3 / 0) | 6 | 6 (1) |
| `cli_devtools` | 13 | **7** | 5 | 1 | **4** (3 / 1) | 7 | 6 (1) |
| `docs_heavy` | 14 | **9** | 5 | 0 | **3** (3 / 0) | 9 | 3 (1) |
| `cloud_infra` | 11 | **6** | 5 | 0 | **1** (0 / 1) | 4 | 4 (0) |
| **Total** | **65** | **39** | **24** | **2** | **17 (13 / 4)** | **35** | **25 (5)** |

**Verified Diversity of the 39 `INCLUDE` Candidates:**
- **Languages (7):** Python (`16`), Go (`9`), JavaScript (`5`), Rust (`4`), TypeScript (`2`), Ruby (`2`), Haskell (`1`).
- **Organizations (38 distinct orgs):** Only `astral-sh` appears twice (`astral-sh/ruff`, `astral-sh/uv`); zero orgs exceed 2 repositories across S1 + S2 combined.
- **Licenses:** 100% verified OSI-approved (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `BSD-2-Clause`, `MPL-2.0`, `GPL-2.0`, `GPL-3.0`).

---

## 4. Complete Reassessed Candidate Matrix — Included Repositories (`39 INCLUDE`)

*Epistemic Column Key:* **License / Lang / Stars / Open / Push / Labels / Verbatim Descs / `Disc`** = **[VERIFIED METADATA]**. **Diversion Risk / T1 Suitability / Tier** = **[INFERRED SUITABILITY]**. **Per-Class Volume & 60d Counts** = **[UNVERIFIED VOLUME ASSUMPTION — pending authorized S2 collection]**.

### 4.1 Four-Class (`4/4`) Shortlisted Repositories (`17` Total: `13` Non-Boilerplate + `4` Conditional Boilerplate `Q`)

| # | Repository & URL | Domain / Lang / License | Historical Activity [VERIFIED] | Exact Scenario 4 Labels [VERIFIED] | Verbatim Key Label Descriptions (`D` & `Q`) [VERIFIED] | Discussions Risk & T1 Suitability [INFERRED] | Coverage, Ambiguities & Inclusion Rationale |
|---:|---|---|---|---|---|---|---|
| 1 | `ray-project/ray` (https://github.com/ray-project/ray) | `ml_ai` / Python / Apache-2.0 | 44.5k★ / 3,954 open / `2026-12-15` | `B`: `bug`, `regression`; `F`: `enhancement`; `D`: `docs`; `Q`: `question` | `docs`: *"An issue or change related to documentation"*; `question`: *"Just a question :)"* | **Low** (`Disc=N`) / **High T1** (high open velocity, active Dec 2026) | **4/4 Explicit.** Cleanest ML 4-class anchor; low ambiguity. **INCLUDE (Tier-1 Anchor).** |
| 2 | `huggingface/transformers` (https://github.com/huggingface/transformers) | `ml_ai` / Python / Apache-2.0 | 169.9k★ / 1,209 open / `2026-12-15` | `B`: `bug`; `F`: `Feature request`; `D`: `Documentation`; `Q`: `Usage` *(page 2)* | `Documentation`: *""*; `Usage`: *"General questions about the library"* | **Low** (`Disc=N`, though external HF Forums exist) / **High T1** | **4/4 Explicit (Pass-2 Upgrade).** Verify `Usage` volume under T1 given external HF Forum; check `Documentation` purity. **INCLUDE (Tier-1 Anchor).** |
| 3 | `astral-sh/uv` (https://github.com/astral-sh/uv) | `cli_devtools` / Rust / Apache-2.0 | 93.3k★ / 3,206 open / `2026-12-15` | `B`: `bug`; `F`: `enhancement`; `D`: `documentation`; `Q`: `question` | `documentation`: *"Improvements or additions to documentation"*; `question`: *"Asking for clarification or support"* | **Low** (`Disc=N`) / **Very High T1** (rapid 2026 Rust velocity) | **4/4 Explicit.** Premier Rust CLI anchor; crisp descriptions; strong expected 2026-Q2 volume (unverified). **INCLUDE (Tier-1 Anchor).** |
| 4 | `gohugoio/hugo` (https://github.com/gohugoio/hugo) | `docs_heavy` / Go / Apache-2.0 | 90.7k★ / 243 open / `2026-12-14` | `B`: `Bug`; `F`: `Enhancement`; `D`: `Docs`; `Q`: `Question` | Empty descriptions on all 4 | **Low-Mod** (`Disc=N`, external Discourse forum) / **Moderate T1** | **4/4 Explicit.** Verify `Question` 60d volume (Discourse spillover) and empty descriptions via 15-title audit. **INCLUDE (Tier-1 Anchor).** |
| 5 | `vllm-project/vllm` (https://github.com/vllm-project/vllm) | `ml_ai` / Python / Apache-2.0 | 98.9k★ / 12,680 open / `2026-12-15` | `B`: `bug`; `F`: `feature request`; `D`: `documentation`; `Q`: `usage` | `documentation`: *"Improvements or additions to documentation"*; `usage`: *"How to use vllm"* | **Moderate** (`Disc=Y`) / **Very High T1** (`12.7k` open velocity) | **4/4 Explicit.** Explicit `usage` semantics; watch stale/bot ratio during collection. **INCLUDE (Tier-1 Anchor).** |
| 6 | `eslint/eslint` (https://github.com/eslint/eslint) | `cli_devtools` / JS / MIT | 27.7k★ / 157 open / `2026-12-15` | `B`: `bug`, `regression`; `F`: `enhancement`, `feature`; `D`: `documentation`; `Q`: `question` | `documentation`: *"Relates to ESLint's documentation"*; `question`: *"This issue asks a question about ESLint"* | **Moderate-High** (`Disc=Y`) / **Moderate T1** (tight backlog) | **4/4 Explicit.** Textbook custom label descriptions across all 4 classes. **INCLUDE (Tier-1 Anchor).** |
| 7 | `quarto-dev/quarto-cli` (https://github.com/quarto-dev/quarto-cli) | `docs_heavy` / JS / **MIT** *(verified `COPYRIGHT`)* | 6.3k★ / 1,983 open / `2026-12-15` | `B`: `bug`, `regression`; `F`: `enhancement`; `D`: `documentation`; `Q`: `support`, `question` *(page 2)* | `documentation`: *"Doc improvements & quarto-web"*; `support`: *"a request for support"*; `question`: *boilerplate* | **Moderate** (`Disc=Y`) / **High T1** (`1,983` open) | **4/4 Explicit (Pass-2 Upgrade).** Explicit `support` confirms real Q semantics; spot-audit `question` boilerplate separately. **INCLUDE (Tier-1).** |
| 8 | `jekyll/jekyll` (https://github.com/jekyll/jekyll) | `docs_heavy` / Ruby / MIT | 51.8k★ / 307 open / `2026-12-15` | `B`: `bug`, `regression`; `F`: `enhancement`, `feature`; `D`: `documentation`; `Q`: `support` | `documentation`: *""*; `support`: *"This is a question about Jekyll's usage."* | **Moderate-High** (`Disc=Y`) / **Low-Mod T1** (mature project) | **4/4 Explicit.** Adds Ruby diversity + unambiguous `support` semantics; check 60d velocity. **INCLUDE (High).** |
| 9 | `fastapi/fastapi` (https://github.com/fastapi/fastapi) | `web_frameworks` / Python / MIT | 105.4k★ / 44 open / `2026-12-15` | `B`: `bug`; `F`: `enhancement`, `feature`; `D`: `docs`; `Q`: `question` | `docs`: *"Documentation about how to use FastAPI"*; `question`: *"Question or problem"* | **High** (`Disc=Y` heavily used for Q) / **Moderate T1** | **4/4 Explicit.** Huge historical `question` corpus; recent 60d `question` volume on Issues may be low due to Discussions. **INCLUDE (High).** |
| 10 | `scikit-learn/scikit-learn` (https://github.com/scikit-learn/scikit-learn) | `ml_ai` / Python / BSD-3-Clause | 68.5k★ / 2,189 open / `2026-12-15` | `B`: `Bug`, `Regression`; `F`: `Enhancement`, `New Feature`; `D`: `Documentation`; `Q`: `Question` | Empty descriptions on all 6 | **Moderate-High** (`Disc=Y`) / **High T1** (`2,189` open) | **4/4 Explicit.** Core classic ML benchmark; empty descriptions require standard 15-title audit. **INCLUDE (High).** |
| 11 | `expressjs/express` (https://github.com/expressjs/express) | `web_frameworks` / JS / MIT | 69.7k★ / 266 open / `2026-12-01` | `B`: `bug`; `F`: `enhancement`; `D`: `docs`; `Q`: `question` | `docs`: *"Documentations issues"*; `question`: *""* | **Moderate** (`Disc=Y`) / **Low-Mod T1** | **4/4 Explicit.** Clean JS backend framework; verify 60d volume & `question` purity. **INCLUDE (High).** |
| 12 | `encode/django-rest-framework` (https://github.com/encode/django-rest-framework) | `web_frameworks` / Python / **BSD-3-Clause** *(verified `LICENSE.md`)* | 30.3k★ / 65 open / `2026-12-09` | `B`: `Bug`, `Regression`; `F`: `Enhancement`, `Feature`; `D`: `Documentation`; `Q`: `Usage` | Empty descriptions on all 6 | **Moderate** (`Disc=Y`) / **Low-Mod T1** (mature, 65 open) | **4/4 Explicit (Pass-2 New).** Strong historical 4-class Python web repo; verify 2026-Q2 activity & `Usage` titles. **INCLUDE (High).** |
| 13 | `junegunn/fzf` (https://github.com/junegunn/fzf) | `cli_devtools` / Go / MIT | 84.9k★ / 335 open / `2026-12-14` | `B`: `bug`; `F`: `enhancement`, `feature`; `D`: `docs`; `Q`: `question` | `docs`: *"Documentation"*; `question`: *"Question or discussion"* | **Moderate** (`Disc=Y`) / **Moderate T1** | **4/4 Explicit.** Pure Go CLI tool; verify `question` does not drift heavily into design debates. **INCLUDE (High).** |
| 14 | `Lightning-AI/pytorch-lightning` (https://github.com/Lightning-AI/pytorch-lightning) | `ml_ai` / Python / Apache-2.0 | 31.5k★ / 1,279 open / `2026-12-14` | `B`: `bug`; `F`: `feature`; `D`: `docs`; `Q`: `question` *(page 2)* | `docs`: *"Documentation related"*; `question`: *"Further information is requested"* *(boilerplate)* | **Moderate** (`Disc=Y`) / **High T1** (`1,279` open) | **4/4 Conditional (Pass-2 Upgrade).** Boilerplate `question` requires mandatory 15-title audit; degrades cleanly to 3/4 `B/F/D` if `Q` fails. **INCLUDE (Conditional 4/4).** |
| 15 | `qdrant/qdrant` (https://github.com/qdrant/qdrant) | `ml_ai` / Rust / Apache-2.0 | 36.1k★ / 964 open / `2026-12-15` | `B`: `bug`; `F`: `enhancement`; `D`: `documentation`; `Q`: `question` | `documentation`: *"Improvements or additions to documentation"*; `question`: *"Further information is requested"* *(boilerplate)* | **Moderate** (`Disc=Y`) / **High T1** (active Rust vector DB) | **4/4 Conditional (Pass-2 New).** Adds Rust ML/vector-DB diversity; mandatory 15-title audit on boilerplate `question`. **INCLUDE (Conditional 4/4).** |
| 16 | `Textualize/rich` (https://github.com/Textualize/rich) | `cli_devtools` / Python / MIT | 58.1k★ / 419 open / `2026-12-14` | `B`: `bug`; `F`: `enhancement`; `D`: `documentation`; `Q`: `question` | `documentation`: *"Improvements or additions to documentation"*; `question`: *"Further information is requested"* *(boilerplate)* | **Moderate** (`Disc=Y`) / **Moderate T1** | **4/4 Conditional (Pass-2 New).** Clean Python CLI library; mandatory 15-title audit on boilerplate `question`. **INCLUDE (Conditional 4/4).** |
| 17 | `opentofu/opentofu` (https://github.com/opentofu/opentofu) | `cloud_infra` / Go / **MPL-2.0** *(verified `LICENSE`)* | 31.2k★ / 391 open / `2026-12-15` | `B`: `bug`; `F`: `enhancement`; `D`: `documentation`; `Q`: `question` | `documentation`: *"Improvements or additions to documentation"*; `question`: *"Further information is requested"* *(boilerplate)* | **Moderate** (`Disc=Y`) / **High T1** (active IaC fork) | **4/4 Conditional (Pass-2 Promoted).** OSI-clean replacement for BSL Terraform; mandatory 15-title audit on boilerplate `question`. **INCLUDE (Conditional 4/4).** |

### 4.2 Three-Class (`3/4`) Shortlisted Repositories (`22` Total: `18` `B/F/D` or `B/D/Q`, plus `4` `B/F/Q`)

| # | Repository & URL | Domain / Lang / License | Historical Activity [VERIFIED] | Exact Scenario 4 Labels [VERIFIED] | Key Descriptions (`D` / `Q`) & `Disc` Risk [VERIFIED / INFERRED] | T1 Suitability, Ambiguities & Rationale |
|---:|---|---|---|---|---|---|
| 18 | `pandas-dev/pandas` (https://github.com/pandas-dev/pandas) | `ml_ai` / Python / BSD-3-Clause | 50.8k★ / 1,776 open / `2026-12-15` | `B`: `Bug`, `Regression`; `F`: `Enhancement`; `D`: `Docs` (`Q=0`) | `Docs`: *""*; **`Disc=N`** | **High T1.** Complete catalog verified (158 labels); strong expected `Docs` volume (unverified). **INCLUDE (`3/4` `B/F/D`).** |
| 19 | `scipy/scipy` (https://github.com/scipy/scipy) | `ml_ai` / Python / BSD-3-Clause | 15.3k★ / 1,962 open / `2026-12-15` | `B`: `defect`; `F`: `enhancement`; `D`: `Documentation` (`Q=0`) | `Documentation`: *"Issues related to the SciPy documentation"*; **`Disc=N`** | **High T1.** Crisp descriptions; exercises canonical `defect`. **INCLUDE (`3/4` `B/F/D`).** |
| 20 | `mlflow/mlflow` (https://github.com/mlflow/mlflow) | `ml_ai` / Python / Apache-2.0 | 29.2k★ / 1,833 open / `2026-12-15` | `B`: `bug`; `F`: `enhancement`; `D`: `docs`, `documentation` (`Q=0`) | Empty descriptions on `docs`/`documentation`; `Disc=Y` | **High T1.** Complete 205-label catalog verified; check `docs` vs co-existing excluded `area/docs` on spot audit. **INCLUDE (`3/4` `B/F/D`).** |
| 21 | `optuna/optuna` (https://github.com/optuna/optuna) | `ml_ai` / Python / MIT | 15.2k★ / 41 open / `2026-12-11` | `B`: `bug`; `F`: `enhancement`, `feature`; `Q`: `question` (`D=0`) | `question`: *"Question about Optuna"*; `Disc=Y` | **Moderate T1.** Crisp `question` semantics; verify 60d count given tight open backlog (41). **INCLUDE (`3/4` `B/F/Q`).** |
| 22 | `pallets/flask` (https://github.com/pallets/flask) | `web_frameworks` / Python / BSD-3-Clause | 73.6k★ / 4 open / `2026-10-30` | `B`: `bug`; `D`: `docs`; `Q`: `question` (`F=0`) | Empty descriptions; **`Disc=N`** | **Low-Mod T1.** Clean closed-issue tracker (`other_notable=[]`); low recent churn risk. **INCLUDE (`3/4` `B/D/Q`, `Disc=N`).** |
| 23 | `sveltejs/svelte` (https://github.com/sveltejs/svelte) | `web_frameworks` / JS / MIT | 90.2k★ / 985 open / `2026-12-15` | `B`: `bug`; `F`: `feature`, `feature request`; `D`: `documentation` (`Q=0`) | Empty descriptions; `Disc=Y` | **High T1.** Active Svelte 5 velocity; clean `B/F/D`. **INCLUDE (`3/4` `B/F/D`).** |
| 24 | `remix-run/react-router` (https://github.com/remix-run/react-router) | `web_frameworks` / TS / MIT | 56.7k★ / 184 open / `2026-12-15` | `B`: `bug`; `D`: `docs`; `Q`: `support` (`F=0`) | Empty descriptions on `docs`/`support`; `Disc=Y` | **Moderate T1.** Spot-audit `support` to verify genuine user questions (not bug redirects). **INCLUDE (Conditional `3/4` `B/D/Q`).** |
| 25 | `gin-gonic/gin` (https://github.com/gin-gonic/gin) | `web_frameworks` / Go / MIT | 89.7k★ / 849 open / `2026-12-14` | `B`: `type/bug`; `F`: `enhancement`, `feature`; `Q`: `question` (`D=0`) | `type/bug`: *"Found something you weren't expecting?..."*; `question`: *""*; `Disc=Y` | **Moderate-High T1 (Pass-2 New).** Go web framework exercising Tier A1 `type/bug`; audit `question` purity. **INCLUDE (`3/4` `B/F/Q`).** |
| 26 | `astral-sh/ruff` (https://github.com/astral-sh/ruff) | `cli_devtools` / Rust / MIT | 51.9k★ / 2,356 open / `2026-12-15` | `B`: `bug`; `D`: `documentation`; `Q`: `question` (`F=0`) | `documentation`: *"Improvements or additions to public-facing documentation"*; `question`: *"An issue asking for support or clarification"*; `Disc=Y` | **Very High T1.** 2nd (final) `astral-sh` repo; crisp `D` & `Q` descriptions; strong 2026 activity. **INCLUDE (`3/4` `B/D/Q`).** |
| 27 | `pytest-dev/pytest` (https://github.com/pytest-dev/pytest) | `cli_devtools` / Python / MIT | 14.9k★ / 998 open / `2026-12-15` | `B`: `type: bug`; `D`: `type: docs`; `Q`: `type: question` (`F=0`) | `type: docs`: *"documentation improvement..."*; `type: question`: *"general question..."*; `Disc=Y` | **High T1.** Zero semantic ambiguity; exercises `type: *` namespace cleanly. **INCLUDE (`3/4` `B/D/Q`).** |
| 28 | `cli/cli` (https://github.com/cli/cli) | `cli_devtools` / Go / MIT | 47.6k★ / 1,178 open / `2026-12-15` | `B`: `bug`; `F`: `enhancement`; `D`: `docs` (`Q=0`) | `enhancement`: *"a request to improve CLI"*; `docs`: *""*; `Disc=Y` | **High T1.** Official GitHub CLI; clean Go `B/F/D`. **INCLUDE (`3/4` `B/F/D`).** |
| 29 | `asciidoctor/asciidoctor` (https://github.com/asciidoctor/asciidoctor) | `docs_heavy` / Ruby / **MIT** *(verified `LICENSE`)* | 5.2k★ / 645 open / `2026-12-13` | `B`: `bug`, `regression`; `F`: `enhancement`, `improvement`; `D`: `documentation` (`Q=0`) | `documentation`: *"Improvements or fixes to documentation, including generation enhancements"*; **`Disc=N`** | **Moderate T1 (Pass-2 Promoted).** Textbook custom descriptions across all 5 labels; adds Ruby publishing diversity. **INCLUDE (`3/4` `B/F/D`).** |
| 30 | `meta/docusaurus` *(formerly `facebook/docusaurus`)* (https://github.com/meta/docusaurus) | `docs_heavy` / TS / MIT | 66.9k★ / 468 open / `2026-12-15` | `B`: `bug`; `F`: `feature`; `D`: `documentation` (`Q=0`) | `documentation`: *"The issue is related to the documentation of Docusaurus"*; `Disc=Y` | **High T1 (Pass-2 Promoted).** Crisp descriptions; zero org overlap with `facebook/react`; `closed: question` stays excluded. **INCLUDE (`3/4` `B/F/D`).** |
| 31 | `mkdocs/mkdocs` (https://github.com/mkdocs/mkdocs) | `docs_heavy` / Python / BSD-2-Clause | 22.6k★ / 182 open / `2026-12-15` | `B`: `Bug`; `F`: `Enhancement`; `D`: `Documentation` (`Q=0`) | Empty descriptions; `Disc=Y` | **Low-Mod T1.** Multi-class Python docs generator; verify 60d velocity during S2 audit. **INCLUDE (`3/4` `B/F/D`).** |
| 32 | `jgm/pandoc` (https://github.com/jgm/pandoc) | `docs_heavy` / Haskell / GPL-2.0 | 47.3k★ / 1,064 open / `2026-12-15` | `B`: `bug`, `regression`; `F`: `enhancement`; `D`: `docs` (`Q=0`) | Empty descriptions; `Disc=Y` | **High T1.** Adds Haskell & document-conversion diversity; strong backlog. **INCLUDE (`3/4` `B/F/D`).** |
| 33 | `typst/typst` (https://github.com/typst/typst) | `docs_heavy` / Rust / Apache-2.0 | 57.9k★ / 1,386 open / `2026-12-14` | `B`: `bug`, `crash`, `regression`; `F`: `feature request`; `D`: `docs` (`Q=0`) | `docs`: *"Improvements or additions to documentation's content"*; `Disc=Y` | **Very High T1.** Rapid 2026 Rust velocity (`1,386` open) + crystal-clear descriptions. **INCLUDE (`3/4` `B/F/D`).** |
| 34 | `11ty/buildawesome` *(formerly `11ty/eleventy`)* (https://github.com/11ty/buildawesome) | `docs_heavy` / JS / MIT | 20.1k★ / 17 open / `2026-12-15` | `B`: `bug`, `regression`; `F`: `enhancement`; `D`: `documentation` (`Q=0`) | `regression`: *"Worked in a previous minor version"*; `documentation`: *""*; `Disc=Y` | **Low-Mod T1 (Pass-2 New).** Active commits (`2026-12-15`), small open backlog (17); check historical + 60d counts on collection. **INCLUDE (`3/4` `B/F/D`).** |
| 35 | `prometheus/prometheus` (https://github.com/prometheus/prometheus) | `cloud_infra` / Go / Apache-2.0 | 68.4k★ / 1,234 open / `2026-12-15` | `B`: `kind/bug`; `F`: `kind/enhancement`, `kind/feature`; `Q`: `kind/question` (`D=0`) | Empty descriptions; `Disc=Y` | **High T1.** Clean CNCF `kind/*` Tier A1 coverage; spot-audit `kind/question`. **INCLUDE (`3/4` `B/F/Q`).** |
| 36 | `argoproj/argo-cd` (https://github.com/argoproj/argo-cd) | `cloud_infra` / Go / Apache-2.0 | 24.8k★ / 4,525 open / `2026-12-15` | `B`: `bug`, `regression`; `F`: `enhancement`; `Q`: `question` (`D=0`) | `question`: *"Issue is a question or reach for support"*; `Disc=Y` | **Very High T1 (Pass-2 New).** Massive open velocity (`4,525`) + explicit `question` description! **INCLUDE (`3/4` `B/F/Q`).** |
| 37 | `helm/helm` (https://github.com/helm/helm) | `cloud_infra` / Go / Apache-2.0 | 30.8k★ / 576 open / `2026-12-15` | `B`: `bug`; `F`: `feature`; `D`: `docs` (`Q=0`) | `bug`: *"Categorizes issue or PR as related to a bug"*; `docs`: *""*; **`Disc=N`** | **Moderate-High T1.** Clean CNCF `B/F/D`; PRs filtered via `__typename=="Issue"`. **INCLUDE (`3/4` `B/F/D`).** |
| 38 | `ansible/ansible` (https://github.com/ansible/ansible) | `cloud_infra` / Python / GPL-3.0 | 71.7k★ / 919 open / `2026-12-15` | `B`: `bug`; `F`: `feature`; `D`: `docs` (`Q=0`) | `docs`: *"This issue/PR relates to or includes documentation"*; **`Disc=N`** | **High T1.** Spot-audit `docs` co-occurrence with `bug`/`feature`. **INCLUDE (`3/4` `B/F/D`).** |
| 39 | `cert-manager/cert-manager` (https://github.com/cert-manager/cert-manager) | `cloud_infra` / Go / Apache-2.0 | 14.2k★ / 280 open / `2026-12-15` | `B`: `kind/bug`; `F`: `kind/feature`; `D`: `kind/documentation` (`Q=0`) | `kind/documentation`: *"Categorizes issue or PR as related to documentation"*; `Disc=Y` | **Moderate T1.** Clean CNCF `kind/*`; excludes `kind/support`. **INCLUDE (`3/4` `B/F/D`).** |

---

## 5. Rejected (`24`) & Deferred (`2`) Candidates — Complete Audit Trail

### 5.1 Rejected Candidates (`24` Repositories)
| # | Repository & URL | Domain | Lang / License / Stars | Scenario 4 Match | Concrete Empirical Rejection Rationale [VERIFIED] |
|---:|---|---|---|---:|---|
| 40 | `vercel/next.js` (https://github.com/vercel/next.js) | `web_frameworks` | JS / MIT / 144.0k★ | 3/4 *(trap)* | Verbatim `[Improvement]` = *"Report possible improvements to make in our documentation"* (mislabels docs as `feature`). |
| 41 | `BurntSushi/ripgrep` (https://github.com/BurntSushi/ripgrep) | `cli_devtools` | Rust / Unlicense / 71.0k★ | 3/4 *(trap)* | Verbatim `[question]` = *"An issue that is lacking clarity on one or more points"* (`needs-more-info` workflow tag). |
| 42 | `sharkdp/bat` (https://github.com/sharkdp/bat) | `cli_devtools` | Rust / Apache-2.0 / 61.8k★ | 3/4 *(trap)* | Boilerplate `[question]` + unmapped hyphenated `feature-request` (`0` features). |
| 43 | `hashicorp/terraform` (https://github.com/hashicorp/terraform) | `cloud_infra` | Go / **BSL 1.1** *(verified `LICENSE`)* / 50.5k★ | 3/4 | Non-OSI source-available BSL 1.1; cleanly replaced by MPL-2.0 `opentofu/opentofu`. |
| 44 | `traefik/traefik` (https://github.com/traefik/traefik) | `cloud_infra` | Go / MIT / 66.0k★ | 3/4 *(no bug)* | Uses `kind/bug/confirmed` (`0` Scenario 4 bugs) + `area/documentation`. |
| 45 | `keras-team/keras` (https://github.com/keras-team/keras) | `ml_ai` | Python / Apache-2.0 / 64.5k★ | 0/4 | No-space `type:Bug`/`type:docs`/`type:feature`/`type:support`. |
| 46 | `matplotlib/matplotlib` (https://github.com/matplotlib/matplotlib) | `ml_ai` | Python / Custom PSF / 23.6k★ | 2/4 | Zero Scenario 4 `bug` label on page 1 + fragmented `Documentation: *` labels. |
| 47 | `gradio-app/gradio` (https://github.com/gradio-app/gradio) | `ml_ai` | Python / Apache-2.0 / 44.3k★ | 2/4 | *(Pass-2 New)* Only `bug`/`Regression` + `enhancement`; uses unmapped `docs/website`, no `question`. |
| 48 | `angular/angular` (https://github.com/angular/angular) | `web_frameworks` | TS / MIT / 101.6k★ | 1/4 | Uses excluded component tag `area: docs`. |
| 49 | `nestjs/nest` (https://github.com/nestjs/nest) | `web_frameworks` | TS / MIT / 77.2k★ | 0/4 | Emoji-suffixed labels (`type: bug :sob:`, `type: docs :page_facing_up:`). |
| 50 | `spring-projects/spring-boot` (https://github.com/spring-projects/spring-boot) | `web_frameworks` | Java / Apache-2.0 / 81.9k★ | 1/4 | Uses excluded `type: documentation`, `type: enhancement`, no `question`. |
| 51 | `symfony/symfony` (https://github.com/symfony/symfony) | `web_frameworks` | PHP / MIT / 31.5k★ | 2/4 | `Bug` + `Enhancement`/`Feature` only; zero `docs`/`question`. |
| 52 | `nuxt/nuxt` (https://github.com/nuxt/nuxt) | `web_frameworks` | TS / MIT / 61.1k★ | 1/4 | *(Pass-2 Resolved)* Only `question` matched across complete label catalog (`0` `B/F/D`). |
| 53 | `prettier/prettier` (https://github.com/prettier/prettier) | `cli_devtools` | JS / MIT / 52.8k★ | 0/4 | No-space `type:docs` and `area:*` component tags. |
| 54 | `neovim/neovim` (https://github.com/neovim/neovim) | `cli_devtools` | Vim/C / Apache-2.0* / 104.3k★ | 1/4 | Uses unmapped `bug-crash`/`bug-regression` and rejected `closed:question`. |
| 55 | `composer/composer` (https://github.com/composer/composer) | `cli_devtools` | PHP / MIT / 29.6k★ | 2/4 | *(Pass-2 New)* `Bug` + `Feature` only; zero `docs`/`question` labels. |
| 56 | `sphinx-doc/sphinx` (https://github.com/sphinx-doc/sphinx) | `docs_heavy` | Python / BSD / 8.1k★ | 0/4 | No-space `type:bug`/`type:docs`/`type:enhancement`. |
| 57 | `squidfunk/mkdocs-material` (https://github.com/squidfunk/mkdocs-material) | `docs_heavy` | Python / MIT / 27.7k★ | 2/4 | Uses unmapped `change request`/`needs help`; only 2 open issues. |
| 58 | `storybookjs/storybook` (https://github.com/storybookjs/storybook) | `docs_heavy` | TS / MIT / 92.0k★ | 1/4 | Uses component tag `addon: docs`. |
| 59 | `mermaid-js/mermaid` (https://github.com/mermaid-js/mermaid) | `docs_heavy` | TS / MIT / 91.5k★ | 1/4 | Uses excluded component tag `Area: Documentation`. |
| 60 | `BookStackApp/BookStack` (https://github.com/BookStackApp/BookStack) | `docs_heavy` | PHP / MIT / 19.2k★ | 0/4 | *(Pass-2 New)* Emoji-prefixed labels (`:bug: Bug`, `:book: Docs Update`, `:question: Question`, `:dog2: Support`). |
| 61 | `grafana/grafana` (https://github.com/grafana/grafana) | `cloud_infra` | Go / **AGPL-3.0** / 78.6k★ | 0/4 | AGPL-3.0 license + component-only `area/docs` schema. |
| 62 | `caddyserver/caddy` (https://github.com/caddyserver/caddy) | `cloud_infra` | Go / Apache-2.0 / 80.1k★ | 0/4 | Emoji-suffixed labels (`bug :lady_beetle:`, `documentation :books:`, `question :grey_question:`). |
| 63 | `envoyproxy/envoy` (https://github.com/envoyproxy/envoy) | `cloud_infra` | C++ / Apache-2.0 / 29.4k★ | 1/4 | *(Pass-2 New)* `bug` only; uses excluded `area/docs` component namespace. |

### 5.2 Deferred Candidates (`2` Repositories)
| # | Repository & URL | Domain | Lang / License / Stars | Concrete Deferral Rationale [VERIFIED] |
|---:|---|---|---|---|
| 64 | `langchain-ai/langchain` (https://github.com/langchain-ai/langchain) | `ml_ai` | Python / MIT / 150.8k★ | Clean `bug`, `feature request`, `documentation`, **but** `[feature]` desc explicitly warns *"For PRs that implement a new feature; NOT A FEATURE REQUEST."* Hold as reserve pending verification of zero non-PR misuse. |
| 65 | `pydantic/pydantic` (https://github.com/pydantic/pydantic) | `cli_devtools` | Python / MIT / 29.9k★ | Clean `feature request`, `documentation`, `question`, **but** splits bugs into `bug V1`/`bug V2` (`0` Scenario 4 `bug` matches). Hold as reserve only if a `bug`-absent `D/Q` supplement is ever needed. |

---

## 6. Quantitative Target Assessment (Task 4 — Label-Catalog Verified vs. Unverified Volumes)

| Quantitative Target | Expanded Shortlist Result **[VERIFIED METADATA]** | Safety Buffer vs. Target | Volume Verification Status **[UNVERIFIED ASSUMPTION]** | Verdict |
|---|---|---:|---|---|
| **At least 16 plausible four-class (`4/4`) repos** | **`17` verified `4/4` candidates** (`13` non-boilerplate + `4` conditional boilerplate `question`) across all 5 Blueprint domains | **1.06×** (`17` vs `16`; `1.21×–1.42×` vs final `12–14` target) | Historical `>= 20`/class & T1 60d counts unverified until S2 collection | **TARGET MET AT METADATA LEVEL** *(tight buffer if all 4 boilerplate `Q` repos fail spot audit -> `13` non-boilerplate remains inside `12–14`)* |
| **At least 13 plausible `documentation`-bearing repos** | **`35` verified `docs`-label candidates** across all 5 domains (`ml_ai: 9`, `docs_heavy: 9`, `cli_devtools: 7`, `web_frameworks: 6`, `cloud_infra: 4`) | **2.69×** (`35` vs `13`) | Historical `>= 25` docs & T1 60d counts unverified | **STRONG BUFFER AT METADATA LEVEL** |
| **At least 10 plausible explicit-`question` repos** | **`25` verified `question`/`support`/`usage` candidates** (`21` non-boilerplate + `4` conditional boilerplate; **`5` with `has_discussions=False`**) | **2.50×** (`25` vs `10`) | Historical `>= 25` questions & T1 60d counts unverified (`20/25` have `Disc=Y`) | **STRONG BUFFER AT METADATA LEVEL** *(monitor Discussions diversion on 60d T1 window)* |
| **Sufficient backups to yield `25–35` validated S2 repos** | **`39` included candidates** (+ `2` deferred reserves) across 38 distinct orgs, 7 languages, 100% OSI licenses | Survives **10%–36% post-collection attrition** (`39 → 25..35`) | Post-collection volume, dedupe, and 15-title audits pending | **READY FOR AUTHORIZED PILOT / FULL S2 COLLECTION** |

**Explicit Non-Fabrication Statement:** None of the per-class issue-count thresholds (`>= 25` docs, `>= 25` questions, `>= 20` per class, or `>= 150–220` trailing-60-day Protocol T1 issues) are claimed to be satisfied yet. Metadata screening confirms **taxonomy compatibility, license hygiene, domain/language diversity, and absence of known label-description traps**; actual volume and semantic-drift verification occur strictly during post-collection auditing.

---

## 7. Remaining Risks & Recommended Execution Sequence Upon Approval

1. **Boilerplate `question` Risk (`4` of `17` `4/4` candidates):** `Lightning-AI/pytorch-lightning`, `opentofu/opentofu`, `qdrant/qdrant`, and `Textualize/rich` carry untouched GitHub boilerplate (`"Further information is requested"`). During post-collection auditing, enforce the mandatory 15-title check on their `question` rows before retaining them as 4-class repos.
2. **GitHub Discussions Question Diversion in `2026-04-04 .. 2026-06-03`:** Only `5` of the `25` explicit-`question` candidates (`ray-project/ray`, `huggingface/transformers`, `astral-sh/uv`, `gohugoio/hugo`, `pallets/flask`) have `has_discussions == false`. Prioritizing these 5 + high-velocity `vllm`, `argo-cd`, `ruff`, `quarto-cli`, `scikit-learn`, `gin`, and `qdrant` first during collection will immediately measure real Protocol T1 60-day `question` yield.
3. **Cloud-Infra 4/4 Concentration:** Only `1` of the `17` `4/4` repos (`opentofu/opentofu`, conditional boilerplate `Q`) is in `cloud_infra` (though `cloud_infra` has `6` clean `3/4` repos covering all 4 classes across the domain: `prometheus`, `argo-cd`, `helm`, `ansible`, `cert-manager`).
4. **Recommended Collection Strategy Once Authorized:** Run a **staged, read-only, checkpointed GraphQL v4 collection** (strictly respecting `HardenedGitHubClient`, C4+C7 read-only invariants, and Protocol T1):
   - **Wave 1 (17 `4/4` Candidates First):** Collect all 17 four-class candidates first, run the automated cleaning + conflict + Protocol T1 60-day audit + 15-title-per-class spot audit to measure exact 4-class and 60d `question`/`documentation` yield.
   - **Wave 2 (Remaining 22 `3/4` Candidates, Prioritizing `B/F/D` and `B/D/Q`):** Collect the needed subset to hit `25–35` validated S2 repositories (`38–48` combined S1 + S2 multi-class repos) with balanced domain representation before running unified `embedder.py` near-deduplication and freezing Protocol T1 splits.
