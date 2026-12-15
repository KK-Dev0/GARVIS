# GARVIS — S2 Candidate Repository Shortlist & Screening Methodology (Draft)

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System*  
**Tagline:** *Your Repository. Our Intelligence.*  
**Status:** **DRAFT ONLY — NO ISSUES DOWNLOADED, NO AUTHENTICATED GRAPHQL COLLECTION RUN**  
**Aligned Taxonomy:** Approved Scenario 4 `data/label_map.yaml` (`SHA-256: 554AFDDE88A78008EF75EA297EB6C0DFC3B0668BE969F7C766AC79D710D2F28E`, 40 aliases, `help wanted` removed)  
**Aligned Temporal Protocol:** Protocol T1 (`docs/TEMPORAL_PROTOCOL_T1.md`, primary horizon `<= 2026-06-03T23:59:59Z`, primary 60d window `2026-04-04T20:01:15Z .. 2026-06-03T23:59:59Z`)  
**Raw Public Metadata Capture (Gitignored):** `data/processed/s2_public_metadata_screening.json`

---

## 1. Screening Methodology & Epistemic Boundaries

### 1.1 Strict Separation of Verified Facts vs. Unverified Estimates
To avoid fabricating statistics or guessing label vocabularies while honoring the prohibition against downloading issues or running authenticated GraphQL queries:
- **Verified Facts (Measured Live via Unauthenticated Public GitHub REST Metadata ONLY on `2026-12-15`):**
  - Repository existence, URL, primary language, star count, open issue/PR count, `has_issues`, `has_discussions`, `archived`, `pushed_at`, and SPDX license (`GET /search/repositories`, 9 batched unauthenticated calls).
  - Exact public label catalog (page 1, up to 100 labels alphabetically) and verbatim GitHub label descriptions (`GET /repos/{owner}/{repo}/labels?per_page=100`, 51 successful unauthenticated calls before the `60 req/hr` unauthenticated core rate limit was reached; 1 repo returned HTTP `301`, 3 repos hit HTTP `403` at `remaining=0`).
  - Exact programmatic matching of each repository's live label catalog against the approved Scenario 4 `data/label_map.yaml`.
- **Unverified Estimates / Pending Post-Collection Verification (Explicitly Marked Throughout):**
  - Exact historical per-class issue counts (`>= 25` docs, `>= 25` questions, `>= 20` all 4 classes) **cannot be known** without issue collection.
  - Exact trailing-60-day counts inside Protocol T1's synchronized window (`2026-04-04` to `2026-06-03`) **cannot be verified** without authorized GraphQL collection.
  - Actual issue-title semantic drift (mandatory 15-title-per-class spot audit) **must be verified** after collection before admitting any S2 repository into `data/splits/frozen_splits.json`.

### 1.2 Hard Screening Rules (Anti-Gaming Policy)
Candidates were evaluated against six non-negotiable gates; repositories were **never** included merely to inflate minority-class counts:
1. **Zero S1 overlap & org diversity cap:** Zero overlap with the 17 S1 repositories; at most 2 repositories per GitHub organization across S1 + S2 combined.
2. **Strict Scenario 4 label compatibility:** Must match `>= 3` canonical classes under exact `data/label_map.yaml` (no unapproved aliases, no emoji-suffixed labels, no no-space `type:bug`/`type:docs` variants, no component/area/SIG tags).
3. **Label-description semantic purity:** Any repository whose live GitHub label description reveals non-canonical semantics is **REJECTED** immediately (this empirically caught and eliminated `vercel/next.js`, `BurntSushi/ripgrep`, `sharkdp/bat`, and flagged `langchain-ai/langchain`).
4. **OSI-compatible license hygiene:** Reject or defer AGPL-3.0 (`grafana/grafana`) and non-OSI BSL 1.1 (`hashicorp/terraform`).
5. **Active maintenance:** Non-archived, active recent commits (`pushed_at` in late 2026), active GitHub Issues tracker (`has_issues == true`).
6. **Discussions diversion awareness:** Repositories with `has_discussions == true` are flagged explicitly because modern user questions may migrate out of GitHub Issues into Discussions, lowering trailing-60-day `question` yield.

---

## 2. Screening Funnel Summary (55 Screened → 30 Included / 19 Rejected / 6 Deferred)

| Blueprint Domain | Screened | **Included (Draft)** | Rejected | Deferred (Needs Follow-Up) | Verified 4/4 Labels Among Included | Verified `docs` Label Among Included | Verified `question` Label Among Included |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ml_ai` | 12 | **9** | 2 | 1 | 3 | 8 | 4 |
| `web_frameworks` | 11 | **5** | 5 | 1 | 2 | 5 | 4 |
| `cli_devtools` | 11 | **6** | 4 | 1 | 3 | 6 | 5 |
| `docs_heavy` | 12 | **6** | 4 | 2 | 2 | 6 | 2 |
| `cloud_infra` | 9 | **4** | 4 | 1 | 0 | 3 | 1 |
| **Total** | **55** | **30** | **19** | **6** | **10** | **28** | **16** |

**Language Diversity of the 30 `INCLUDE` Candidates (7 Languages, 29 Distinct Organizations):**
- Python (`14`), Go (`6`), JavaScript (`4`), Rust (`3`), TypeScript (`1`), Ruby (`1`), Haskell (`1`).
- Only `astral-sh` appears twice (`astral-sh/ruff`, `astral-sh/uv`); all other 28 repositories belong to distinct organizations with zero orgs exceeding 2 repos across S1 + S2.

---

## 3. Shortlisted (`INCLUDE`) Candidate Repositories (30 Repositories)

*Legend:* `TR100 = Y` means GitHub returned 100 labels on page 1 (alphabetically truncated; additional matching labels may exist on page 2). `Disc = N` (`has_discussions == false`) is a strong positive signal that user questions remain on GitHub Issues. All per-class issue volumes and `2026-04-04..2026-06-03` 60-day counts remain **UNVERIFIED ESTIMATES** until authorized S2 collection.

### 3.1 Domain: `ml_ai` (9 Included)

| # | Repository & URL | Lang / License | Activity (Verified Stars / Open / Last Push) | Verified Scenario 4 Labels (`cls/4`, `TR100`) | Docs & Question Evidence (`Disc` flag) | Bug & Feature Coverage | Label Ambiguity & Suitability Rationale |
|---:|---|---|---|---|---|---|---|
| 1 | `scikit-learn/scikit-learn` (https://github.com/scikit-learn/scikit-learn) | Python / BSD-3-Clause | 68.5k★ / 2,189 open / `2026-12-15` | **4/4** (`TR100=Y`): `Bug`; `Enhancement`, `New Feature`; `Documentation`; `Question` | Verified `Documentation` & `Question` labels; `Disc=Y` (recent Q may shift to Discussions). | Full `B` + `F` (`Enhancement` + `New Feature`). | Empty GitHub label descriptions; check `Question` recent volume & `Enhancement` scope during spot audit. **INCLUDE (High — 4/4 core ML repo).** |
| 2 | `ray-project/ray` (https://github.com/ray-project/ray) | Python / Apache-2.0 | 44.5k★ / 3,954 open / `2026-12-15` | **4/4** (`TR100=N`): `bug`, `regression`; `enhancement`; `docs`; `question` | **`Disc=N`!** Verbatim descriptions: `docs` = *"An issue or change related to documentation"*, `question` = *"Just a question :)"*. | Full `B` (`bug`, `regression`) + `F` (`enhancement`). | Very low label ambiguity; high open velocity suggests strong 60d T1 coverage (unverified). **INCLUDE (Tier-1 Anchor — 4/4, `Disc=N`).** |
| 3 | `vllm-project/vllm` (https://github.com/vllm-project/vllm) | Python / Apache-2.0 | 98.9k★ / 12,680 open / `2026-12-15` | **4/4** (`TR100=N`): `bug`; `feature request`; `documentation`; `usage` | Verbatim descriptions: `documentation` = *"Improvements or additions to documentation"*, `usage` = *"How to use vllm"*; `Disc=Y`. | Full `B` (`bug`) + `F` (`feature request`). | High issue velocity (`12.7k` open) indicates very strong 2026-Q2 activity (unverified); watch bot/stale ratio. **INCLUDE (Tier-1 Anchor — 4/4).** |
| 4 | `huggingface/transformers` (https://github.com/huggingface/transformers) | Python / Apache-2.0 | 169.9k★ / 1,209 open / `2026-12-15` | **3/4** (`TR100=Y`): `bug`; `Feature request`; `Documentation` (`Q` unverified past label 100) | Verified `Documentation`; **`Disc=N`** (uses HF Forums externally for Q). | Full `B` + `F` (`Feature request`). | Huge NLP ecosystem; `TR100=Y` means page 2 may hold `question` (unverified); check `Documentation` purity on spot audit. **INCLUDE (High — 3/4 `B/F/D`).** |
| 5 | `pandas-dev/pandas` (https://github.com/pandas-dev/pandas) | Python / BSD-3-Clause | 50.8k★ / 1,776 open / `2026-12-15` | **3/4** (`TR100=Y`): `Bug`; `Enhancement`; `Docs` (`Q` absent on page 1) | Verified `Docs` label; **`Disc=N`** (known for `Usage Question` outside Scenario 4). | Full `B` + `F`. | Mature structured triage; strong expected historical & 60d `Docs` volume (unverified). **INCLUDE (High — 3/4 `B/F/D`).** |
| 6 | `scipy/scipy` (https://github.com/scipy/scipy) | Python / BSD-3-Clause | 15.3k★ / 1,962 open / `2026-12-15` | **3/4** (`TR100=N`): `defect`; `enhancement`; `Documentation` (`Q=0`) | Verbatim `Documentation`: *"Issues related to the SciPy documentation"*; `Disc=N`. | Full `B` (`defect`: explicit bug desc) + `F` (`enhancement`). | Exceptionally crisp label descriptions; exercises canonical `defect` alias. **INCLUDE (High — 3/4 `B/F/D`).** |
| 7 | `mlflow/mlflow` (https://github.com/mlflow/mlflow) | Python / Apache-2.0 | 29.2k★ / 1,833 open / `2026-12-15` | **3/4** (`TR100=Y`): `bug`; `enhancement`; `docs`, `documentation` | Dual verified `docs` + `documentation` labels; `Disc=Y`. | Full `B` + `F`. | Co-exists with `area/docs` (excluded); verify `docs`/`documentation` are issue-type labels not PR tags during spot audit. **INCLUDE (Medium-High — 3/4 `B/F/D`).** |
| 8 | `Lightning-AI/pytorch-lightning` (https://github.com/Lightning-AI/pytorch-lightning) | Python / Apache-2.0 | 31.5k★ / 1,279 open / `2026-12-14` | **3/4** (`TR100=Y`): `bug`; `feature`; `docs` (`Q` unverified past label 100) | Verbatim `docs`: *"Documentation related"*; `Disc=Y`. | Full `B` + `F` (`feature`). | Balances single-class `pytorch/pytorch` in S1; check `docs` purity on spot audit. **INCLUDE (Medium-High — 3/4 `B/F/D`).** |
| 9 | `optuna/optuna` (https://github.com/optuna/optuna) | Python / MIT | 15.2k★ / 41 open / `2026-12-11` | **3/4** (`TR100=N`): `bug`; `enhancement`, `feature`; `question` (`D=0`) | Verbatim `question`: *"Question about Optuna"*; `Disc=Y`. | Crisp `bug`, `enhancement`, `feature` descriptions. | Very clean closed-issue hygiene (41 open); check `2026-04..06` volume due to tight triage cadence. **INCLUDE (Medium — 3/4 `B/F/Q`).** |

### 3.2 Domain: `web_frameworks` (5 Included)

| # | Repository & URL | Lang / License | Activity (Verified Stars / Open / Last Push) | Verified Scenario 4 Labels (`cls/4`, `TR100`) | Docs & Question Evidence (`Disc` flag) | Bug & Feature Coverage | Label Ambiguity & Suitability Rationale |
|---:|---|---|---|---|---|---|---|
| 10 | `fastapi/fastapi` (https://github.com/fastapi/fastapi) | Python / MIT | 105.4k★ / 44 open / `2026-12-15` | **4/4** (`TR100=N`): `bug`; `enhancement`, `feature`; `docs`; `question` | Verbatim: `docs` = *"Documentation about how to use FastAPI"*, `question` = *"Question or problem"*; `Disc=Y`. | Full `B` + `F`. | Very clean descriptions; note high `Disc=Y` usage in recent years (historical `question` huge, recent 60d `question` volume unverified). **INCLUDE (High — 4/4).** |
| 11 | `expressjs/express` (https://github.com/expressjs/express) | JavaScript / MIT | 69.7k★ / 266 open / `2026-12-01` | **4/4** (`TR100=N`): `bug`; `enhancement`; `docs`; `question` | Verbatim `docs`: *"Documentations issues"*; verified `question`; `Disc=Y`. | Full `B` + `F`. | Clean JavaScript backend web framework; verify `2026-Q2` velocity (moderate volume expected). **INCLUDE (High — 4/4).** |
| 12 | `pallets/flask` (https://github.com/pallets/flask) | Python / BSD-3-Clause | 73.6k★ / 4 open / `2026-10-30` | **3/4** (`TR100=N`): `bug`; `docs`; `question` (`F=0`) | Verified `docs` & `question`; **`Disc=N`** (strict closed-issue tracker). | `B` only (no Scenario 4 `feature` label). | Minimal noise (`other_notable_labels=[]`); low 60d volume risk given mature low-churn state. **INCLUDE (Medium — 3/4 `B/D/Q`, `Disc=N`).** |
| 13 | `sveltejs/svelte` (https://github.com/sveltejs/svelte) | JavaScript / MIT | 90.2k★ / 985 open / `2026-12-15` | **3/4** (`TR100=N`): `bug`; `feature`, `feature request`; `documentation` (`Q=0`) | Verified `documentation`; `Disc=Y`. | Full `B` + `F`. | High active 2026 frontend velocity (`svelte` 5 ecosystem); zero label conflicts in catalog. **INCLUDE (High — 3/4 `B/F/D`).** |
| 14 | `remix-run/react-router` (https://github.com/remix-run/react-router) | TypeScript / MIT | 56.7k★ / 184 open / `2026-12-15` | **3/4** (`TR100=N`): `bug`; `docs`; `support` (`F=0`) | Verified `docs` & `support` (empty descriptions); `Disc=Y`. | `B` only (uses `feat:*` area tags, excluded). | **Caveat:** verify `support` is genuine user questions (not bug redirects) during post-collection 15-title audit. **INCLUDE (Conditional — 3/4 `B/D/Q`).** |

### 3.3 Domain: `cli_devtools` (6 Included)

| # | Repository & URL | Lang / License | Activity (Verified Stars / Open / Last Push) | Verified Scenario 4 Labels (`cls/4`, `TR100`) | Docs & Question Evidence (`Disc` flag) | Bug & Feature Coverage | Label Ambiguity & Suitability Rationale |
|---:|---|---|---|---|---|---|---|
| 15 | `astral-sh/uv` (https://github.com/astral-sh/uv) | Rust / Apache-2.0 | 93.3k★ / 3,206 open / `2026-12-15` | **4/4** (`TR100=N`): `bug`; `enhancement`; `documentation`; `question` | **`Disc=N`!** Verbatim: `documentation` = *"Improvements or additions to documentation"*, `question` = *"Asking for clarification or support"*. | Full `B` + `F` (`enhancement`). | Exceptional 2026 velocity (`3,206` open) + Rust CLI diversity + `Disc=N` = top candidate for both historical and 60d T1 coverage. **INCLUDE (Tier-1 Anchor — 4/4, `Disc=N`).** |
| 16 | `eslint/eslint` (https://github.com/eslint/eslint) | JavaScript / MIT | 27.7k★ / 157 open / `2026-12-15` | **4/4** (`TR100=N`): `bug`, `regression`; `enhancement`, `feature`; `documentation`; `question` | Verbatim: `documentation` = *"Relates to ESLint's documentation"*, `question` = *"This issue asks a question about ESLint"*; `Disc=Y`. | Textbook `bug`, `regression`, `enhancement`, `feature` descriptions. | One of the cleanest label taxonomies on GitHub; check `question` 60d volume due to `Disc=Y`. **INCLUDE (Tier-1 Anchor — 4/4).** |
| 17 | `junegunn/fzf` (https://github.com/junegunn/fzf) | Go / MIT | 84.9k★ / 335 open / `2026-12-14` | **4/4** (`TR100=N`): `bug`; `enhancement`, `feature`; `docs`; `question` | Verbatim: `docs` = *"Documentation"*, `question` = *"Question or discussion"*; `Disc=Y`. | Full `B` + `F`. | Pure Go CLI tool; verify `question` doesn't drift heavily into open-ended feature debates during spot audit. **INCLUDE (High — 4/4).** |
| 18 | `astral-sh/ruff` (https://github.com/astral-sh/ruff) | Rust / MIT | 51.9k★ / 2,356 open / `2026-12-15` | **3/4** (`TR100=N`): `bug`; `documentation`; `question` (`F=0`) | Verbatim: `documentation` = *"Improvements or additions to public-facing documentation"*, `question` = *"An issue asking for support or clarification"*; `Disc=Y`. | `B` only (no Scenario 4 `feature` label). | 2nd (and final) `astral-sh` repo (`<= 2`/org); high 2026 activity (`2,356` open). **INCLUDE (High — 3/4 `B/D/Q`).** |
| 19 | `pytest-dev/pytest` (https://github.com/pytest-dev/pytest) | Python / MIT | 14.9k★ / 998 open / `2026-12-15` | **3/4** (`TR100=N`): `type: bug`; `type: docs`; `type: question` (`F=0`) | Verbatim: `type: docs` = *"documentation improvement, missing or needing clarification"*, `type: question` = *"general question..."*; `Disc=Y`. | `B` only (`type: enhancement` is excluded Tier B). | Textbook `type: *` issue-type semantics; zero ambiguity on `docs` & `question`. **INCLUDE (High — 3/4 `B/D/Q`).** |
| 20 | `cli/cli` (https://github.com/cli/cli) | Go / MIT | 47.6k★ / 1,178 open / `2026-12-15` | **3/4** (`TR100=N`): `bug`; `enhancement`; `docs` (`Q=0`) | Verified `docs`; `Disc=Y`. | Full `B` + `F` (`enhancement` = *"a request to improve CLI"*). | Active official GitHub CLI; clean `B/F/D` devtool. **INCLUDE (High — 3/4 `B/F/D`).** |

### 3.4 Domain: `docs_heavy` (6 Included — Multi-Class Docs/Publishing Software, Not Single-Class Static Sites)

| # | Repository & URL | Lang / License | Activity (Verified Stars / Open / Last Push) | Verified Scenario 4 Labels (`cls/4`, `TR100`) | Docs & Question Evidence (`Disc` flag) | Bug & Feature Coverage | Label Ambiguity & Suitability Rationale |
|---:|---|---|---|---|---|---|---|
| 21 | `gohugoio/hugo` (https://github.com/gohugoio/hugo) | Go / Apache-2.0 | 90.7k★ / 243 open / `2026-12-14` | **4/4** (`TR100=N`): `Bug`; `Enhancement`; `Docs`; `Question` | Verified `Docs` & `Question`; **`Disc=N`** (Hugo also runs Discourse forum, so verify 60d `Question` volume). | Full `B` + `F`. | High-quality Go static-site/docs generator with all 4 canonical classes. **INCLUDE (Tier-1 Anchor — 4/4, `Disc=N`).** |
| 22 | `jekyll/jekyll` (https://github.com/jekyll/jekyll) | Ruby / MIT | 51.8k★ / 307 open / `2026-12-15` | **4/4** (`TR100=N`): `bug`, `regression`; `enhancement`, `feature`; `documentation`; `support` | Verbatim `support`: *"This is a question about Jekyll's usage."* Verified `documentation`; `Disc=Y`. | Full `B` + `F`. | Adds genuine Ruby diversity + textbook `support` semantics; check `2026-Q2` velocity (mature repo). **INCLUDE (High — 4/4).** |
| 23 | `mkdocs/mkdocs` (https://github.com/mkdocs/mkdocs) | Python / BSD-2-Clause | 22.6k★ / 182 open / `2026-12-15` | **3/4** (`TR100=N`): `Bug`; `Enhancement`; `Documentation` (`Q=0`) | Verified `Documentation`; `Disc=Y`. | Full `B` + `F`. | Multi-class Python docs generator; check 60d velocity during S2 audit. **INCLUDE (Medium-High — 3/4 `B/F/D`).** |
| 24 | `jgm/pandoc` (https://github.com/jgm/pandoc) | Haskell / GPL-2.0 | 47.3k★ / 1,064 open / `2026-12-15` | **3/4** (`TR100=N`): `bug`, `regression`; `enhancement`; `docs` (`Q=0`) | Verified `docs`; `Disc=Y`. | Full `B` + `F`. | Adds Haskell & document-toolchain diversity; rich historical volume (`1,064` open). **INCLUDE (High — 3/4 `B/F/D`).** |
| 25 | `typst/typst` (https://github.com/typst/typst) | Rust / Apache-2.0 | 57.9k★ / 1,386 open / `2026-12-14` | **3/4** (`TR100=N`): `bug`, `crash`, `regression`; `feature request`; `docs` (`Q=0`) | Verbatim `docs`: *"Improvements or additions to documentation's content"*; `Disc=Y`. | Full `B` (`bug`, `crash`, `regression`) + `F` (`feature request`). | High 2026 Rust velocity (`1,386` open) + crystal-clear `docs` description. **INCLUDE (High — 3/4 `B/F/D`).** |
| 26 | `quarto-dev/quarto-cli` (https://github.com/quarto-dev/quarto-cli) | JavaScript / `NOASSERTION`* | 6.3k★ / 1,983 open / `2026-12-15` | **3/4** (`TR100=Y`): `bug`; `enhancement`; `documentation` (`Q` unverified past label 100) | Verbatim `documentation`: *"Doc improvements & quarto-web"*; `Disc=Y`. | Full `B` + `F`. | Very active publishing CLI (`1,983` open). *Confirm OSI license file (GPL-2.0/MIT) before collection. **INCLUDE (Conditional — 3/4 `B/F/D`).** |

### 3.5 Domain: `cloud_infra` (4 Included)

| # | Repository & URL | Lang / License | Activity (Verified Stars / Open / Last Push) | Verified Scenario 4 Labels (`cls/4`, `TR100`) | Docs & Question Evidence (`Disc` flag) | Bug & Feature Coverage | Label Ambiguity & Suitability Rationale |
|---:|---|---|---|---|---|---|---|
| 27 | `prometheus/prometheus` (https://github.com/prometheus/prometheus) | Go / Apache-2.0 | 68.4k★ / 1,234 open / `2026-12-15` | **3/4** (`TR100=N`): `kind/bug`; `kind/enhancement`, `kind/feature`; `kind/question` (`D=0`) | Verified `kind/question` (Tier A1); `Disc=Y`. | Full `B` + `F`. | Exercises Tier A1 `kind/question` & `kind/enhancement` cleanly in cloud observability. **INCLUDE (High — 3/4 `B/F/Q`).** |
| 28 | `helm/helm` (https://github.com/helm/helm) | Go / Apache-2.0 | 30.8k★ / 576 open / `2026-12-15` | **3/4** (`TR100=N`): `bug`; `feature`; `docs` (`Q=0`) | Verified `docs`; **`Disc=N`**. | Full `B` + `F`. | Clean CNCF project; note `bug` desc mentions *"issue or PR"* (PRs filtered by `__typename=="Issue"`). **INCLUDE (High — 3/4 `B/F/D`).** |
| 29 | `ansible/ansible` (https://github.com/ansible/ansible) | Python / GPL-3.0 | 71.7k★ / 919 open / `2026-12-15` | **3/4** (`TR100=N`): `bug`; `feature`; `docs` (`Q=0`) | Verbatim `docs`: *"This issue/PR relates to or includes documentation"*; **`Disc=N`**. | Full `B` + `F`. | Check `docs` co-occurrence with `bug`/`feature` on spot audit; broad Python infra vocabulary. **INCLUDE (Medium-High — 3/4 `B/F/D`).** |
| 30 | `cert-manager/cert-manager` (https://github.com/cert-manager/cert-manager) | Go / Apache-2.0 | 14.2k★ / 280 open / `2026-12-15` | **3/4** (`TR100=N`): `kind/bug`; `kind/feature`; `kind/documentation` (`Q=0`) | Verbatim `kind/documentation`: *"Categorizes issue or PR as related to documentation"*; `Disc=Y`. | Full `B` + `F`. | Clean CNCF `kind/*` taxonomy; avoids `kind/support` (excluded Tier B). **INCLUDE (High — 3/4 `B/F/D`).** |

---

## 4. Rejected (19) & Deferred (6) Candidates — Empirical Rationales

### 4.1 Rejected Candidates (19 Repositories)

| # | Repository & URL | Domain | Lang / Stars | Verified Scenario 4 Match | Concrete Empirical Rejection Rationale |
|---:|---|---|---|---:|---|
| 31 | `vercel/next.js` (https://github.com/vercel/next.js) | `web_frameworks` | JS / 144.0k★ | 3/4 *(semantic trap!)* | **CRITICAL LABEL-DESCRIPTION CATCH:** Verbatim `[Improvement]` description is *"Report possible improvements to make in our documentation"* — mapping `improvement -> feature` would systematically mislabel Next.js doc issues as `feature`! |
| 32 | `BurntSushi/ripgrep` (https://github.com/BurntSushi/ripgrep) | `cli_devtools` | Rust / 71.0k★ | 3/4 *(semantic trap!)* | **CRITICAL LABEL-DESCRIPTION CATCH:** Verbatim `[question]` description is *"An issue that is lacking clarity on one or more points"* (`needs-more-info` workflow tag, NOT user usage questions). |
| 33 | `sharkdp/bat` (https://github.com/sharkdp/bat) | `cli_devtools` | Rust / 61.8k★ | 3/4 *(semantic trap!)* | Verbatim `[question]` description is *"Further information is requested"* (ambiguity with `needs-more-info`), AND uses unmapped `feature-request` (hyphenated, 0 `feature`). |
| 34 | `keras-team/keras` (https://github.com/keras-team/keras) | `ml_ai` | Python / 64.5k★ | **0/4** | Uses no-space `type:Bug`, `type:docs`, `type:feature`, `type:support`; incompatible with approved Scenario 4 without unapproved alias expansion. |
| 35 | `matplotlib/matplotlib` (https://github.com/matplotlib/matplotlib) | `ml_ai` | Python / 23.6k★ | **2/4** (`F`, `D`) | Zero Scenario 4 `bug` label on page 1 (missing `bug`), `license: None` in GitHub API metadata, plus fragmented `Documentation: *` sub-labels. |
| 36 | `angular/angular` (https://github.com/angular/angular) | `web_frameworks` | TS / 101.6k★ | **1/4** (`B` only) | Uses excluded component tag `area: docs` and non-standard feature/question labels. |
| 37 | `nestjs/nest` (https://github.com/nestjs/nest) | `web_frameworks` | TS / 77.2k★ | **0/4** | Emoji-suffixed labels (`type: bug :sob:`, `type: docs :page_facing_up:`, `type: enhancement :wolf:`); incompatible with portable Scenario 4. |
| 38 | `spring-projects/spring-boot` (https://github.com/spring-projects/spring-boot) | `web_frameworks` | Java / 81.9k★ | **1/4** (`type: bug`) | Uses excluded `type: documentation`, `type: enhancement`, `type: regression`, and no `question` label; only `bug` matches Scenario 4. |
| 39 | `symfony/symfony` (https://github.com/symfony/symfony) | `web_frameworks` | PHP / 31.5k★ | **2/4** (`B`, `F`) | Zero `documentation` and zero `question` labels matched (`TR100=Y`); insufficient minority-class contribution. |
| 40 | `prettier/prettier` (https://github.com/prettier/prettier) | `cli_devtools` | JS / 52.8k★ | **0/4** | Uses no-space `type:docs` and `area:*` labels; 0 matches under Scenario 4. |
| 41 | `neovim/neovim` (https://github.com/neovim/neovim) | `cli_devtools` | Vim/C / 104.3k★ | **1/4** (`D` only) | Uses unmapped `bug-crash`, `bug-regression`, and rejected post-creation `closed:question`. |
| 42 | `sphinx-doc/sphinx` (https://github.com/sphinx-doc/sphinx) | `docs_heavy` | Python / 8.1k★ | **0/4** | Uses no-space `type:bug`, `type:docs`, `type:enhancement`; 0 matches under Scenario 4. |
| 43 | `squidfunk/mkdocs-material` (https://github.com/squidfunk/mkdocs-material) | `docs_heavy` | Python / 27.7k★ | **2/4** (`B`, `D`) | Uses `change request` / `needs help` (unmapped); only 2 open issues (`Disc=Y` handles most Q/F). |
| 44 | `storybookjs/storybook` (https://github.com/storybookjs/storybook) | `docs_heavy` | TS / 92.0k★ | **1/4** (`B` only) | Uses component tags (`addon: docs`, `ci:docs`); incompatible with Scenario 4. |
| 45 | `mermaid-js/mermaid` (https://github.com/mermaid-js/mermaid) | `docs_heavy` | TS / 91.5k★ | **1/4** (`F` only) | Uses excluded component tag `Area: Documentation`; lacks clean Scenario 4 multi-class coverage. |
| 46 | `grafana/grafana` (https://github.com/grafana/grafana) | `cloud_infra` | Go / 78.6k★ | **0/4** | AGPL-3.0 license + component-only `area/docs` schema; 0 matches under Scenario 4. |
| 47 | `caddyserver/caddy` (https://github.com/caddyserver/caddy) | `cloud_infra` | Go / 80.1k★ | **0/4** | Emoji-suffixed labels (`bug :lady_beetle:`, `documentation :books:`, `question :grey_question:`); incompatible with portable Scenario 4. |
| 48 | `traefik/traefik` (https://github.com/traefik/traefik) | `cloud_infra` | Go / 66.0k★ | **3/4** *(missing `bug`!)* | Uses `kind/bug/confirmed` & `kind/bug/possible` (0 Scenario 4 `bug` matches) plus `area/documentation` alongside `kind/documentation`. |
| 49 | `hashicorp/terraform` (https://github.com/hashicorp/terraform) | `cloud_infra` | Go / 50.5k★ | 3/4 (`B, F, D`) | Non-OSI source-available **BSL 1.1** (`license: NOASSERTION` in API); rejected for clean OSI license hygiene in favor of Apache-2.0/MIT/GPL cloud repos (and deferred `opentofu/opentofu`). |

### 4.2 Deferred Candidates Pending Follow-Up Metadata Check (6 Repositories)

| # | Repository & URL | Domain | Lang / Stars | Status & Concrete Follow-Up Needed |
|---:|---|---|---|---|
| 50 | `langchain-ai/langchain` (https://github.com/langchain-ai/langchain) | `ml_ai` | Python / 150.8k★ | **DEFER:** Clean `bug`, `feature request`, `documentation` (3/4), **but** verbatim `[feature]` desc says *"For PRs that implement a new feature; NOT A FEATURE REQUEST."* Verify zero non-PR misuse before considering admission. |
| 51 | `pydantic/pydantic` (https://github.com/pydantic/pydantic) | `cli_devtools` | Python / 29.9k★ | **DEFER:** Clean `feature request`, `documentation`, `question` (3/4), **but** splits bugs into `bug V1`/`bug V2` (0 Scenario 4 `bug` matches). Could supplement `D`/`Q` only if `bug`-absent repos are permitted. |
| 52 | `facebook/docusaurus` (https://github.com/facebook/docusaurus) | `docs_heavy` | TS / *(301)* | **DEFER:** `/labels` returned HTTP `301` redirect (not followed per strict C4 no-redirect safety; verify canonical repo URL/org and inspect labels before screening). |
| 53 | `asciidoctor/asciidoctor` (https://github.com/asciidoctor/asciidoctor) | `docs_heavy` | Ruby / 5.2k★ (`645` open, `Disc=N`, `2026-12-13`) | **DEFER:** Strong `Disc=N` Ruby publishing repo verified via `/search/repositories`, but `/labels` hit unauthenticated HTTP `403` (`remaining=0`) and API license is `NOASSERTION` (verify MIT file + label catalog). |
| 54 | `nuxt/nuxt` (https://github.com/nuxt/nuxt) | `web_frameworks` | TS / 61.1k★ (`509` open, `MIT`, `Disc=Y`, `2026-12-15`) | **DEFER:** Repo metadata verified via `/search/repositories`, but `/labels` hit unauthenticated HTTP `403` (`remaining=0`). Re-check label catalog before decision. |
| 55 | `opentofu/opentofu` (https://github.com/opentofu/opentofu) | `cloud_infra` | Go / 31.2k★ (`391` open, `MPL-2.0`, `Disc=Y`, `2026-12-15`) | **DEFER:** OSI-clean MPL-2.0 Terraform fork verified via `/search/repositories`, but `/labels` hit unauthenticated HTTP `403` (`remaining=0`). Re-check label catalog before decision. |

---

## 5. Shortlist Coverage Assessment Against Approved Quantitative Targets

| Quantitative S2 Target (From Final Pre-Taxonomy Audit) | Draft Shortlist Status (Label-Catalog Verified) | Volume / Temporal Status | Honest Gap Assessment |
|---|---|---|---|
| Screen `45–55` candidate repositories | **`55` screened** (`51` live `/labels` verified, `4` deferred due to `301`/`403`) | Verified | **MET.** |
| Target `25–35` validated additional repositories | **`30` included** (`19` rejected, `6` deferred) | Label-verified; volume pending S2 audit | **MET at screening stage** (expect ~15–25% post-collection attrition -> recommend adding 5–8 backup candidates before collection). |
| `>= 13` S2 repos with `>= 25` clean `documentation` issues | **`28` included repos** have verified Scenario 4 `documentation`/`docs`/`type: docs`/`kind/documentation` labels | Counts unverified until S2 collection | **STRONG BUFFER (2.15×)** at label level; exact issue volume & title purity require post-collection audit. |
| `>= 10` S2 repos with `>= 25` explicit `question` issues | **`16` included repos** have verified Scenario 4 `question`/`support`/`usage`/`type: question`/`kind/question` labels | Counts unverified; **`12/16` have `has_discussions=True`** | **MODERATE RISK:** `Disc=Y` reduces recent Issue-tracker questions on many repos. Only **`4`** included `question` repos (`ray`, `uv`, `hugo`, `flask`) have `has_discussions=False`! |
| Aim for **`12–14` repos with `>= 20` in ALL 4 classes** | **`10` included repos** have verified 4/4 Scenario 4 labels (`scikit-learn`, `ray`, `vllm`, `fastapi`, `express`, `uv`, `eslint`, `fzf`, `hugo`, `jekyll`) | Counts unverified | **EXPLICIT SHORTFALL (−2 to −4 repos):** Rejecting semantic traps (`next.js`, `ripgrep`, `bat`) left `10` verified 4/4 repos vs. `12–14` target. Recommend screening 8–12 more candidates (plus page-2 checks on `TR100=Y` repos and the 4 `301`/`403` deferred repos) to reach `15–18` label-verified 4/4 candidates before collection! |
| Trailing-60-day Protocol T1 coverage (`2026-04-04..2026-06-03`: `>= 150–200` `docs`, `>= 160–220` `question`) | `28/30` included repos have active `2026-12` commits; high-velocity anchors include `vllm`, `ray`, `uv`, `ruff`, `transformers`, `pandas`, `scikit-learn`, `typst`, `quarto-cli`, `svelte` | **100% UNVERIFIED** without issue collection | **HIGHEST REMAINING UNCERTAINTY:** Historical activity (`open_issues_count` & `pushed_at`) is a proxy only; `question` 60-day volume under Protocol T1 is especially vulnerable to `has_discussions=True`. |
| 5-Domain & Org Diversity (`configs/data.yaml`) | `ml_ai: 9`, `docs_heavy: 6`, `cli_devtools: 6`, `web_frameworks: 5`, `cloud_infra: 4`; 7 languages; 29 distinct orgs | Verified | **MET** (strongly repairs S1's `0` multi-class `ml_ai` & `0` clean `docs_heavy` gaps). |

---

## 6. Remaining Gaps, Risks & Pre-Collection Action Items

1. **4/4 Repository Buffer Shortfall (`10` verified vs. `12–14` needed after attrition):** Before authorizing full S2 GraphQL collection, complete page-2 label checks on the 5 `TR100=Y` included repos (`transformers`, `pandas`, `mlflow`, `pytorch-lightning`, `quarto-cli`), re-check the 4 rate-limited/redirected deferred repos (`opentofu`, `nuxt`, `asciidoctor`, `docusaurus`), and screen ~8–10 additional `has_discussions=False` multi-class repos (targeting `web_frameworks`, `cloud_infra`, and `docs_heavy`) so the pre-collection pool contains **`>= 16` confirmed 4/4 candidates**.
2. **GitHub Discussions Question Diversion (`12/16` included `question` repos have `has_discussions=True`):** During post-collection audit, any repository whose trailing-60-day `question` count in `2026-04-04..2026-06-03` is `< 5` can still contribute to historical `train_repos`/`test_repos`, but cannot solve `test_temporal` `question` sparsity (`n=27` in S1). Prioritizing `has_discussions=False` repos (like `ray-project/ray`, `astral-sh/uv`, `gohugoio/hugo`) is essential.
3. **Post-Collection Semantic Spot-Audit Mandatory:** Label descriptions were empty on `11` of the `30` included repositories (`scikit-learn`, `pandas`, `flask`, `svelte`, `react-router`, `hugo`, `mkdocs`, `pandoc`, `prometheus`, etc.). Every included repository MUST pass a post-collection 15-title-per-class spot audit before being admitted to `data/splits/frozen_splits.json` (especially `remix-run/react-router` `support`, `junegunn/fzf` `question`, and `mlflow`/`ansible` `docs`).
4. **License Verification on `quarto-dev/quarto-cli`:** GitHub API returned `NOASSERTION` due to multi-license packaging; inspect the upstream `COPYRIGHT` / `LICENSE` file before including in any published artifact.
5. **No Claims Made Before Collection:** This shortlist is a **draft screening artifact only**. None of the S1 bottlenecks (`documentation` repo count, `question` 60-day volume, or 4-class `worst_repo_macro_f1`) are claimed to be resolved until authorized S2 collection, cleaning, deduplication, and post-collection auditing actually pass.
