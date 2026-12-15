# GARVIS — Live Implementation Status Ledger

**Product:** GARVIS — GitHub Automated Repository Validation & Intelligence System  
**Tagline:** *Your Repository. Our Intelligence.*  
**Competition Context:** Doomsnight ML Sprint 2026 (Tier 3, Problem 03)  
**Authoritative Specification:** `Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt` (Blueprint v4.0)  
**Last Updated:** 2026-12-15 (Wave 1 Policy Hygiene Implemented & Verified; Wave 1 + Wave 2 Collection & Audits Completed)

Status definitions used strictly across this repository:
1. **Specified** — Defined in Blueprint v4.0 / approved architecture.
2. **Implemented** — Production code or configuration written to the repository.
3. **Tested** — Exercised by automated tests or command runs.
4. **Verified** — Passed all acceptance criteria with recorded evidence.
5. **Pending** — Scheduled for a future phase and not yet started.

---

## Phase-by-Phase Component Ledger

| Phase | Component / Capability | Specified | Implemented | Tested | Verified | Pending / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 0** | `uv` + Python 3.12 runtime & `.venv` isolated on `D:` | Yes | Yes | Yes | Yes | Python 3.12.16 in `.venv` (`69.76 MB`), `.cache` (`140.30 MB`), `.tools` (`33.66 MB`) on `D:`. Note: initial `uv python install` wrote a 46 KB trampoline shim to `C:\Users\Toton Karmakar\.local\bin\python3.12.exe` before `UV_PYTHON_BIN_DIR` was added to `scripts/env.ps1`. |
| **Phase 0** | Git repo initialization & `.gitignore` | Yes | Yes | Yes | Yes | Initialized on branch `main`; Phase 0 checkpoint committed at `5c5d5d97ae8e76c21ad3c7194ffb85abe3fd7fd0`; root-scoped ignore rules verified (`/models/` so `src/triage/models/` stays tracked). |
| **Phase 0** | `pyproject.toml`, `.python-version`, `.env.example`, `Makefile`, `scripts/env.ps1` | Yes | Yes | Yes | Partial | Core + `dev` extras installed and verified (40 packages). `ml` & `e2e` optional extras declared but deferred to Phases 2–3 / 5–6; GNU `make` absent locally so `Makefile` targets are verified via `python -m triage.cli` instead. |
| **Phase 0** | Canonical YAML configs (`data/label_map.yaml`, `data/priority_map.yaml`, `configs/*.yaml`) | Yes | Yes | Yes | Yes | Validated by `triage.cli validate-configs` and `pytest`. `data/label_map.yaml` updated under approved Scenario 4 (`SHA-256: 85AD87E6... -> 554AFDDE...`): +19 Tier A1 portable aliases (`40` total), `help wanted -> question` removed (proven `97.43%` non-interrogative / `0/51` genuine questions), A2/B/C excluded, precedence unchanged (`bug > documentation > feature > question`). |
| **Phase 0** | Pydantic v2 config loader & schema validator (`src/triage/config.py`) | Yes | Yes | Yes | Yes | Passes `pytest` (including negative schema tests), `ruff`, and `bandit` (0 issues). |
| **Phase 0** | Cross-platform CLI (`src/triage/cli.py`) | Yes | Yes | Yes | Yes | `check-env`, `validate-configs`, and `purge-data` verified exit 0; `reproduce` and `serve` verified exit 2 with honest not-implemented notice. |
| **Phase 0** | Modular `src/triage/*` package layout skeletons | Yes | Yes | Yes | Yes | Subpackage layouts verified; `security/` and `db/` implemented in Phase 1; remaining packages pending Phases 2–4. |
| **Phase 1** | Security controls C1–C8 (`src/triage/security/`) | Yes | Yes | Yes | Yes | C1 NFKC/bidi/length (413), C2 HMAC-SHA256 + persistent replay (401/409), C3 markdown-it-py (`html=False`) + nh3 + strict CSP middleware, C4 dual-parser SSRF allowlist + `Host` header check + non-overridable `follow_redirects=False`, C5 SHA-256 manifest + zero pickle/joblib, C6 PII/secret scrub + `SafeLogFilter`, C7 dry-run + zero GitHub writes, C8 prompt-injection & keyword-stuffing guardrails. Note: DNS rebinding / proxy-layer resolution is outside URL-layer validation and disclosed explicitly. |
| **Phase 1** | SQLAlchemy 2.0.x ORM + SQLite WAL & immutable audit log (`src/triage/db/`) | Yes | Yes | Yes | Yes | Aligned to `sqlalchemy>=2.0.36,<2.1` (`db6672c`); `.venv` downgraded to `sqlalchemy==2.0.59` + `greenlet==3.5.6` on `D:`. WAL (`wal`), `foreign_keys=1`, `recursive_triggers=1`, `busy_timeout=5000`, `BEFORE UPDATE`/`BEFORE DELETE` triggers + `ON DELETE RESTRICT`, `purge-data` CLI verified with 0 regressions. |
| **Phase 2** | S1 public benchmark audit & Scenario 4 taxonomy verification (`open-index/open-github-issues`, `data/issues/` only) | Yes | Yes | Yes | Yes | 17 Parquet files (`389.60 MB`) verified on `D:`. Existing baseline `s1_cleaned.parquet` (`98,413` rows) preserved untouched. Read-only Scenario 4 reproduction verified exact match: **`175,294`** mapped issues (`bug: 112,659`, `feature: 36,364`, `documentation: 14,216`, `question: 12,055`, `5,515` conflicts [`3.15%`], `0%` `help wanted` contamination). S1 relabeling, S2 collection, merging, and split freezing remain **Pending** explicit authorization. |
| **Phase 2** | S2 GraphQL v4 checkpointed collector (`src/triage/collect/graphql_collector.py`) & Wave 1 + Wave 2 Collection | Yes | Yes | Yes | Yes | Collector hardened with resumable deduplication, label-truncation (`>20`) & missing-field audit, C6-scrubbed API errors, atomic SHA-256 `provenance.json`, and Protocol T1 partitioning. **Wave 1 (`17/17` repos, `71,064` raw issues, `296.14 MB`) & Wave 2 (`22/22` repos, `55,528` raw issues, `149.33 MB`) completed on `D:`** (`39/39` SHA-256 verified, `0` incomplete paginations, `0` malformed lines, `0` label truncations; S1 & `data/label_map.yaml` untouched). Full audits in gitignored `data/processed/GARVIS_WAVE1_AUDIT_REPORT.md` & `data/processed/GARVIS_WAVE1_DELTA_AND_WAVE2_AUDIT.md`. |
| **Phase 2** | Non-destructive S2 hygiene policies (`src/triage/collect/hygiene.py`) | Yes | Yes | Yes | Yes | Implemented & verified (`tests/unit/test_phase2_hygiene.py`, 6 tests): (1) Form-prefix normalization into separate feature field (collapsing `vllm` NMI `0.9065->0`, `eslint` `0.6348->0`, `pandas` `0.750->0`, `scipy` `0.768->0`, `mlflow` `0.876->0`, `react-router` `0.903->0`); (2) Surgical CI/Release tracker exclusion (`2,583` Ray + `2` vLLM removed; Ray exact dupes `58->1`); (3) Repo-scoped Quarto `support` exclusion (`552` dropped, global `label_map.yaml` unchanged); (4) PyTorch Lightning quarantine (`REJECTED` for primary eval, raw data preserved). |
| **Phase 2** | Cleaning funnel, trace collapse, `text_raw`/`text_stripped`, 2D frozen splits (`src/triage/clean/`) | Yes | Partial | Partial | No | S1 PR/bot/C1/C6 cleaning & `t>0` stripping implemented in `s1_open_github.py`; form-prefix & tracker hygiene implemented in `hygiene.py`; trace collapse, pre-split `BAAI/bge-small-en-v1.5` near-dedup (`embedder.py`), S1+S2 merge, and `data/splits/frozen_splits.json` remain **Pending** explicit user approval. |
| **Phase 2** | Offline curated demo dataset (`data/sample/demo_issues.jsonl`) | Yes | No | No | No | Pending Phase 2 (strictly separated from train/test) |
| **Phase 3** | Unified `BAAI/bge-small-en-v1.5` int8 ONNX embedder (`src/triage/features/`) | Yes | No | No | No | Pending Phase 3 |
| **Phase 3** | Model ladder M0, M1 (`safetensors`), M2, M4 (5-fold OOF stacker, gated at `p < 0.05`) | Yes | No | No | No | Pending Phase 3; zero `pickle`/`joblib` |
| **Phase 3** | M3 `distilroberta-base` Colab T4 notebook + ONNX int8 loader | Yes | No | No | No | Pending Phase 3; GPU export required from Colab/Kaggle T4 |
| **Phase 3** | Temperature scaling (`val_cal`), abstention gate (target `>=90%` precision), ECE curves | Yes | No | No | No | Pending Phase 3; precision claim gated on validation results |
| **Phase 3** | Creation-time Priority v1, anti-stuffing guardrails, duplicates (>0.82), occlusion, checklist | Yes | No | No | No | Pending Phase 3 |
| **Phase 3** | Reproducible evaluation harness (`src/triage/eval/`, `results/`, `results/manifest.json`) | Yes | No | No | No | Pending Phase 3 |
| **Phase 4** | FastAPI backend, `/api/v1/*`, `/webhooks/github`, `/health`, `/metrics`, RFC 7807 | Yes | No | No | No | Pending Phase 4 |
| **Phase 5** | Atelier Tactical Console UI (`static/tokens.css`, `app.css`, `shortcuts.js`, 5 Jinja2/HTMX views) | Yes | No | No | No | Pending Phase 5; offline vendored HTMX + `@alpinejs/csp` + fonts |
| **Phase 6** | Playwright E2E + `axe-core` WCAG 2.2 AA audit, 400% zoom, CI, Docker, full docs | Yes | No | No | No | Pending Phase 6 |
