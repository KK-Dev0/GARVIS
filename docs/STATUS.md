# DOOMSNIGHT — Live Implementation Status Ledger

Authoritative Specification: `Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt` (Blueprint v4.0)  
Last Updated: 2026-12-15 (Phase 0)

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
| **Phase 0** | Git repo initialization & `.gitignore` | Yes | Yes | Yes | Yes | Initialized on branch `main`; `.venv/`, `.cache/`, `.tools/` verified excluded by `git status --short`. No commit created yet. |
| **Phase 0** | `pyproject.toml`, `.python-version`, `.env.example`, `Makefile`, `scripts/env.ps1` | Yes | Yes | Yes | Partial | Core + `dev` extras installed and verified (40 packages). `ml` & `e2e` optional extras declared but deferred to Phases 2–3 / 5–6; GNU `make` absent locally so `Makefile` targets are verified via `python -m triage.cli` instead. |
| **Phase 0** | Canonical YAML configs (`data/label_map.yaml`, `data/priority_map.yaml`, `configs/*.yaml`) | Yes | Yes | Yes | Yes | Validated by `triage.cli validate-configs` and `pytest` against Blueprint Sections 5–7. |
| **Phase 0** | Pydantic v2 config loader & schema validator (`src/triage/config.py`) | Yes | Yes | Yes | Yes | Passes `pytest` (including negative schema tests), `ruff`, and `bandit` (0 issues). |
| **Phase 0** | Cross-platform CLI (`src/triage/cli.py`) | Yes | Yes | Yes | Yes | `check-env` & `validate-configs` verified exit 0; `reproduce`, `serve`, `purge-data` verified exit 2 with honest not-implemented notice. |
| **Phase 0** | Modular `src/triage/*` package layout skeletons | Yes | Yes | Yes | Yes | 11 subpackage `__init__.py` skeletons pass `ruff` & `bandit`; implementations pending Phases 1–4. |
| **Phase 1** | Security controls C1–C8 (`src/triage/security/`) | Yes | No | No | No | Pending Phase 1 approval |
| **Phase 1** | SQLAlchemy 2.0 + SQLite WAL persistence & audit log (`src/triage/db/`) | Yes | No | No | No | Pending Phase 1 approval |
| **Phase 2** | S1 public benchmark license/schema/leakage audit (pre-download gate) | Yes | No | No | No | **Mandatory gate before downloading S1** |
| **Phase 2** | GraphQL v4 checkpointed collector & REST single-repo importer (`src/triage/collect/`) | Yes | No | No | No | Pending Phase 2; GraphQL requires `GITHUB_TOKEN` |
| **Phase 2** | Cleaning funnel, trace collapse, `text_raw`/`text_stripped`, 2D frozen splits (`src/triage/clean/`) | Yes | No | No | No | Pending Phase 2 |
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
