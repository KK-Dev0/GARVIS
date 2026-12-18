# GARVIS — Installation, User Guide, API Reference & Deployment Guide

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System* (*Your Repository. Our Intelligence.*)  
**Authoritative Spec:** Blueprint v4.0 (`Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt`)

---

## 1. Installation & Environment Setup

### Prerequisites
- **Python:** `3.12` (verified on `3.12.16` via `uv` venv).
- **Hardware:** Standard CPU-only workstation (`<= 1.1 GB` RAM working set; verified on Intel i3-5010U dual-core CPU, 12 GB RAM). No GPU required for serving or CPU reproduction.
- **Optional External Tools:** Docker Engine/Desktop (for hardened container runtime), Colab/Kaggle T4 GPU (only if training optional M3 DistilRoBERTa per [docs/M3_T4_GPU_RUNBOOK.md](M3_T4_GPU_RUNBOOK.md)).

### Windows PowerShell 5.1 (Isolating Caches onto Workspace Drive)
```powershell
# Load workspace-local cache, temp, and HuggingFace environment variables
. .\scripts\env.ps1

# Verify Python 3.12 runtime, disk space, and dry-run invariant
.\.venv\Scripts\python.exe -m triage.cli check-env

# Validate all Blueprint YAML schemas (taxonomy, priority, train, rules)
.\.venv\Scripts\python.exe -m triage.cli validate-configs
```

### POSIX (Linux / macOS)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ml]"
make check-env
make validate-configs
```

### Environment Variables (`.env.example`)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `TRIAGE_DRY_RUN` | `true` | **Fail-closed safety guard.** FastAPI refuses to boot if set to `false`. |
| `TRIAGE_DB_PATH` | `data/triage.db` | SQLite WAL database path (container uses `/var/lib/triage/triage.db`). |
| `TRIAGE_HOST` / `TRIAGE_PORT` | `127.0.0.1` / `8000` | Uvicorn bind address and port. |
| `GITHUB_WEBHOOK_SECRET` | *(empty — fail closed)* | HMAC-SHA256 secret for `/webhooks/github`. |
| `GITHUB_TOKEN` | *(optional, read-only)* | Only used by optional `S2` GraphQL collector or higher rate-limit public repo import. Never written to GitHub, never logged. |

---

## 2. User Guide (Atelier Tactical Console)

Start the local server:
```powershell
.\.venv\Scripts\python.exe -m triage.cli serve
```
Open **http://127.0.0.1:8000/** in any modern browser (no internet required).

1. **`SEC 01 // The Queue` (`/`):**
   - Click **"Load 20 Offline Demo Issues"** to immediately triage 20 curated scenarios (crashes, security advisories, keyword-stuffed spam, Trojan-Source bidi + prompt injection, semantic duplicates, non-English Chinese/German, and ambiguous 2-word reports).
   - Filter live via HTMX by **All Issues**, **Needs Human Review**, **Critical (P0/P1)**, **Security Flagged**, **Repository**, **Class**, or keyword search.
   - Use keyboard shortcuts (`j`/`k` row focus, `Enter` inspect, `a` accept, `?` legend, `Esc` close) or toggle **`KEYS: ON/OFF`** anytime (WCAG 2.1.4).
   - Export filtered queue via **Export CSV** (formula-injection neutralized) or **Export JSON**.
2. **`SEC 02 // Issue Inspector` (`/issues/{id}`):**
   - Inspect server-sanitized Markdown (`markdown-it-py` + `nh3`).
   - Click **"Highlight Phrases (Fast Linear)"** (`< 2 ms`) or **"Run ONNX Occlusion (~1.1s)"** for token/phrase attribution.
   - Review 4-class calibrated probability bars, creation-time priority rationale, anti-stuffing & security-advisory alerts, 5-item completeness checklist with **"Copy Dry-Run Draft Reply"** (never auto-posted), and top-3 same-repo semantic duplicates (`cosine > 0.82`).
   - Submit **Accept Recommendation**, **Override Class**, or **Override Priority** — written permanently to the trigger-protected append-only `audit_overrides` table.
3. **`SEC 03 // Ingest & Sandbox` (`/import`):**
   - Import public GitHub issues (`owner/repo`, SSRF-allowlisted to `api.github.com`), upload a `.jsonl` or `.csv` batch (up to `500` issues), or run the **1-Click Adversarial Security & Abstention Sandbox**.
4. **`SEC 04 // Evaluation Vault` (`/eval`):**
   - Inspect verified `results/` tables: Model Ladder (`M0`–`M4`), `text_raw` vs. `text_stripped` shortcut ablation, per-repo unseen generalization, coverage-vs-precision SVG chart + table, and creation-time priority metrics.
5. **`SEC 05 // Model Card & Security` (`/about`):**
   - Inspect live C5 SHA-256 verification status across all `13` artifacts in `results/manifest.json`, C1–C8 security controls, disclosed limitations, and the global append-only audit trail.

---

## 3. REST & Webhook API Reference

OpenAPI Swagger documentation is served interactively at `/api/docs` (and schema at `/openapi.json`). All error responses follow **RFC 7807 (`application/problem+json`)**.

| Method & Path | Purpose | Key Status Codes |
| :--- | :--- | :--- |
| `GET /health` | Liveness, active model (`M4` vs. `M1` fallback), C5 manifest status, SQLite WAL & dry-run check | `200` |
| `GET /metrics` | Queue totals, needs-review count, security count, override counts, latency telemetry | `200` |
| `GET /api/v1/evaluation` | Verified `results/*.json` & `results/*.csv` evaluation payload | `200` |
| `GET /api/v1/repositories` | Repositories persisted in SQLite with issue & review counts | `200` |
| `GET /api/v1/queue` | Ranked triage queue (`P0->P3`, confidence) with filters (`repo`, `status_filter`, `primary_class`, `q`, `limit`, `offset`) | `200` |
| `GET /api/v1/queue/export` | Export ranked queue as `format=json` or formula-safe `format=csv` | `200` |
| `GET /api/v1/issues/{id}` | Full issue detail, sanitized HTML, probabilities, checklist, same-repo duplicates (`> 0.82`), and audit history | `200`, `404` |
| `POST /api/v1/issues/{id}/explain` | On-demand phrase attribution (`?mode=linear` `<2 ms` or `?mode=onnx_occlusion` `~1.1 s`) | `200`, `404`, `422` |
| `POST /api/v1/triage` | Triage and persist a single issue (`title <= 300`, `body <= 20,000`) | `200`, `413`, `422`, `429` |
| `POST /api/v1/batch` | Triage and persist a JSON array of up to `500` issues | `200`, `413`, `422`, `429` |
| `POST /api/v1/batch/upload` | Upload `.jsonl` or `.csv` file (up to `500` issues) | `200`, `413`, `422`, `429` |
| `POST /api/v1/feedback` | Record immutable maintainer `accept`, `override_class`, or `override_priority` in `audit_overrides` | `200`, `404`, `422` |
| `GET /api/v1/audit` | Read global append-only audit override log | `200` |
| `POST /api/v1/import/github` | Read-only SSRF-protected import of public GitHub issues (`owner/repo`, `limit <= 100`) | `200`, `400`, `422`, `502` |
| `POST /api/v1/import/demo` | Load bundled 20-issue offline demo set (`data/sample/demo_issues.jsonl`) | `200` |
| `POST /api/v1/sandbox/run` | Execute curated adversarial scenarios (`keyword_stuffing`, `trojan_bidi_prompt_injection`, `ambiguous_short`, `unsigned_webhook`) | `200`, `422` |
| `POST /webhooks/github` | HMAC-SHA256 verified (`X-Hub-Signature-256`) + persistent UUID replay-protected (`X-GitHub-Delivery`) GitHub webhook receiver | `200`, `202`, `401`, `409`, `413` |

---

## 4. Hardened Docker Deployment (`--read-only` + SQLite WAL)

`Dockerfile` runs as unprivileged user `garvis` (`UID 10001`) with `TRIAGE_DRY_RUN=true`. `docker-compose.yml` mounts a persistent volume at `/var/lib/triage` for SQLite WAL (`triage.db`, `-wal`, `-shm`) while enforcing a read-only root filesystem:

```bash
# Build and start hardened container
docker compose up --build -d

# Verify healthcheck
curl -s http://127.0.0.1:8000/health

# Direct docker run equivalent
docker build -t garvis:1.0.0 .
docker run --rm -p 8000:8000 \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  -v garvis_wal_data:/var/lib/triage \
  --cap-drop=ALL \
  --security-opt no-new-privileges:true \
  -e TRIAGE_DRY_RUN=true \
  -e TRIAGE_DB_PATH=/var/lib/triage/triage.db \
  garvis:1.0.0
```

> **Verification Disclosure:** Docker Engine/Desktop is not installed on the local development host, so live container execution is recorded as `BLOCKED` in [docs/SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) until executed on a Docker-enabled host.

---

## 5. Reproducibility & CLI Commands

| CLI Command | Equivalent `Makefile` Target | Purpose |
| :--- | :--- | :--- |
| `python -m triage.cli check-env` | `make check-env` | Verify Python 3.12, drive isolation, caches, and disk space |
| `python -m triage.cli validate-configs` | `make validate-configs` | Validate all YAML schemas (`label_map`, `priority_map`, `train`, `priority_rules`) |
| `python -m triage.cli reproduce` | `make reproduce` | Verify C5 SHA-256 manifest (`13` artifacts) and verify frozen `v2_1` evaluation summaries on CPU |
| `python -m triage.cli train-phase3` | — | Re-train `M0`–`M2` + `M4` OOF stacker, `val_cal` calibration, `t=0` priority, duplicate eval, and CPU benchmark from frozen splits |
| `python -m triage.cli benchmark-cpu --samples 40` | — | Run authentic single-issue CPU latency, ONNX size, RSS, and occlusion benchmark |
| `python -m triage.cli ingest-m3 --model-dir models/m3_distilroberta` | — | Verify SHA-256 & provenance of external Colab/Kaggle T4 M3 bundle and run paired-bootstrap selection gate |
| `python -m triage.cli serve` | `make run` | Launch FastAPI + Atelier Tactical Console |
| `python -m triage.cli purge-data` | `make purge-data` | Safely delete local SQLite database and `-wal`/`-shm` files |
