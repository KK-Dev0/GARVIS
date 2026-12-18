# GARVIS — GitHub Automated Repository Validation & Intelligence System

**Your Repository. Our Intelligence.**

> **Competition Context:** Doomsnight ML Sprint 2026 — Tier 3, Problem 03 (Open-Source GitHub Issue Auto-Triage)  
> **Authoritative Specification:** `Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt` (Blueprint v4.0)  
> **Runtime Status:** Full-stack production pipeline verified through Phase 6 (Security Core C1–C8, SQLite WAL Persistence, Verified 37-Repo Frozen 2D Splits, CPU-Quantized `M4` OOF Stacker + Temperature Calibration + Creation-Time Priority + Duplicates, FastAPI REST/Webhook Backend, Atelier Tactical Console UI with HTMX + `@alpinejs/csp`, and Playwright/WCAG 2.2 AA `axe-core` E2E Verification). See [docs/STATUS.md](docs/STATUS.md) and [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md) for the exact acceptance matrix including explicitly `WAIVED` and `BLOCKED` external items.

---

## One-Sentence Architecture Pitch

A calibrated, maintainer-in-control GitHub issue triage console that classifies issues into `{bug, feature, documentation, question}`, estimates creation-time priority (`P0–P3`), retrieves semantic duplicates, checks missing reproduction details, abstains safely when uncertain, and defends against hostile issue text—running deterministically on CPU (`32.24 MB` int8 ONNX, `225.18 ms` p95 on an Intel i3-5010U) with **zero generative LLMs in the decision path** and **zero automatic GitHub writes**.

---

## Key Differentiators

1. **Zero-LLM Deterministic CPU Architecture:** No API keys, zero prompt-injection execution risk, `100%` reproducible predictions, `32.24 MB` total ONNX footprint (`<= 150 MB` budget), `225.18 ms` p95 single-issue CPU latency (`<= 300 ms` budget on a dual-core i3-5010U), and `1,001.69 MiB` (`0.978 GiB`) RSS (`<= 1.1 GB` budget).
2. **2D Orthogonal Leakage-Safe Evaluation (`Protocol T1`):** Frozen splits (`data/splits/frozen_splits.json`, `SHA-256: b8939f93...`) enforce strict repository-disjointness (`test_repos`, 6 completely unseen repositories), temporal separation (`test_temporal`, 60-day window), pre-split star-bounded semantic deduplication (`cosine > 0.95`), template/prefix stripping (`text_stripped`), and zero post-creation (`t > 0`) features in priority estimation.
3. **Calibrated Selective Prediction (`>= 90%` Precision Gate):** Temperature Scaling (`T = 1.1306`) and abstention threshold (`tau = 0.86`) fit strictly on `val_cal` achieve **`91.85%` accepted precision** on completely unseen repositories (`test_repos`) and **`96.84%`** on future issues (`test_temporal`), routing ambiguous and non-English (`601/601`) issues safely to `"Needs Human Review"`.
4. **Defense-in-Depth Security (C1–C8):** NFKC/bidi/zero-width normalization & HTTP `413` limits, HMAC-SHA256 replay-protected GitHub webhooks (`401`/`409`), server-side `markdown-it-py(html=False)` + `nh3` + strict `default-src 'self'` CSP, `api.github.com`-only SSRF allowlist (`follow_redirects=False`), SHA-256 `results/manifest.json` verification with zero `pickle`/`joblib`, pre-persistence PII/secret redaction, fail-closed `TRIAGE_DRY_RUN=true` startup guard, and anti-keyword-stuffing (`max P1`) + security-intent (`min P1`) guardrails.
5. **Atelier Tactical Console (Zero React/Node, WCAG 2.2 AA):** Semantic HTML5 + custom CSS tokens (`Dark`/`Light`) + Jinja2 + offline-vendored HTMX 2.0 + `@alpinejs/csp`. Independently verified via headless Chrome Playwright + `axe-core@4.10.2` (**`0` total violations** across all 5 dark views and light mode, **`0` console/CSP errors**, and `320px` 400% zoom reflow).

---

## Verified Results Summary (`results/`)

All numbers below are measured directly from frozen splits (`data/splits/frozen_splits.json`) on template-stripped text (`text_stripped`) and traced to `results/phase3_summary.json`, `results/model_comparison.csv`, `results/ablations.csv`, `results/calibration_report.json`, `results/priority_eval.json`, `results/duplicate_eval.json`, and `results/cpu_latency_benchmark.json`.

### 1. Four-Class Issue Type Model Ladder (`bug`, `feature`, `documentation`, `question`)

| Model | `val_select` Macro-F1 (`80,990`) | `test_repos` Acc (`35,849`) | `test_repos` Macro-F1 | `test_repos` Worst-Repo F1 | `test_temporal` Acc (`3,239`) | `test_temporal` Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_Majority` | `0.1785` | `63.56%` | `0.1943` | `0.1667` | `69.06%` | `0.2043` |
| `M0_Keyword_Rule` | `0.4057` | `48.38%` | `0.3151` | `0.2425` | `74.00%` | `0.5010` |
| `M1_TFIDF_LogReg` *(fallback)* | `0.5586` | `84.82%` | `0.6046` | `0.5639` | `89.23%` | `0.7042` |
| `M1_TFIDF_LinearSVM_Ref` | `0.5688` | `85.30%` | `0.6075` | `0.5854` | `89.47%` | `0.7101` |
| `M2_BGE_Small_LogReg` | `0.5518` | `79.56%` | `0.5405` | `0.5375` | `83.58%` | `0.6219` |
| **`M4_OOF_Stacker_M1_M2`** *(selected)* | **`0.6436`** | **`80.17%`** | `0.5913` *(mean per-repo `0.7467`)* | **`0.6606`** (`scikit-learn`) | **`87.19%`** | **`0.7076`** |
| `M3_DistilRoBERTa_INT8` | *BLOCKED (pending external Colab/Kaggle T4 GPU run; turnkey notebook ready)* | — | — | — | — | — |

- **M4 Retention Gate:** `+0.0850` Macro-F1 over `M1` on `val_select` (`1,000`-sample paired bootstrap `p = 0.000999 < 0.05`); improves Macro-F1 on **6 of 6** unseen repositories (`+0.0968` on worst unseen repository).
- **Template Shortcut Ablation (`text_raw` vs. `text_stripped`):** Removing GitHub issue-form prefixes and template headers eliminates `+0.0149` (`val_select`), `+0.0195` (`test_repos`), and `+0.0366` (`test_temporal`) Macro-F1 shortcut inflation on `M1` (`+0.0406` on 120-issue live ONNX `M2` spot check).

### 2. Calibration, Priority, Duplicates & CPU Hardware Footprint

| Capability | Verified Measurement | Blueprint v4.0 Target | Source File |
| :--- | :--- | :--- | :--- |
| Selective Precision (`test_repos`, `tau=0.86`) | **`91.85%`** (`17.88%` coverage) | `>= 90%` precision | `results/calibration_report.json` |
| Selective Precision (`test_temporal`, `tau=0.86`) | **`96.84%`** (`36.18%` coverage) | `>= 90%` precision | `results/calibration_report.json` |
| Non-English Slice (`n=601`, 9 languages) | Acc `71.71%`, F1 `0.6748`, **`601/601` abstained** | Safe human routing | `results/calibration_report.json` |
| Creation-Time Priority (`t=0` Ordinal + CF5) | `val_select` QWK `0.3425` (`P0+P1` rec `87.81%`); `test_repos` QWK `0.0831`; `test_temporal` QWK `0.0899` (`98.65%` `P0+P1` rec); `4/4` adversarial probes pass | Zero `t > 0` features; anti-stuffing `max P1` | `results/priority_eval.json` |
| Causal Linked Duplicates (`n=33`) | HitRate@3 **`69.70%`** (`63.64%` at `> 0.82`), MRR `0.5520` | Shared `bge-small` ONNX | `results/duplicate_eval.json` |
| Single-Issue CPU Latency (i3-5010U, `batch=1`) | Primary `p50 = 116.98 ms`, **`p95 = 225.18 ms`**; M1 fallback `p95 = 81.37 ms` | `p95 <= 300 ms` | `results/cpu_latency_benchmark.json` |
| Model Footprint & Process Memory | **`32.24 MB`** ONNX (`13` C5-verified artifacts), **`1,001.69 MiB`** RSS | `<= 150 MB` ONNX, `<= 1.1 GB` RSS | `results/cpu_latency_benchmark.json` |
| Offline Demo Golden Suite (`n=20`) | `13/20` raw match, **`2/2` (`100%`) auto-accepted precision**, `7/7` hard/adversarial routed to Human Review | Zero silent regressions | `tests/golden/test_golden_demo_20.py` |

---

## 60-Second Quickstart

### Windows PowerShell (5.1+, caches isolated on workspace drive)

```powershell
# 1. Isolate caches & temp directories on workspace drive (recommended)
. .\scripts\env.ps1

# 2. Verify environment & YAML configuration schemas
.\.venv\Scripts\python.exe -m triage.cli check-env
.\.venv\Scripts\python.exe -m triage.cli validate-configs

# 3. Verify SHA-256 manifest & reproduce frozen evaluation metrics
.\.venv\Scripts\python.exe -m triage.cli reproduce

# 4. Launch GARVIS FastAPI + Atelier Tactical Console (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m triage.cli serve
```

Then open **http://127.0.0.1:8000/** and click **"Load 20 Offline Demo Issues"** to exercise the ranked queue, issue inspector, fast linear & ONNX phrase attribution, duplicate detection, 5-item completeness checklist with dry-run copyable draft replies, append-only human override audit log, and 1-click Adversarial Security Sandbox—100% offline.

### Linux / macOS (POSIX)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ml]"
make check-env && make validate-configs && make reproduce
make run
```

### Hardened Docker (`--read-only` root filesystem + SQLite WAL volume)

```bash
docker compose up --build
```

*(See [docs/API_AND_DEPLOYMENT.md](docs/API_AND_DEPLOYMENT.md) for full installation, REST/OpenAPI reference, webhook setup, and hardened container deployment.)*

---

## System Architecture

```text
GitHub Webhook (HMAC-SHA256) / Public Repo Import (SSRF-Allowlisted) / Batch Upload / Demo
                                       │
                                       ▼
          ┌────────────────────────────────────────────────────────┐
          │ Security Core (C1–C8): NFKC + Bidi Strip + HTTP 413    │
          │ + PII/Secret Scrubbing + Prompt-Injection Telemetry    │
          └────────────────────────────┬───────────────────────────┘
                                       │
        ┌──────────────────────────────┼──────────────────────────────┐
        ▼                              ▼                              ▼
M1 TF-IDF LogReg           Shared BAAI/bge-small-en-v1.5      10 Creation-Time (t=0)
(safetensors + JSON,       int8 ONNX (32.24 MB, C5 SHA-256)   Structural Features
 automatic fallback)          ├──► M2 Semantic LogReg         (Zero t>0 Leakage)
        │                     └──► Same-Repo Duplicates (>0.82)       │
        └──────────────┬───────────────┘                              │
                       ▼                                              ▼
        M4 5-Fold GroupKFold OOF Stacker              Ordinal Priority Estimator
        + val_cal Temperature Scaling (T=1.13)        + Anti-Stuffing (max P1)
        + Abstention Gate (tau=0.86, >=90% Prec)      + Security-Intent (min P1)
                       │                                              │
                       └──────────────────┬───────────────────────────┘
                                          ▼
        SQLite WAL (SQLAlchemy 2.0, Trigger-Protected Append-Only Audit Log)
                                          │
                                          ▼
        Atelier Tactical Console (Jinja2 + HTMX + Alpine CSP, WCAG 2.2 AA, DRY-RUN)
```

---

## Honest Limitations & Governance Disclosures

1. **Waived Human Gold Set (`BP-13` / `BP-14`):** Independent blind human 150-issue Pass-1 and `>= 24`-hour 50-issue Pass-2 re-annotation were explicitly **WAIVED** by project-owner instruction for this release. The existing `s3_gold_pass1_reviewed_adjudicated.csv` (`annotator_id = AI_ASSISTED_REVIEW`) is strictly excluded from all training, calibration, and reported evaluation metrics, and `s3_gold_key_SEALED.json` remains unopened.
2. **M3 Transformer GPU Training (`BLOCKED` Locally):** Local hardware is CPU-only (Intel i3-5010U). Complete turnkey Colab/Kaggle T4 fine-tuning (`notebooks/colab_finetune_m3.ipynb`), SHA-256 manifest ingestion (`triage ingest-m3`), and paired-bootstrap selection gating (`src/triage/eval/m3_ingest.py`) are implemented and unit-tested; see [docs/M3_T4_GPU_RUNBOOK.md](docs/M3_T4_GPU_RUNBOOK.md).
3. **Priority Weak Supervision:** Cross-repository weak CF5 priority QWK is `0.0831` (`test_repos`), confirming that GitHub priority labels reflect repo-specific conventions. Priority is presented strictly as an explainable recommendation backed by human override.
4. **On-Demand ONNX Occlusion Latency:** On a dual-core i3-5010U CPU, 24-variant ONNX occlusion runs in `1,118.10 ms` p50 (exceeding the `45 ms` aspirational target). Fast deterministic linear phrase attribution (`< 2 ms`) is the default button in the Issue Inspector, with ONNX occlusion explicitly labeled `(~1.1s)`.
5. **External Verification Items:** Docker Desktop is not installed on the local development host (hardened `Dockerfile` and `docker-compose.yml` are written and statically reviewed, pending live container smoke test); automated WCAG 2.2 AA `axe-core` passed with `0` violations across all 5 views + light mode, while manual NVDA screen-reader and Lighthouse interactive passes remain pending a human assistive-tech session.

---

## Documentation Index

- [MODEL_CARD.md](MODEL_CARD.md) — Model architecture, verified metrics, hardware benchmarks, and ethical limits.
- [DATASHEET.md](DATASHEET.md) — Gebru et al. datasheet for the 37-repo Scenario T2 corpus & Protocol T1 frozen splits.
- [SECURITY.md](SECURITY.md) — Threat model, C1–C8 security controls, dry-run guarantee, and data purge policy.
- [ACCESSIBILITY.md](ACCESSIBILITY.md) — WCAG 2.2 AA compliance evidence, real `axe-core` & 400% zoom results, and keyboard guide.
- [docs/API_AND_DEPLOYMENT.md](docs/API_AND_DEPLOYMENT.md) — Installation, User Guide, REST/Webhook API reference, Docker & Reproducibility guide.
- [docs/M3_T4_GPU_RUNBOOK.md](docs/M3_T4_GPU_RUNBOOK.md) — Turnkey Colab/Kaggle T4 GPU execution & local C5 ingestion runbook for M3.
- [docs/qa_prep.md](docs/qa_prep.md) — Technical Judge Q&A defence backed by exact verified numbers from `results/`.
- [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md) — Blueprint v4.0 §11 Quality Gate & full requirement acceptance matrix.
- [docs/STATUS.md](docs/STATUS.md) — Live component-level implementation & verification ledger.
- [LICENSE](LICENSE) — MIT License.
