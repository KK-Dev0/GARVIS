# GARVIS — GitHub Automated Repository Validation & Intelligence System

**Your Repository. Our Intelligence.**

> **Status: Phase 1 Final Audit Complete (Security Core & SQLite WAL Persistence)**  
> Built for the **Doomsnight ML Sprint 2026** (Tier 3 — Problem 03: Open-Source GitHub Issue Auto-Triage) under staged, verification-gated execution against `Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt` (Blueprint v4.0). See [docs/STATUS.md](docs/STATUS.md) for the exact breakdown of Specified, Implemented, Tested, Verified, and Pending components.

## One-Sentence Architecture Pitch

A calibrated, maintainer-in-control GitHub triage system that classifies issues into `{bug, feature, documentation, question}`, estimates creation-time priority (`P0–P3`), abstains when uncertain, and defends against hostile issue text—running quantized on CPU without generative LLMs in the decision path.

## Safety & Integrity Invariants

- **Dry-Run Default:** Automatic GitHub writes (comments, closing issues, mutating labels/repos) are permanently disabled by default (`TRIAGE_DRY_RUN=true`).
- **Zero Pickle/Joblib:** Model artifacts are strictly serialized in `.onnx`, `.safetensors`, and `.json` formats verified via SHA-256 checksums in `results/manifest.json`.
- **Zero Generative LLMs:** Inference is deterministic and local on CPU.
- **No Fabricated Results:** Evaluation metrics and benchmarks are populated exclusively by verified pipeline runs.

## Phase 0 Quick Verification (Windows PowerShell)

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -m triage.cli check-env
.\.venv\Scripts\python.exe -m triage.cli validate-configs
.\.venv\Scripts\python.exe -m pytest
```
