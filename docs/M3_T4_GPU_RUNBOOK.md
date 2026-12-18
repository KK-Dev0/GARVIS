# GARVIS — M3 (`distilroberta-base`) Colab / Kaggle T4 GPU Runbook

**Status:** **BLOCKED ON EXTERNAL T4 GPU SESSION** (Local hardware is Intel i3-5010U dual-core CPU, 12 GB RAM, CPU-only; no GPU execution has been fabricated).

## Exact User Action Required to Complete Optional M3 GPU Fine-Tuning

1. **Upload Frozen Inputs to Colab / Kaggle T4 GPU Runtime:**
   - `data/splits/frozen_splits.json` (`SHA-256: b8939f93619c79865e3c7f2b2c4afa8d42e3251288f94906633a95b7f41470a5`)
   - `data/processed/t2_primary_deduped_v2_1.parquet` (`SHA-256: 1f96f721b58731163c426b78b90d9ffaebbe23d3ea1b111d98bb57c1d443fcb6`)
   - Open [`notebooks/colab_finetune_m3.ipynb`](../notebooks/colab_finetune_m3.ipynb) and run Cells 1–4 on a T4 GPU (~20–30 minutes across seeds `[42, 1337, 2026]`).
2. **Download Exported Artifacts Strictly to `D:`:**
   - Place `model_int8.onnx`, `tokenizer.json`, and `m3_gpu_provenance.json` inside `models/m3_distilroberta/`.
3. **Run Local C5 Verification & Evidence-Based Selection Gate:**
   ```powershell
   . .\scripts\env.ps1
   .\.venv\Scripts\python.exe -m triage.cli ingest-m3 --model-dir models\m3_distilroberta
   ```
   This verifies SHA-256 hashes, enforces the `<= 150 MB` combined ONNX budget (`bge-small` 32.24 MB + `distilroberta` ~82 MB), benchmarks real local i3-5010U CPU `p95 <= 300 ms`, evaluates on all frozen splits, fits `val_cal` temperature scaling, and promotes `M3` **only** if 1,000-sample paired bootstrap beats `M4` on `val_select` Macro-F1 at `p < 0.05`.
