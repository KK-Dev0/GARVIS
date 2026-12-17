# GARVIS — Stage D (Option D1) Colab / Kaggle T4 GPU Runbook

**Authoritative Specification:** Blueprint v4.0 (`[AUDIT-2.3]`, `BP-11`, `C5`, `B8`)  
**Notebook:** `notebooks/garvis_stage_d_bge_t4_embed.ipynb`  
**Local Export & Verification CLI:** `python -m triage.dedupe.gpu_handoff`  
**Security Boundary:** NEVER upload `.env`, `GITHUB_TOKEN`, raw S1/S2 datasets, or personal credentials to Colab, Google Drive, or Kaggle. Upload **ONLY** the minimal C6-scrubbed 3-column Parquet (`row_index`, `record_uid`, `text_stripped`) and its SHA-256 manifest.

---

## Step 1 — Local Export (Already Completed on `D:`)

Re-runnable anytime (read-only on `t2_primary_cleaned.parquet`, never modifies raw or cleaned data):

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -m triage.dedupe.gpu_handoff export
```

Outputs on `D:` under `data/processed/gpu_handoff/`:
1. `t2_primary_embed_input.parquet` — strictly 3 columns (`row_index`, `record_uid`, `text_stripped`), C6-scrubbed, `0` forbidden `t > 0` columns, `0` unredacted secret patterns.
2. `t2_primary_embed_input_manifest.json` — exact row count (`228,869`), `input_parquet_sha256`, `record_uid_order_sha256`, preprocessing contract, and pinned Hugging Face SHA-256 digests for `BAAI/bge-small-en-v1.5`.

---

## Step 2 — Run on Google Colab T4 GPU (Option A) OR Kaggle T4 GPU (Option B)

### Option A: Google Colab (T4 GPU)
1. In Google Drive, create folder `MyDrive/garvis_stage_d/` and upload **only** these 2 files:
   - `data/processed/gpu_handoff/t2_primary_embed_input.parquet`
   - `data/processed/gpu_handoff/t2_primary_embed_input_manifest.json`
2. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/garvis_stage_d_bge_t4_embed.ipynb`.
3. Select **Runtime -> Change runtime type -> T4 GPU** (Python 3).
4. Run Cells 1 through 7 in order:
   - **Cell 1:** Confirms CUDA GPU (`nvidia-smi`) and mounts Drive for resumable checkpoints.
   - **Cell 2:** Verifies `t2_primary_embed_input.parquet` SHA-256, `228,869` rows, and `record_uid_order_sha256`.
   - **Cell 3:** Downloads `BAAI/bge-small-en-v1.5` (`config.json`, `tokenizer.json`, `model.safetensors` — **zero `.bin` pickle**) and fails closed on any SHA-256 mismatch.
   - **Cell 4:** Loads FP32 safetensors model on CUDA with exact Blueprint B8 Head+Tail (`[CLS] + 190 + 64 + [SEP] = 256`), CLS pooling, and L2 normalization.
   - **Cell 5 (Mandatory Pre-Run Benchmark):** Benchmarks `512` stratified rows (`batch_size=128` vs `256`) and prints measured `issues/sec`, `ms/issue`, peak VRAM, and revised full-corpus ETA before full execution.
   - **Cell 6:** Encodes all `228,869` rows in `8,192`-row resumable memmap chunks (`t2_primary_bge_embeddings.npy` + `t2_primary_bge_embeddings_ckpt.json`). If disconnected, simply re-run Cells 1–6 to resume from the last completed chunk.
   - **Cell 7:** Validates `(228869, 384)`, `float32`, `100% finite`, L2 norm error `< 1e-4`, and writes `t2_primary_bge_embeddings_provenance.json` with exact `embeddings_sha256`.
5. Download the 2 output files from `MyDrive/garvis_stage_d/` back to `D:\New folder\Desktop\My_Projects\doomsnight-issue-triage\data\processed\gpu_handoff\`:
   - `t2_primary_bge_embeddings.npy` (`~335.3 MB`)
   - `t2_primary_bge_embeddings_provenance.json`

### Option B: Kaggle Notebooks (T4 GPU)
1. Create a **Private** Kaggle Dataset named `garvis-stage-d-input` containing only `t2_primary_embed_input.parquet` and `t2_primary_embed_input_manifest.json`.
2. Create a new Kaggle Notebook, import `notebooks/garvis_stage_d_bge_t4_embed.ipynb`, attach `garvis-stage-d-input`, enable **Accelerator: GPU T4 x2** (or T4 x1) + **Internet: On** (to fetch verified Hugging Face artifacts).
3. Run Cells 1–7 and download `t2_primary_bge_embeddings.npy` + `t2_primary_bge_embeddings_provenance.json` from `/kaggle/working/garvis_stage_d/` into `D:\...\data\processed\gpu_handoff\`.

---

## Step 3 — Local Post-Transfer Verification & Exact `cosine > 0.95` Clustering on `D:`

Once the 2 files are placed in `data/processed/gpu_handoff/`, execute locally on `D:`:

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -m triage.dedupe.gpu_handoff verify-and-cluster
```

This command enforces Safeguards #9–#15 fail-closed:
- Verifies post-transfer SHA-256 of `t2_primary_bge_embeddings.npy` against `t2_primary_bge_embeddings_provenance.json`.
- Verifies pinned upstream model & tokenizer SHA-256 digests (`zero pickle`).
- Verifies exact `228,869`-row `record_uid_order_sha256` alignment against `data/processed/t2_primary_cleaned.parquet`.
- Verifies `shape == (228869, 384)`, `dtype == float32`, `100% finite`, L2 unit norms, and runs a `16`-row cosine parity check against local C5-verified `BgeSmallOnnxEmbedder` (`mean cosine >= 0.98`).
- Executes local exact blocked `cosine > 0.95` clustering, preserving `t2_primary_cleaned.parquet` and `t2_future_drift_cleaned.parquet` completely untouched.

---

## Stage D v2 Remediation Runbook (Post-Stage-C Data Hygiene — `BP-09`/`BP-10`/`BP-11`)

After Stage C `v2` stripped CPython BPO migration cards (`44,890` issues, `31,529` embedded `closed_at` leaks), Swift Jira metadata tables (`11,227` issues), HTML comments (`35,387` issues), and Rust `mergebot` notices (`174` dropped), **`91,245 / 227,632` (`40.08%`)** primary rows have modified `text_stripped` while **`136,387` (`59.92%`)** remain byte-identical to `v1` (`t2_primary_bge_embeddings.npy`, `SHA-256: 9900b162...`).

**Versioned Notebook:** `notebooks/garvis_stage_d_v2_bge_t4_embed.ipynb` *(preserves original v1 notebook `354e1d1c...` untouched)*  
**Export Directory on `D:`:** `data/processed/gpu_handoff_v2/`

### Option 1 (Recommended — Fast Delta Patch, ~6.6 min on T4 GPU)
1. Upload **only** these 2 C6-scrubbed files (`0` secrets, `0` `t > 0` cols) to `MyDrive/garvis_stage_d_v2/` (Colab) or Kaggle Dataset `garvis-stage-d-v2-input`:
   - `data/processed/gpu_handoff_v2/t2_v2_changed_embed_input.parquet` (`21.73 MB`, `91,245` rows, `SHA-256: 7ea534f5...`)
   - `data/processed/gpu_handoff_v2/t2_v2_changed_embed_input_manifest.json`
2. Open `notebooks/garvis_stage_d_v2_bge_t4_embed.ipynb` on a **T4 GPU** runtime with `RUN_MODE = "delta_patch"` (default) and run Cells 1–7.
3. Download the 2 outputs back to `data/processed/gpu_handoff_v2/`:
   - `t2_v2_changed_bge_embeddings.npy` (`~133.6 MB`)
   - `t2_v2_changed_bge_embeddings_provenance.json`
4. Run the single fail-closed local finalization command on `D:` (assembles & verifies row-aligned `227,632 x 384` v2 embeddings with **32-row stratified INT8 ONNX parity `>= 0.98` on both reused & patched strata**, runs star-bounded `cosine > 0.95` dedup with zero transitive chaining, freezes `data/splits/frozen_splits.json`, rebuilds `eval_slices_v2`, and refreshes post-dedup blank `gold_audit_v2_post_dedup`):

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -m triage.clean.remediation_finalize --mode delta_patch
```

### Option 2 (Full Corpus Regeneration, ~16.6 min on T4 GPU)
1. Upload `t2_v2_full_embed_input.parquet` (`77.72 MB`, `227,632` rows, `SHA-256: fe224e04...`) + `t2_v2_full_embed_input_manifest.json`.
2. Set `RUN_MODE = "full_regen"` in Cell 1 of `notebooks/garvis_stage_d_v2_bge_t4_embed.ipynb` and run Cells 1–7.
3. Transfer `t2_v2_full_bge_embeddings.npy` + `t2_v2_full_bge_embeddings_provenance.json` into `data/processed/gpu_handoff_v2/` and execute:

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -m triage.clean.remediation_finalize --mode full_regen
```
