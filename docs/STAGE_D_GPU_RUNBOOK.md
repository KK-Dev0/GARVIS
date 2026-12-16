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
- Executes local exact blocked `cosine > 0.95` Union-Find clustering (`find_near_duplicate_clusters()`), preserving `t2_primary_cleaned.parquet` and `t2_future_drift_cleaned.parquet` completely untouched and writing:
  - `data/processed/t2_primary_deduped.parquet`
  - `data/processed/t2_semantic_dedup_clusters.jsonl`
  - `data/processed/t2_semantic_dedup_report.json`
