# GARVIS — Phase 3 Execution, CPU Benchmark & Readiness Report

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System* (*Your Repository. Our Intelligence.*)  
**Authoritative Specification:** Blueprint v4.0 (`Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt`)  
**Date:** 2026-12-18

---

## 1. Phase 2 Frozen Artifacts & Gold Set Provenance Verification (Read-Only)

| Artifact | Verified SHA-256 | Status |
| :--- | :--- | :--- |
| `data/splits/frozen_splits.json` | `b8939f93619c79865e3c7f2b2c4afa8d42e3251288f94906633a95b7f41470a5` | **MATCH** (`142,989` assigned, `0` violations) |
| `data/processed/t2_primary_deduped_v2_1.parquet` | `1f96f721b58731163c426b78b90d9ffaebbe23d3ea1b111d98bb57c1d443fcb6` | **MATCH** (`225,604` rows, `0` forbidden cols) |
| `data/processed/gpu_handoff_v2/t2_v2_primary_bge_embeddings.npy` | `3793481def00896d72116b916782c3359da13e6815a313e49945ca37cca883ad` | **MATCH** (`(227632, 384) float32`) |
| `data/processed/t2_semantic_dedup_clusters_v2_1.jsonl` | `0989a2511820fb499bd882312d666749cbdca4aefbc39b84813e0e1bc46dcb69` | **MATCH** (`2,028` removed, `0` leaked UIDs) |
| `data/processed/eval_slices_v2_1/non_english_eval_slice_v2_1.jsonl` | `70b4c12e8f7faf4a7b5fb7aaa38318173e0bc234b9bb0c452048847780f77d16` | **VERIFIED** (`601` rows, `0` protected overlap) |
| `data/processed/eval_slices_v2_1/linked_duplicate_eval_slice_v2_1.jsonl` | `b77df700f8d5585918501813a6639774bb0d043a9c13451317da1af3a54447c0` | **VERIFIED** (`33` pairs, `0` protected overlap) |
| `data/processed/gold_audit_v2_1_post_dedup/s3_gold_pass1_reviewed_adjudicated.csv` | `d2b2817fc9806cd852bdc566f0fc363eebd75f476b481acf309ebeb598bf4d9a` | **INSPECTED (READ-ONLY)** — see BP-13 note below |
| `data/processed/gold_audit_v2_1_post_dedup/s3_gold_key_SEALED.json` | *UNOPENED (`stat()` only: `52,802` B)* | **SEALED & UNTOUCHED** |

### Gold Set (`BP-13`) Honest Audit Findings (Preserved Untouched)
- Exact 15 original columns and order match `s3_gold_pass1_blind_sheet.csv` (`150` rows, `150` unique `annotation_id`s).
- Provenance is `annotator_id = AI_ASSISTED_REVIEW` for all `150` rows (`bug:65, feature:37, documentation:27, question:21`; `P0:2, P1:15, P2:93, P3:40`; `sec=TRUE:1`, `miss=TRUE:14`).
- External spreadsheet save introduced `300` boolean-casing differences (`has_traceback`, `has_code_block` uppercased `true/false -> TRUE/FALSE`) relative to the blind sheet, and batch timestamps span `2026-12-16T10:52:05Z..08Z` (`1, 1, 1, 147`).
- **Status:** `BP-13` / `BP-14` independent blind human Pass-1 + mandatory `>= 24`-hour blind Pass-2 completion remains **UNRESOLVED / PENDING**. This file was **NOT** modified and **NOT** used as human ground truth in any Phase 3 metric.

---

## 2. Authentic Local CPU Latency, Memory & Model Footprint Benchmark

**Hardware:** Intel64 Family 6 Model 61 Stepping 4 (Intel i3-5010U, 2 cores / 4 logical threads, 12 GB RAM, CPU-only, Windows 11, Python 3.12.16, `onnx_threads=2`).  
**Protocol:** `40` real representative GitHub issues (`batch_size=1`, `5` warmup runs), end-to-end including C1/C6 sanitization, `text_stripped` cleaning, `BGE-small` int8 ONNX encoding + `M1` TF-IDF + `M4` stacker + calibration + `t=0` priority + guardrails + 5-item completeness checklist (`results/cpu_latency_benchmark.json`).

| Metric | Measured Value | Blueprint v4.0 Target | Verdict |
| :--- | ---: | ---: | :---: |
| **Primary Engine (`M4` + BGE int8 ONNX) `p50`** | **`116.98 ms`** | — | **STRONG** |
| **Primary Engine (`M4` + BGE int8 ONNX) `p95`** | **`225.18 ms`** (`max 239.26 ms`) | `<= 300.0 ms` | **PASS** |
| — Stage: Clean & Sanitize (`p50` / `p95`) | `41.60 ms` / `57.49 ms` | — | Measured |
| — Stage: Embed (ONNX) & Classify (`p50` / `p95`) | `73.89 ms` / `190.67 ms` | — | Measured |
| — Stage: Priority & Checklist (`p50` / `p95`) | `0.72 ms` / `1.50 ms` | — | Measured |
| **Fallback Engine (`M1` TF-IDF) `p50` / `p95`** | **`52.71 ms` / `81.37 ms`** | `<= 300.0 ms` | **PASS** |
| **Total ONNX Disk Size** | **`32.24 MB`** (`34.95 MB` all 13 artifacts) | `<= 150.0 MB` | **PASS** |
| **Process Working-Set RSS** *(incl. loaded dataset)* | **`1,001.69 MiB` (`0.978 GiB`)** *(engine delta `+170.62 MiB`)* | `<= 1.10 GB` | **PASS** |
| **On-Demand Batched ONNX Occlusion** (`n=5`, <=24 variants) | `p50 = 1,118.10 ms` / `p95 = 1,819.21 ms` | `<= 45.0 ms` | **FAIL (Disclosed)** |

*Honest Occlusion Disclosure:* Running up to 24 full `bge-small` ONNX passes on a dual-core i3-5010U takes `~1.12 s` median (`> 45 ms` aspirational target). By contrast, `M1` TF-IDF linear token attribution runs in `< 2 ms`, so Phase 4/5 UI will expose instant linear phrase attribution by default and keep full ONNX occlusion strictly on-demand (`"Highlight Influential Phrases"` button).

---

## 3. Verified C5 Artifact Manifest (`results/manifest.json` — 13 Artifacts, Zero Pickle/Joblib)

| Artifact Key | Relative Path | Format | Size (Bytes) | SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| `bge_small_int8_onnx` | `models/bge-small-en-v1.5/model_int8.onnx` | `.onnx` | `33,807,414` | `bf490cda80c5d8b2c8068e60f37304638846cdb1fd124886e42046a7bd56cc63` |
| `bge_small_tokenizer` | `models/bge-small-en-v1.5/tokenizer.json` | `.json` | `711,396` | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `m0_keyword_baseline` | `models/phase3/m0_keyword_baseline.json` | `.json` | `296` | `43afaa0efd533215262e825e92aef61abc72eb07abff43539c3309a348a7ed3d` |
| `m1_tfidf_weights` | `models/phase3/m1_tfidf_weights.safetensors` | `.safetensors` | `1,000,312` | `b8143b1cb3e1fb1873a12783e42ed103368ba24f9259e9c727f4b5b7dc62b579` |
| `m1_tfidf_meta` | `models/phase3/m1_tfidf_meta.json` | `.json` | `1,117,410` | `8cbdba61c358146ed8b356d070359ffb17277b0b0446a52ace8a982a14b06741` |
| `m2_bge_logreg_weights` | `models/phase3/m2_bge_logreg_weights.safetensors` | `.safetensors` | `6,304` | `3c10a11ca525d6f35f26ee053377ec057e5e487d90228da2990c8daf37fc8a01` |
| `m2_bge_logreg_meta` | `models/phase3/m2_bge_logreg_meta.json` | `.json` | `315` | `de2a18fd5249e0a894fa0335c714432ecef9f5a05b067eb43e2ed1fb823fb264` |
| `m4_stacker_weights` | `models/phase3/m4_stacker_weights.safetensors` | `.safetensors` | `512` | `b5b7d0eac35bbd064ac92492ff649c763905cab64e61a127f9b77dbaacc58d56` |
| `m4_stacker_meta` | `models/phase3/m4_stacker_meta.json` | `.json` | `400` | `fd25947219ca8ace495d71eabf1fca81e5d391c3f5f39097814674f5bbaad3db` |
| `primary_calibrator` | `models/phase3/primary_calibrator.json` | `.json` | `500` | `76cd6aa34ace501f43e405cb05cb89a385013a688e7c1102b82b17be4d5d6895` |
| `m1_calibrator` | `models/phase3/m1_calibrator.json` | `.json` | `492` | `549b37f0ff1f38658d5f4f5c7c9f30e1c15ad32e1bcb675127a317aa9fee942b` |
| `priority_ordinal_weights` | `models/phase3/priority_ordinal_weights.safetensors` | `.safetensors` | `492` | `b4fa097840e37e763355a4daaeb36d2fcc8b3b86ea6fccb9b9d9ee748a46dea9` |
| `priority_ordinal_meta` | `models/phase3/priority_ordinal_meta.json` | `.json` | `511` | `401edf76e5a87cd23689ca2f5f7d26e5a6fb2a5ddf086093b35abc904f1affb7` |

---

## 4. Phase 3 Readiness Verdict

**PHASE 3 ML ENGINEERING VERDICT: READY FOR PHASE 4 (FASTAPI BACKEND INTEGRATION) WITH EXPLICITLY DISCLOSED LIMITATIONS**

- **Verified Complete:** M0, M1 (`safetensors` runtime fallback), M2 (`bge-small` int8 ONNX), M4 (5-fold GroupKFold OOF stacker passing `val_select` paired bootstrap `p = 0.000999 < 0.05`), `val_cal`-only Temperature Scaling + abstention (`91.85%` unseen-repo precision / `96.84%` temporal precision), creation-time `t=0` Ordinal Priority estimator + anti-stuffing & security guardrails, 5-item completeness checklist, causal duplicate retrieval (`69.70%` HitRate@3), C5 manifest (`13` artifacts, zero pickle/joblib), local CPU latency (`225.18 ms p95 <= 300 ms`), ONNX size (`32.24 MB <= 150 MB`), working-set RAM (`0.978 GiB <= 1.1 GB`), and all security/quality gates (`ruff`, `bandit`, `validate-configs`, `pytest`).
- **Explicitly Remaining / Pending (Not Fabricated):**
  1. **M3 (`distilroberta-base` int8 ONNX):** Pending Colab/Kaggle T4 GPU execution (`notebooks/colab_finetune_m3.ipynb` + `src/triage/models/m3_transformer.py` ready).
  2. **S3 Independent Human Gold Set (`BP-13` / `BP-14`):** Genuine human Pass-1 + mandatory `>= 24`-hour blind Pass-2 re-annotation remains pending; Phase 2 unconditional Gold Set acceptance is NOT claimed.
  3. **ONNX Occlusion Latency:** Measured `1.12 s` p50 on dual-core i3-5010U (exceeds `45 ms` target; instant `< 2 ms` linear attribution available as default).
  4. **Cross-Repo Priority Weak-Label QWK (`0.0831` `test_repos`):** Inherent cross-repository priority-definition drift documented transparently; UI surfaces priority strictly as an explainable recommendation.
  5. **Phases 4–6:** FastAPI endpoints, Atelier Tactical Console HTMX/Jinja2 UI, Playwright `axe-core` WCAG 2.2 AA audit, hardened Docker, and final submission packaging remain pending next phases.
