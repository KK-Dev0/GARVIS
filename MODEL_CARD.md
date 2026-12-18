# MODEL CARD — GARVIS GitHub Issue Auto-Triage Platform

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System* (*Your Repository. Our Intelligence.*)  
**Version:** `1.0.0-release-cpu-verified` (2026-12-18)  
**Specification:** Blueprint v4.0 (`Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt`)

---

## 1. Model Details & Architecture

GARVIS executes **100% deterministic, local CPU inference** with **zero generative LLMs in the decision path**, **zero `pickle`/`joblib` serialization**, and **zero automatic GitHub write mutations** (`dry_run=True` enforced).

- **Selected Primary Issue-Type Classifier (`M4_OOF_Stacker_M1_M2_Struct`):**
  - 5-fold `GroupKFold` (grouped by repository) Out-Of-Fold Logistic Regression meta-learner combining:
    1. **M1:** Word `(1,2)` + Char `(3,5)` TF-IDF (`25k + 25k` features, `sublinear_tf=True`) + inverse-sqrt class-weighted Logistic Regression (`C=2.0`; `.safetensors` + `.json`; also acts as automatic visible runtime fallback if ONNX fails verification).
    2. **M2:** Frozen `BAAI/bge-small-en-v1.5` (`int8 ONNX`, `32.24 MB`, CLS pooling, L2-normalized 384-D, Head+Tail `190+64+2=256` tokens) + inverse-sqrt class-weighted Logistic Regression (`C=8.0`; `.safetensors` + `.json`).
    3. Four strictly creation-time (`t = 0`) structural features (`has_traceback`, `has_code_block`, `log1p(log_line_count)`, `log1p(char_len)`).
  - Retained strictly by Blueprint v4.0's `val_select` paired bootstrap gate (`+0.0850` Macro-F1 over `M1`, `p = 0.000999 < 0.05`).
- **M3 (`distilroberta-base` int8 ONNX):** Loader (`src/triage/models/m3_transformer.py`), turnkey Colab/Kaggle T4 fine-tuning notebook (`notebooks/colab_finetune_m3.ipynb`), local SHA-256 ingestion & paired-bootstrap gate (`src/triage/eval/m3_ingest.py`, CLI `triage ingest-m3`), and runbook (`docs/M3_T4_GPU_RUNBOOK.md`) implemented and unit-tested; GPU execution status is **`BLOCKED`** locally on CPU-only hardware (zero fabricated GPU metrics).
- **Calibration & Selective Prediction:** Single-parameter Temperature Scaling (`T = 1.130559`) and abstention threshold (`tau = 0.86`) fit strictly on `val_cal`, plus secondary class surfacing (`P(2nd) >= 0.25`) and `-0.15` non-English penalty (`"Non-English -> Human Review"`).
- **Creation-Time Priority Estimator (`P0`–`P3`):** Ordinal Cumulative Logistic Regression on `10` strictly `t = 0` features (fail-closed rejection of all `12` post-creation features), trained on approved CF5 weak priority labels + stratified non-bug `P2`/`P3` priors strictly inside `train_repos`, guarded by deterministic anti-keyword-stuffing (`max P1`) and security-intent (`min P1` + `"Private Security Advisory Recommended"`) rules.
- **Duplicate Retrieval & Completeness Checklist:** Same-repository cosine similarity `> 0.82` (Top-3) via shared `bge-small` int8 ONNX encoder + 5-item structural completeness checklist with dry-run-only copyable reply drafts.

---

## 2. Intended Use & Out-of-Scope Uses

- **Intended Use:** Assist open-source repository maintainers in ranking incoming issue backlogs, routing uncertain or non-English issues to human review, flagging potential security disclosures, and suggesting missing reproduction details while keeping humans in final control.
- **Out-of-Scope Uses:** Automated issue closing, automated public comment posting, automated SLA enforcement, or unattended vulnerability triage without maintainer verification.

---

## 3. Verified Evaluation Summary (`text_stripped`, Frozen Protocol T1 Splits)

| Metric | `val_select` (`80,990`) | `test_repos` (`35,849`, 6 unseen repos) | `test_temporal` (`3,239`, 60d window) |
| :--- | ---: | ---: | ---: |
| `M4` Accuracy | `72.96%` | **`80.17%`** | **`87.19%`** |
| `M4` Pooled 4-Class Macro-F1 | **`0.6436`** | `0.5913` (`M1: 0.6046`) | **`0.7076`** |
| `M4` Mean / Worst Unseen-Repo Macro-F1 | — | **`0.7467` / `0.6606`** (`scikit-learn`) | — / **`0.5051`** |
| `M4` Top-2 Accuracy | `86.59%` | **`92.17%`** | **`94.91%`** |
| `M4` Selective Precision (`tau=0.86`) | `87.83%` (`16.59%` cov) | **`91.85%`** (`17.88%` cov) | **`96.84%`** (`36.18%` cov) |
| `M1` Fallback Selective Precision (`tau=0.79`) | `91.21%` (`10.59%` cov) | **`97.57%`** (`12.07%` cov) | **`98.65%`** (`38.90%` cov) |
| Non-English Slice (`n=601`) | — | Acc `71.71%`, Macro-F1 `0.6748`, `100%` routed to Human Review | — |
| Causal Linked Duplicates (`n=33`) | — | HitRate@3 `69.70%` (`63.64%` at `>0.82`), MRR `0.5520` | — |
| Creation-Time Priority (CF5 Weak Labels) | QWK `0.3425`, P0+P1 rec `87.81%` | QWK `0.0831`, Macro-F1 `0.2288`, P0+P1 rec `57.94%` | QWK `0.0899`, P0+P1 rec `98.65%` |

---

## 4. Runtime Footprint & Hardware Verification (Intel i3-5010U Dual-Core CPU)

- **Primary End-to-End Latency (`batch=1`, `n=40`):** `p50 = 116.98 ms`, **`p95 = 225.18 ms`** (`<= 300 ms` PASS).
- **M1 Fallback End-to-End Latency (`batch=1`, `n=40`):** `p50 = 52.71 ms`, **`p95 = 81.37 ms`** (`<= 300 ms` PASS).
- **Total ONNX Footprint:** **`32.24 MB`** (`34.95 MB` across all 13 SHA-256 manifest artifacts; `<= 150 MB` PASS).
- **Working-Set Memory:** **`1,001.69 MiB` (`0.978 GiB`)** total process RSS (`+170.62 MiB` engine load delta; `<= 1.1 GB` PASS).
- **On-Demand ONNX Phrase Occlusion:** `p50 = 1,118.10 ms` (exceeds `45 ms` target on dual-core CPU; `< 2 ms` linear attribution available by default).

---

## 5. Security Controls & Ethical Limitations

- **Controls Enforced:** C1 NFKC/bidi/length limits (`413`), C2 HMAC-SHA256 replay-protected webhooks, C3 `markdown-it-py` + `nh3` + strict CSP, C4 SSRF allowlist, C5 SHA-256 `results/manifest.json` (`13` verified artifacts, zero `pickle`/`joblib`), C6 PII/secret redaction before persistence, C7 dry-run-only invariant, C8 prompt-injection & anti-keyword-stuffing guardrails.
- **Disclosed Limitations:**
  1. `question` precision degrades on unseen repositories that do not use a `question` GitHub label (`test_repos` pooled `question` precision `6.36%`).
  2. Temperature Scaling fit on `val_cal` improves `val_cal` ECE (`0.0381 -> 0.0207`) but increases ECE under easier unseen-repo domain shift (`0.0739 -> 0.1113`), reflecting conservative underconfidence.
  3. Cross-repository priority QWK on weak CF5 labels is low (`0.0831`). Independent blind human Gold Set Pass-1 and `>= 24`-hour Pass-2 re-annotation (`BP-13`/`BP-14`) were explicitly **`WAIVED`** by project-owner instruction for this continuation; `s3_gold_pass1_reviewed_adjudicated.csv` (`AI_ASSISTED_REVIEW`) is strictly excluded from all training, calibration, and reported evaluation metrics, and `s3_gold_key_SEALED.json` remains unopened.
  4. M3 (`distilroberta-base`) remains **`BLOCKED`** locally pending external Colab/Kaggle T4 GPU execution (`docs/M3_T4_GPU_RUNBOOK.md`).
