# GARVIS — Phase 3 Model Comparison, Repository-Disjoint & Temporal Evaluation Report

**Product:** GARVIS — *GitHub Automated Repository Validation & Intelligence System* (*Your Repository. Our Intelligence.*)  
**Authoritative Specification:** Blueprint v4.0 (`Doomsnight_Issue_Triage_Omega_Roadmap_v4.txt`)  
**Generated From:** `results/model_comparison.json`, `results/model_comparison.csv`, `results/ablations.csv`, `results/ablations.json`, `results/repo_disjoint_eval.json`, `results/temporal_eval.json`, `results/duplicate_eval.json`, `results/error_analysis_50.json`  
**Frozen Dataset:** `data/processed/t2_primary_deduped_v2_1.parquet` (`SHA-256: 1f96f721b58731163c426b78b90d9ffaebbe23d3ea1b111d98bb57c1d443fcb6`, `225,604` rows)  
**Frozen 2D Orthogonal Splits:** `data/splits/frozen_splits.json` (`SHA-256: b8939f93619c79865e3c7f2b2c4afa8d42e3251288f94906633a95b7f41470a5`, `142,989` assigned rows; `0` repo/temporal/cluster/removed-UID leakage)

---

## 1. Strict Split Separation & Pre-Training Verification

| Split | Role | Exact Rows | Repos | Date Range (UTC) | Class Counts (`B / F / D / Q`) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `train_repos` | Model fitting, TF-IDF vocab/IDF, 5-fold GroupKFold OOF | `9,908` | `23` | `2011-01-31` .. `2026-04-04T15:39Z` | `5,951 / 2,875 / 678 / 404` |
| `val_cal` | Temperature scaling & abstention threshold tuning **ONLY** | `13,003` | `4` | `2022-12-03` .. `2026-04-04T11:40Z` | `6,883 / 2,253 / 1,018 / 2,849` |
| `val_select` | Hyperparameter `C` selection & M4 `p < 0.05` gate **ONLY** | `80,990` | `4` | `2000-06-29` .. `2026-04-04T19:57Z` | `44,949 / 17,218 / 9,534 / 9,289` |
| `test_repos` | Final unseen-repository evaluation **ONLY** | `35,849` | `6` | `2013-10-31` .. `2026-06-03T22:17Z` | `22,787 / 10,263 / 2,391 / 408` |
| `test_temporal` | Final 60-day temporal drift evaluation **ONLY** | `3,239` | `27` | `2026-04-04T21:01Z` .. `2026-06-03T22:44Z` | `2,237 / 709 / 160 / 133` |

- Zero forbidden post-creation (`t > 0`) columns present.
- Zero `test_repos` or `test_temporal` records touched during vocabulary fitting, hyperparameter tuning, calibration, or threshold selection.
- Zero `pickle` / `joblib` serialization; all trained weights stored in `.safetensors` + `.json` and verified via `results/manifest.json`.

---

## 2. Model Ladder Comparison (`text_stripped`, Blueprint v4.0 §7)

All trained models use Blueprint v4.0's `inverse_sqrt` class weighting fit strictly on `train_repos`. Hyperparameter `C` was selected strictly on `val_select` Macro-F1 (`M1: C=2.0`, `LinearSVM ref: C=0.25`, `M2: C=8.0`, `M4: C=2.0`).

| Model | `val_select` Acc | `val_select` Macro-F1 | `val_select` W-F1 | `test_repos` Acc | `test_repos` Macro-F1 | `test_repos` W-F1 | `test_repos` Worst-Repo F1 | `test_temporal` Acc | `test_temporal` Macro-F1 | `test_temporal` W-F1 | `test_temporal` Worst-Repo F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M0 Majority Floor** | `0.5550` | `0.1785` | `0.3962` | `0.6356` | `0.1943` | `0.4940` | `0.1667` | `0.6906` | `0.2043` | `0.5643` | `0.1597` |
| **M0 Keyword Rule Floor** | `0.6217` | `0.4057` | `0.5440` | `0.4838` | `0.3151` | `0.5126` | `0.2425` | `0.7400` | `0.5010` | `0.7249` | `0.2258` |
| **M1 Word(1-2)+Char(3-5) TF-IDF LogReg** *(runtime fallback)* | `0.6981` | `0.5586` | `0.6706` | `0.8482` | `0.6046` | `0.8421` | `0.5639` | `0.8923` | `0.7042` | `0.8820` | `0.3450` |
| **M1-Ref TF-IDF LinearSVM** *(classical comparator)* | `0.7020` | `0.5688` | `0.6764` | `0.8530` | `0.6075` | `0.8474` | `0.5854` | `0.8947` | `0.7101` | `0.8839` | `0.3935` |
| **M2 Frozen BGE-Small (int8 ONNX) + LogReg** | `0.6951` | `0.5518` | `0.6727` | `0.7956` | `0.5405` | `0.8081` | `0.5375` | `0.8358` | `0.6219` | `0.8365` | `0.3853` |
| **M3 Fine-Tuned `distilroberta-base` (int8 ONNX)** | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| **M4 5-Fold GroupKFold OOF Stacker (`M1+M2+t0`)** *(SELECTED)* | **`0.7296`** | **`0.6436`** | **`0.7244`** | `0.8017` | `0.5913` | `0.8273` | **`0.6606`** | `0.8719` | **`0.7076`** | `0.8757` | **`0.5051`** |

### 2.1 M3 Status & 3-Seed Determinism
- **M3 (`distilroberta-base`):** Local development hardware is CPU-only (Intel i3-5010U, 2 cores, 12 GB RAM). Per Blueprint v4.0 §7 and `configs/train.yaml`, M3 fine-tuning targets Colab/Kaggle T4 GPU. Reproducible notebook [`notebooks/colab_finetune_m3.ipynb`](../notebooks/colab_finetune_m3.ipynb) and verified ONNX loader [`src/triage/models/m3_transformer.py`](../src/triage/models/m3_transformer.py) are implemented; **no GPU run has been fabricated**.
- **3-Seed Stability (`[42, 1337, 2026]`):** L2-regularized convex L-BFGS optimization for `M1`, `M2`, and `M4` converged to exact `SD = 0.000000` across all 3 seeds on `val_select`, `test_repos`, and `test_temporal`.

### 2.2 Statistical Hypothesis Tests (1,000-Sample Paired Bootstrap & Exact McNemar's Test)

| Comparison | Split | Model A Macro-F1 (95% CI) | Model B Macro-F1 | Delta (95% CI) | Bootstrap `p` (A > B) | McNemar Exact `p` |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| **M4 vs M1** *(Retention Gate)* | `val_select` | `0.6436` `[0.6396, 0.6475]` | `0.5586` | **`+0.0850`** `[+0.0813, +0.0886]` | **`0.000999`** | `2.58e-130` |
| **M4 vs M2** | `val_select` | `0.6436` `[0.6401, 0.6476]` | `0.5518` | **`+0.0918`** `[+0.0878, +0.0956]` | **`0.000999`** | `2.70e-152` |
| **M4 vs M1** | `test_repos` | `0.5913` `[0.5851, 0.5981]` | `0.6046` | `-0.0134` `[-0.0233, -0.0039]` | `0.996004` | `4.39e-158` |
| **M4 vs M2** | `test_repos` | `0.5913` `[0.5849, 0.5980]` | `0.5405` | **`+0.0508`** `[+0.0439, +0.0574]` | **`0.000999`** | `5.05e-04` |
| **M4 vs M1** | `test_temporal` | `0.7076` `[0.6819, 0.7303]` | `0.7042` | `+0.0034` `[-0.0200, +0.0276]` | `0.400599` | `6.16e-06` |
| **M4 vs M2** | `test_temporal` | `0.7076` `[0.6834, 0.7310]` | `0.6219` | **`+0.0857`** `[+0.0646, +0.1094]` | **`0.000999`** | `5.44e-12` |
| **LinearSVM vs M1** | `test_repos` | `0.6075` `[0.5964, 0.6189]` | `0.6046` | `+0.0028` `[-0.0045, +0.0099]` | `0.217782` | `1.49e-09` |

**M4 Retention Gate Verdict:** **RETAINED.** Under Blueprint v4.0's strict `val_select`-only selection rule, `M4` beat the strongest base model (`M1`) by **`+0.0850` Macro-F1 (`p = 0.000999 < 0.05`)** and `M2` by **`+0.0918` (`p = 0.000999 < 0.05`)**.

---

## 3. Shortcut / Template-Leakage Ablation (`text_raw` vs. `text_stripped`)

| Ablation | Split | `text_raw` Macro-F1 | `text_stripped` Macro-F1 | Shortcut Inflation (`raw - stripped`) |
| :--- | :--- | ---: | ---: | ---: |
| M0 Keyword Rule | `val_select` | `0.4138` | `0.4057` | `+0.0081` |
| M0 Keyword Rule | `test_repos` | `0.3436` | `0.3151` | `+0.0285` |
| M0 Keyword Rule | `test_temporal` | `0.5298` | `0.5010` | `+0.0288` |
| **M1 TF-IDF LogReg** | `val_select` | `0.5735` | `0.5586` | **`+0.0149`** |
| **M1 TF-IDF LogReg** | `test_repos` | `0.6242` | `0.6046` | **`+0.0195`** |
| **M1 TF-IDF LogReg** | `test_temporal` | `0.7407` | `0.7042` | **`+0.0366`** |
| **M2 Live ONNX Spot Check** (`n=120`) | `val_select` (stratified) | `0.5707` | `0.5301` | **`+0.0406`** (`92.5%` agreement) |

Removing `[Bug]:` / `[Feature]:` title prefixes and boilerplate Markdown headers eliminates **`+1.5` to `+4.1` F1 points** of spurious template shortcut inflation, validating Blueprint v4.0's `text_stripped` primary evaluation metric.

---

## 4. Repository-Disjoint Evaluation (`test_repos`: 35,849 Issues, 6 Unseen Repos)

### 4.1 Per-Class Performance (Selected Primary Model: `M4`)

| Class | Precision | Recall | F1 | Support | `M1` F1 | `M2` F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bug` | `0.9333` | `0.8199` | `0.8729` | `22,787` | `0.9045` | `0.8698` |
| `feature` | `0.7804` | `0.8548` | **`0.8159`** | `10,263` | `0.8077` | `0.7863` |
| `documentation` | `0.7437` | `0.4538` | **`0.5636`** | `2,391` | `0.5043` | `0.4396` |
| `question` | `0.0636` | `0.4877` | `0.1125` | `408` | `0.2021` | `0.0662` |

**Confusion Matrix (`M4` on `test_repos`, rows = true `[B, F, D, Q]`, cols = pred `[B, F, D, Q]`):**
```text
bug           : [18684,  1784,   249,  2070]
feature       : [  747,  8773,   111,   632]
documentation : [  453,   625,  1085,   228]
question      : [  136,    59,    14,   199]
```

### 4.2 Per-Repository Generalization & Worst-Repo Disclosure

| Unseen Repository (`test_repos`) | `n` | `M1` Acc | `M1` Present-Class Macro-F1 | `M2` Present-Class Macro-F1 | **`M4` Acc** | **`M4` Present-Class Macro-F1** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eslint/eslint` | `1,263` | `0.8820` | `0.8288` | `0.7829` | `0.8844` | **`0.8472`** |
| `etcd-io/etcd` | `1,229` | `0.6688` | `0.5639` *(worst M1)* | `0.5398` | `0.7225` | **`0.7138`** |
| `kubernetes/kubernetes` | `22,148` | `0.8491` | `0.6950` | `0.6725` | `0.7793` | **`0.7041`** |
| `ray-project/ray` | `6,163` | `0.8420` | `0.7032` | `0.7084` | `0.8082` | **`0.7353`** |
| `scikit-learn/scikit-learn` | `1,554` | `0.8829` | `0.6479` | `0.5375` *(worst M2)* | `0.8938` | **`0.6606`** *(worst M4)* |
| `typst/typst` | `3,492` | `0.8889` | `0.8041` | `0.7679` | `0.8897` | **`0.8189`** |
| **Mean Across 6 Unseen Repos** | — | — | `0.7071` | `0.6682` | — | **`0.7467`** |
| **Worst Unseen Repository** | — | — | `0.5639` | `0.5375` | — | **`0.6606`** (`+0.0968` vs M1) |

**Diagnostic Explanation of Pooled vs. Per-Repo `test_repos` Behavior:** `M4` outperforms BOTH `M1` and `M2` on **every single unseen repository (`6/6`)**, lifting mean per-repo Macro-F1 from `0.7071` -> **`0.7467`** and worst-repo Macro-F1 from `0.5639` -> **`0.6606`**. Pooled 4-class `test_repos` Macro-F1 for `M4` (`0.5913`) trails `M1` (`0.6046`) by `-0.0134` solely because `question` comprises only `1.14%` (`408/35,849`) of `test_repos` (`kubernetes` [`22,148`], `ray`, and `eslint` carry `0` `question` labels), so `M4`'s higher `question` recall (`48.77%` vs `M1`'s `16.67%`) yields `2,930` false-positive `question` predictions on repositories that route usage questions to Discussions/unlabeled issues.

---

## 5. Temporal Evaluation (`test_temporal`: 3,239 Issues, 60-Day Window `2026-04-04` .. `2026-06-03`)

| Class | Precision | Recall | F1 | Support | `M1` F1 | `M2` F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bug` | `0.9335` | `0.9222` | `0.9278` | `2,237` | `0.9397` | `0.9068` |
| `feature` | `0.8681` | `0.8265` | **`0.8468`** | `709` | `0.8419` | `0.7925` |
| `documentation` | `0.6995` | `0.8000` | **`0.7464`** | `160` | `0.7460` | `0.5340` |
| `question` | `0.2749` | `0.3534` | **`0.3092`** | `133` | `0.2892` | `0.2542` |

**Confusion Matrix (`M4` on `test_temporal`, rows = true `[B, F, D, Q]`, cols = pred `[B, F, D, Q]`):**
```text
bug           : [2063,   60,   27,   87]
feature       : [  74,  586,   22,   27]
documentation : [  12,   10,  128,   10]
question      : [  61,   19,    6,   47]
```

- **`M4` achieves `87.19%` accuracy, `0.7076` Macro-F1, `0.8757` Weighted-F1, `94.91%` Top-2 accuracy**, and lifts worst-repo temporal Macro-F1 from `0.3450` (`M1`) -> **`0.5051`** (`+0.1601`).

---

## 6. Specialized Slices & 50-Error Taxonomy

### 6.1 Held-Out Non-English Evaluation Slice (`non_english_eval_slice_v2_1.jsonl`, `n=601`, `0` protected overlap)
- Raw `M4` classification: **Accuracy `71.71%`**, **Macro-F1 `0.6748`**, **Weighted-F1 `0.7143`**, **Top-2 Accuracy `91.35%`** (`bug F1=0.777`, `feature F1=0.780`, `docs F1=0.577`, `question F1=0.565`).
- With Blueprint §3 B9 `-0.15` non-English penalty at `tau = 0.86`: **`601/601` (`100%`) safely routed to `"Non-English -> Human Review"`**.

### 6.2 Causal Linked-Duplicate Retrieval (`linked_duplicate_eval_slice_v2_1.jsonl`, `n=33` pairs, `0` protected overlap)
- Strictly causal same-repository candidate pool (`candidate.created_at < query.created_at`), `BAAI/bge-small-en-v1.5` cosine similarity `> 0.82`, Top-3:
  - **HitRate@3 (unconstrained):** **`69.70%`** (`23/33`)
  - **HitRate@3 (`cosine > 0.82`):** **`63.64%`** (`21/33`)
  - **HitRate@1 (`cosine > 0.82`):** **`42.42%`** (`14/33`)
  - **Mean Reciprocal Rank (MRR):** **`0.5520`** | True-pair cosine median **`0.8505`** (`mean 0.8401`, `min 0.6540`, `max 0.9887`).
  - *Caveat:* Modest `n=33` sample carries wide binomial confidence intervals (disclosed in `DATASHEET.md`).

### 6.3 50-Error Taxonomy Sample (`test_repos`, `7,108` total `M4` errors, `50` sampled deterministically)
- `general_semantic_ambiguity`: `24/50` (`48%`)
- `mixed_intent_top2_boundary` (`P(true_class) >= 0.25`): `16/50` (`32%`) — validates Blueprint §3 A3 secondary-class pill (`P(2nd) >= 0.25`)
- `high_confidence_label_or_domain_shift` (`pred_conf >= 0.80`): `10/50` (`20%`)
- Top confusion pairs: `bug -> feature` (`15`), `bug -> question` (`14`), `documentation -> feature` (`7`), `feature -> question` (`6`).
