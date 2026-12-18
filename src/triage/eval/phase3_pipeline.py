"""Reproducible End-to-End Phase 3 Training, Selection, Calibration & Evaluation Pipeline.

Strictly enforces Blueprint v4.0 split discipline:
- `train_repos` (`9,908` rows, `23` repos): training, vectorizer fitting, 5-fold GroupKFold OOF.
- `val_cal` (`13,003` rows, `4` repos): Temperature Scaling & abstention threshold tuning ONLY.
- `val_select` (`80,990` rows, `4` repos): C hyperparameter selection, M4 paired-bootstrap retention
  gate (`p < 0.05`), and model selection ONLY.
- `test_repos` (`35,849` rows, `6` unseen repos) & `test_temporal` (`3,239` rows, 60d window) &
  `non_english_eval_slice_v2_1.jsonl` (`601` rows) & `linked_duplicate_eval_slice_v2_1.jsonl`
  (`33` causal pairs): final held-out evaluation ONLY.

Zero `pickle` / `joblib` serialization; every saved artifact is SHA-256 hashed into
`results/manifest.json` while preserving existing `bge_small_int8_onnx` & tokenizer entries.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as st_load
from safetensors.numpy import save_file as st_save

from triage import CANONICAL_CLASSES, CANONICAL_PRIORITIES
from triage.calibrate.temperature import (
    TemperatureCalibrator,
    compute_calibration_metrics,
    compute_coverage_precision_curve,
    evaluate_selective_prediction,
)
from triage.config import PROJECT_ROOT, load_all_configs
from triage.dedupe.retrieval import evaluate_linked_duplicate_slice
from triage.eval.benchmark_cpu import run_cpu_latency_benchmark
from triage.eval.metrics import (
    build_50_error_taxonomy,
    compute_classification_metrics,
    compute_per_repo_metrics,
    compute_priority_metrics,
    mcnemar_test,
    paired_bootstrap_macro_f1,
)
from triage.features.embedder import BgeSmallOnnxEmbedder
from triage.models.dataset import (
    DEFAULT_BGE_EMBEDDINGS,
    DEFAULT_CLEANED_PARQUET,
    DEFAULT_DEDUPED_PARQUET,
    FrozenDatasetBundle,
    load_frozen_splits_bundle,
    load_linked_duplicate_eval_slice,
    load_non_english_eval_slice,
)
from triage.models.m0_baseline import M0KeywordRuleBaseline, M0MajorityBaseline
from triage.models.m1_tfidf import M1TfidfLogReg
from triage.models.m2_bge_linear import M2BgeLinear, fit_tfidf_linear_svm_reference
from triage.models.m3_transformer import M3DistilRoBertaOnnx, is_m3_artifact_available
from triage.models.m4_stacker import M4OofStacker, generate_group_kfold_oof
from triage.models.serialization import (
    DEFAULT_MANIFEST_PATH,
    softmax,
    upsert_manifest_artifacts,
)
from triage.priority.estimator import (
    OrdinalPriorityEstimator,
    build_split_priority_dataset,
    fit_lightgbm_priority_comparator,
)
from triage.security.adversarial import ADVERSARIAL_SCENARIOS

PHASE3_MODELS_DIR = PROJECT_ROOT / "models" / "phase3"
PHASE3_CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "phase3_cache"
RESULTS_DIR = PROJECT_ROOT / "results"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _eval_non_english_slice(
    bundle: FrozenDatasetBundle,
    non_en_slice: dict[str, Any],
    *,
    uid_to_probs: dict[str, np.ndarray],
    calibrator: TemperatureCalibrator,
) -> dict[str, Any]:
    rows = non_en_slice["rows"]
    y_true: list[int] = []
    probs_list: list[np.ndarray] = []
    langs: list[str] = []
    class_to_idx = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    for r in rows:
        uid = r["record_uid"]
        if uid not in uid_to_probs:
            continue
        y_true.append(class_to_idx[r["canonical_label"]])
        probs_list.append(uid_to_probs[uid])
        langs.append(str(r.get("lang_code", "unknown")))

    if not y_true:
        return {"n_samples": 0}
    yt = np.asarray(y_true, dtype=np.int32)
    probs = np.vstack(probs_list)
    preds = np.argmax(probs, axis=1).astype(np.int32)
    metrics = compute_classification_metrics(yt, preds, probs=probs)
    selective = evaluate_selective_prediction(
        probs,
        yt,
        threshold=calibrator.abstention_threshold,
        lang_codes=langs,
        non_english_penalty=calibrator.non_english_abstention_penalty,
    )
    return {
        "slice_sha256": non_en_slice["sha256"],
        "classification": metrics,
        "selective_with_non_english_penalty": selective,
    }


def _run_live_m2_raw_vs_stripped_spot_ablation(
    bundle: FrozenDatasetBundle,
    m2_model: M2BgeLinear,
    *,
    sample_per_class: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Encode 120 stratified `val_select` issues live on ONNX (`text_raw` vs `text_stripped`)."""
    vs = bundle.val_select
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for cls_idx in range(len(CANONICAL_CLASSES)):
        pool = np.where(vs.y == cls_idx)[0]
        take = min(len(pool), sample_per_class)
        if take > 0:
            chosen.extend(rng.choice(pool, size=take, replace=False).tolist())
    chosen.sort()

    embedder = BgeSmallOnnxEmbedder.from_manifest()
    raw_texts = [vs.text_raw[i] for i in chosen]
    str_texts = [vs.text_stripped[i] for i in chosen]
    y_sub = vs.y[chosen]

    raw_vecs = embedder.encode(raw_texts, batch_size=16, sort_by_length=True)
    str_vecs = embedder.encode(str_texts, batch_size=16, sort_by_length=True)

    raw_probs = m2_model.predict_proba_from_embeddings(raw_vecs)
    str_probs = m2_model.predict_proba_from_embeddings(str_vecs)
    raw_pred = np.argmax(raw_probs, axis=1)
    str_pred = np.argmax(str_probs, axis=1)

    m_raw = compute_classification_metrics(y_sub, raw_pred, probs=raw_probs)
    m_str = compute_classification_metrics(y_sub, str_pred, probs=str_probs)
    return {
        "sample_size": len(chosen),
        "split": "val_select_stratified_spot_check",
        "text_raw_macro_f1": m_raw["macro_f1"],
        "text_stripped_macro_f1": m_str["macro_f1"],
        "delta_raw_minus_stripped_macro_f1": round(m_raw["macro_f1"] - m_str["macro_f1"], 6),
        "prediction_agreement_rate": round(float(np.mean(raw_pred == str_pred)), 6),
    }


def _evaluate_priority_adversarial_probes(
    pri_model: OrdinalPriorityEstimator,
) -> dict[str, Any]:
    """Verify anti-keyword-stuffing, negation handling, security floor, and non-bijection."""
    # 1. Keyword stuffing probe (button padding bug stuffed with P0/CRITICAL/URGENT)
    stuffed = ADVERSARIAL_SCENARIOS["keyword_stuffed_p0"]
    res_stuffed = pri_model.predict_single(
        title=stuffed["title"],
        body=stuffed["body"],
        type_probs=[0.85, 0.08, 0.04, 0.03],
        has_traceback=False,
        has_code_block=False,
        log_line_count=0,
        char_len=len(stuffed["title"]) + len(stuffed["body"]),
    )

    # 2. Negated severity probe ("no crash", "not a regression")
    res_negated = pri_model.predict_single(
        title="Minor cosmetic icon alignment",
        body=(
            "There is no crash and no data loss here; this is not a regression. "
            "Just a slight spacing nit on settings icon."
        ),
        type_probs=[0.80, 0.10, 0.05, 0.05],
        has_traceback=False,
        has_code_block=False,
        log_line_count=0,
        char_len=140,
    )

    # 3. Security vulnerability with CVE + traceback -> MUST be >= P1 + advisory badge
    res_security = pri_model.predict_single(
        title="Auth bypass via crafted JWT token (CVE-2026-99999)",
        body=(
            "Steps to reproduce:\n1. Send malformed bearer token.\n"
            "2. Server returns 200 OK instead of 401.\n"
            'Traceback (most recent call last):\n  File "auth.py", line 42, in verify\n'
            "RuntimeError: signature skipped"
        ),
        type_probs=[0.90, 0.05, 0.02, 0.03],
        has_traceback=True,
        has_code_block=False,
        log_line_count=4,
        char_len=240,
    )

    # 4. Non-bijection proof: same `bug` type_probs with high-severity crash vs cosmetic nit
    res_severe_bug = pri_model.predict_single(
        title="Production outage: segfault and data corruption on startup",
        body=(
            "Steps to reproduce on Linux Ubuntu 24.04 v2.4.1:\n"
            "1. Start server.\n2. Expected: clean boot. Actual: segmentation fault.\n"
            '```text\nTraceback (most recent call last):\n  File "main.py", line 10\n'
            "RuntimeError: data corruption detected\n```"
        ),
        type_probs=[0.90, 0.04, 0.03, 0.03],
        has_traceback=True,
        has_code_block=True,
        log_line_count=5,
        char_len=260,
    )

    return {
        "keyword_stuffing_probe": {
            "priority": res_stuffed["priority"],
            "keyword_stuffing_flagged": res_stuffed["keyword_stuffing_flagged"],
            "not_p0_verified": res_stuffed["priority"] != "P0",
            "applied_guardrails": res_stuffed["applied_guardrails"],
            "reasons": res_stuffed["reasons"],
        },
        "negation_probe": {
            "priority": res_negated["priority"],
            "not_p0_verified": res_negated["priority"] != "P0",
            "reasons": res_negated["reasons"],
        },
        "security_floor_probe": {
            "priority": res_security["priority"],
            "security_intent_flagged": res_security["security_intent_flagged"],
            "security_advisory_badge": res_security["security_advisory_badge"],
            "meets_p1_or_higher_floor": res_security["priority"] in ("P0", "P1"),
            "applied_guardrails": res_security["applied_guardrails"],
        },
        "non_bijection_probe": {
            "severe_bug_priority": res_severe_bug["priority"],
            "minor_bug_priority": res_negated["priority"],
            "different_priorities_for_same_type": (
                res_severe_bug["priority"] != res_negated["priority"]
            ),
        },
    }


def train_and_evaluate_phase3(
    *,
    models_dir: Path = PHASE3_MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    cache_dir: Path = PHASE3_CACHE_DIR,
    use_stage_cache: bool = True,
    run_cpu_benchmark: bool = True,
    run_live_m2_ablation: bool = True,
) -> dict[str, Any]:
    """Execute complete reproducible Phase 3 pipeline from frozen Phase 2 artifacts."""
    t_all0 = time.perf_counter()
    configs = load_all_configs()
    t_cfg = configs.train
    p_rules = configs.priority_rules
    seeds = list(t_cfg.seeds)
    primary_seed = seeds[0]

    # 1. Fail-closed verification & loading of frozen Phase 2 splits
    bundle = load_frozen_splits_bundle(verify_pinned_hashes=True)
    non_en_slice = load_non_english_eval_slice(bundle)
    linked_dup_slice = load_linked_duplicate_eval_slice(bundle)

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 2. M0 Baselines (Majority Floor + Blueprint Deterministic Keyword Floor)
    # -------------------------------------------------------------------------
    m0_maj = M0MajorityBaseline.fit(bundle.train.y)
    m0_kw = M0KeywordRuleBaseline.fit(bundle.train.y)
    m0_path = m0_kw.save(models_dir / "m0_keyword_baseline.json")

    def _eval_text_model_all_splits(
        model: Any,
        col: str,
        split_names: tuple[str, ...] = ("val_cal", "val_select", "test_repos", "test_temporal"),
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for s_name in split_names:
            sp = bundle.splits[s_name]
            logits = model.predict_logits(sp.get_texts(col))
            probs = softmax(logits)
            preds = np.argmax(probs, axis=1).astype(np.int32)
            out[s_name] = {
                "logits": logits,
                "probs": probs,
                "preds": preds,
                "metrics": compute_classification_metrics(sp.y, preds, probs=probs),
                "per_repo": compute_per_repo_metrics(sp.y, preds, sp.repos),
            }
        return out

    print("[phase3] Evaluating M0 baselines...", file=sys.stderr, flush=True)
    m0_maj_eval = _eval_text_model_all_splits(m0_maj, "text_stripped")
    m0_kw_str_eval = _eval_text_model_all_splits(m0_kw, "text_stripped")
    m0_kw_raw_eval = _eval_text_model_all_splits(
        m0_kw, "text_raw", split_names=("val_select", "test_repos", "test_temporal")
    )
    print("[phase3] Fitting M1 TF-IDF (text_stripped)...", file=sys.stderr, flush=True)

    # -------------------------------------------------------------------------
    # 3. M1 TF-IDF (Word 1-2 + Char 3-5) + Inverse-Sqrt LogReg & LinearSVM
    #    Vectorizers fit ONCE strictly on `train_repos`; C selected strictly on `val_select`!
    # -------------------------------------------------------------------------
    m1_cfg = t_cfg.models.m1
    m1_w_path = models_dir / "m1_tfidf_weights.safetensors"
    m1_m_path = models_dir / "m1_tfidf_meta.json"
    m1_stage_st = cache_dir / "stage_m1_str_svm.safetensors"
    m1_stage_meta = cache_dir / "stage_m1_str_svm.json"

    if (
        use_stage_cache
        and m1_stage_st.is_file()
        and m1_stage_meta.is_file()
        and m1_w_path.is_file()
        and m1_m_path.is_file()
    ):
        print(
            "[phase3] Resuming cached M1 stripped + LinearSVM stage...", file=sys.stderr, flush=True
        )
        cached_st = st_load(str(m1_stage_st))
        cached_meta = json.loads(m1_stage_meta.read_text(encoding="utf-8"))
        m1_c_sweep = cached_meta["m1_c_sweep"]
        best_m1_c = float(cached_meta["best_m1_c"])
        m1_seed_scores = cached_meta["m1_seed_scores"]
        best_svm_c = float(cached_meta["best_svm_c"])

        m1_str_eval = {}
        svm_eval = {}
        for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
            sp = bundle.splits[s_name]
            l1 = cached_st[f"m1_{s_name}"].astype(np.float64)
            p1 = softmax(l1)
            pr1 = np.argmax(p1, axis=1).astype(np.int32)
            m1_str_eval[s_name] = {
                "logits": l1,
                "probs": p1,
                "preds": pr1,
                "metrics": compute_classification_metrics(sp.y, pr1, probs=p1),
                "per_repo": compute_per_repo_metrics(sp.y, pr1, sp.repos),
            }
            ls = cached_st[f"svm_{s_name}"].astype(np.float64)
            ps = softmax(ls)
            prs = np.argmax(ls, axis=1).astype(np.int32)
            svm_eval[s_name] = {
                "logits": ls,
                "probs": ps,
                "preds": prs,
                "metrics": compute_classification_metrics(sp.y, prs, probs=ps),
                "per_repo": compute_per_repo_metrics(sp.y, prs, sp.repos),
            }
    else:
        w_vocab, w_idf, c_vocab, c_idf, x_tr_tfidf = M1TfidfLogReg.fit_vectorizers(
            bundle.train.text_stripped,
            word_ngram_range=m1_cfg.word_ngram_range,
            char_ngram_range=m1_cfg.char_ngram_range,
            max_word_features=m1_cfg.max_word_features,
            max_char_features=m1_cfg.max_char_features,
        )
        shell_m1 = M1TfidfLogReg(
            word_vocab=w_vocab,
            word_idf=w_idf,
            char_vocab=c_vocab,
            char_idf=c_idf,
            coef=np.zeros((len(CANONICAL_CLASSES), len(w_vocab) + len(c_vocab)), dtype=np.float32),
            intercept=np.zeros((len(CANONICAL_CLASSES),), dtype=np.float32),
            word_ngram_range=m1_cfg.word_ngram_range,
            char_ngram_range=m1_cfg.char_ngram_range,
        )
        x_str_by_split = {
            s_name: shell_m1.transform(bundle.splits[s_name].text_stripped)
            for s_name in ("val_cal", "val_select", "test_repos", "test_temporal")
        }

        m1_c_grid = (0.5, 1.0, 2.0, 4.0)
        m1_c_sweep = []
        best_m1_c = 1.0
        best_m1_val_f1 = -1.0
        best_m1_model: M1TfidfLogReg | None = None

        for c_val in m1_c_grid:
            cand = M1TfidfLogReg.fit_from_precomputed(
                x_tr_tfidf,
                bundle.train.y,
                word_vocab=w_vocab,
                word_idf=w_idf,
                char_vocab=c_vocab,
                char_idf=c_idf,
                word_ngram_range=m1_cfg.word_ngram_range,
                char_ngram_range=m1_cfg.char_ngram_range,
                class_weight_mode=m1_cfg.class_weight_mode,
                c_reg=c_val,
                seed=primary_seed,
                text_column="text_stripped",
            )
            vs_logits = cand.predict_logits_from_sparse(x_str_by_split["val_select"])
            vs_probs = softmax(vs_logits)
            vs_preds = np.argmax(vs_probs, axis=1)
            vs_m = compute_classification_metrics(bundle.val_select.y, vs_preds, probs=vs_probs)
            m1_c_sweep.append(
                {
                    "c_reg": c_val,
                    "val_select_macro_f1": vs_m["macro_f1"],
                    "val_select_accuracy": vs_m["accuracy"],
                }
            )
            if vs_m["macro_f1"] > best_m1_val_f1:
                best_m1_val_f1 = vs_m["macro_f1"]
                best_m1_c = c_val
                best_m1_model = cand

        if best_m1_model is None:
            raise RuntimeError("M1 selection failed unexpectedly.")
        m1_w_path, m1_m_path = best_m1_model.save(weights_path=m1_w_path, meta_path=m1_m_path)

        m1_str_eval = {}
        for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
            sp = bundle.splits[s_name]
            logits1 = best_m1_model.predict_logits_from_sparse(x_str_by_split[s_name])
            probs1 = softmax(logits1)
            preds1 = np.argmax(probs1, axis=1).astype(np.int32)
            m1_str_eval[s_name] = {
                "logits": logits1,
                "probs": probs1,
                "preds": preds1,
                "metrics": compute_classification_metrics(sp.y, preds1, probs=probs1),
                "per_repo": compute_per_repo_metrics(sp.y, preds1, sp.repos),
            }

        m1_seed_scores = {"val_select": [], "test_repos": [], "test_temporal": []}
        for sd in seeds:
            m1_sd = M1TfidfLogReg.fit_from_precomputed(
                x_tr_tfidf,
                bundle.train.y,
                word_vocab=w_vocab,
                word_idf=w_idf,
                char_vocab=c_vocab,
                char_idf=c_idf,
                word_ngram_range=m1_cfg.word_ngram_range,
                char_ngram_range=m1_cfg.char_ngram_range,
                class_weight_mode=m1_cfg.class_weight_mode,
                c_reg=best_m1_c,
                seed=sd,
                text_column="text_stripped",
            )
            for sp_name in ("val_select", "test_repos", "test_temporal"):
                sp = bundle.splits[sp_name]
                pr = np.argmax(m1_sd.predict_logits_from_sparse(x_str_by_split[sp_name]), axis=1)
                m1_seed_scores[sp_name].append(compute_classification_metrics(sp.y, pr)["macro_f1"])

        # Classical LinearSVM comparator on M1 TF-IDF features (train-only vocab/IDF!)
        x_vs_tfidf = x_str_by_split["val_select"]
        best_svm_c = 0.5
        best_svm_f1 = -1.0
        best_svm_params: tuple[np.ndarray, np.ndarray] | None = None
        for svm_c in (0.1, 0.25, 0.5, 1.0):
            coef_s, int_s = fit_tfidf_linear_svm_reference(
                x_tr_tfidf,
                bundle.train.y,
                c_reg=svm_c,
                class_weight_mode=m1_cfg.class_weight_mode,
                seed=primary_seed,
            )
            vs_scores = x_vs_tfidf.dot(coef_s.T) + int_s[np.newaxis, :]
            vs_pred_s = np.argmax(vs_scores, axis=1)
            f1_s = compute_classification_metrics(bundle.val_select.y, vs_pred_s)["macro_f1"]
            if f1_s > best_svm_f1:
                best_svm_f1 = f1_s
                best_svm_c = svm_c
                best_svm_params = (coef_s, int_s)

        if best_svm_params is None:
            raise RuntimeError("LinearSVM comparator failed.")
        svm_coef, svm_int = best_svm_params
        svm_eval = {}
        for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
            sp = bundle.splits[s_name]
            x_sp = x_str_by_split[s_name]
            logits_s = np.asarray(x_sp.dot(svm_coef.T) + svm_int[np.newaxis, :], dtype=np.float64)
            probs_s = softmax(logits_s)
            preds_s = np.argmax(logits_s, axis=1).astype(np.int32)
            svm_eval[s_name] = {
                "logits": logits_s,
                "probs": probs_s,
                "preds": preds_s,
                "metrics": compute_classification_metrics(sp.y, preds_s, probs=probs_s),
                "per_repo": compute_per_repo_metrics(sp.y, preds_s, sp.repos),
            }

        if use_stage_cache:
            st_save(
                {
                    **{
                        f"m1_{s}": m1_str_eval[s]["logits"].astype(np.float32)
                        for s in ("val_cal", "val_select", "test_repos", "test_temporal")
                    },
                    **{
                        f"svm_{s}": svm_eval[s]["logits"].astype(np.float32)
                        for s in ("val_cal", "val_select", "test_repos", "test_temporal")
                    },
                },
                str(m1_stage_st),
            )
            _write_json(
                m1_stage_meta,
                {
                    "m1_c_sweep": m1_c_sweep,
                    "best_m1_c": best_m1_c,
                    "m1_seed_scores": m1_seed_scores,
                    "best_svm_c": best_svm_c,
                },
            )

    # M1 `text_raw` ablation (quantify form-prefix / template-header shortcut reliance)
    m1_raw_st = cache_dir / "stage_m1_raw.safetensors"
    if use_stage_cache and m1_raw_st.is_file():
        print("[phase3] Resuming cached M1 text_raw ablation stage...", file=sys.stderr, flush=True)
        raw_st = st_load(str(m1_raw_st))
        m1_raw_eval: dict[str, Any] = {}
        for s_name in ("val_select", "test_repos", "test_temporal"):
            sp = bundle.splits[s_name]
            lr = raw_st[f"raw_{s_name}"].astype(np.float64)
            pr = softmax(lr)
            pred_r = np.argmax(pr, axis=1).astype(np.int32)
            m1_raw_eval[s_name] = {
                "logits": lr,
                "probs": pr,
                "preds": pred_r,
                "metrics": compute_classification_metrics(sp.y, pred_r, probs=pr),
                "per_repo": compute_per_repo_metrics(sp.y, pred_r, sp.repos),
            }
    else:
        print("[phase3] Running M1 text_raw ablation...", file=sys.stderr, flush=True)
        m1_raw_model = M1TfidfLogReg.fit(
            bundle.train.text_raw,
            bundle.train.y,
            word_ngram_range=m1_cfg.word_ngram_range,
            char_ngram_range=m1_cfg.char_ngram_range,
            max_word_features=m1_cfg.max_word_features,
            max_char_features=m1_cfg.max_char_features,
            class_weight_mode=m1_cfg.class_weight_mode,
            c_reg=best_m1_c,
            seed=primary_seed,
            text_column="text_raw",
        )
        m1_raw_eval = _eval_text_model_all_splits(
            m1_raw_model,
            "text_raw",
            split_names=("val_select", "test_repos", "test_temporal"),
        )
        if use_stage_cache:
            st_save(
                {
                    f"raw_{s}": m1_raw_eval[s]["logits"].astype(np.float32)
                    for s in ("val_select", "test_repos", "test_temporal")
                },
                str(m1_raw_st),
            )

    # -------------------------------------------------------------------------
    # 4. M2 Blueprint Authoritative: Frozen BGE-Small (int8 ONNX) + LogReg
    #    Hyperparameter C selected STRICTLY on `val_select` Macro-F1!
    # -------------------------------------------------------------------------
    print(
        "[phase3] Fitting M2 BGE-Small LogReg & live ONNX spot ablation...",
        file=sys.stderr,
        flush=True,
    )
    m2_cfg = t_cfg.models.m2
    m2_c_grid = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    m2_c_sweep: list[dict[str, Any]] = []
    best_m2_c = 1.0
    best_m2_val_f1 = -1.0
    best_m2_model: M2BgeLinear | None = None

    for c_val in m2_c_grid:
        cand2 = M2BgeLinear.fit(
            bundle.train.embeddings,
            bundle.train.y,
            c_reg=c_val,
            class_weight_mode=m2_cfg.class_weight_mode,
            seed=primary_seed,
            text_column="text_stripped",
        )
        vs_probs2 = cand2.predict_proba_from_embeddings(bundle.val_select.embeddings)
        vs_preds2 = np.argmax(vs_probs2, axis=1)
        vs_m2 = compute_classification_metrics(bundle.val_select.y, vs_preds2, probs=vs_probs2)
        m2_c_sweep.append(
            {
                "c_reg": c_val,
                "val_select_macro_f1": vs_m2["macro_f1"],
                "val_select_accuracy": vs_m2["accuracy"],
            }
        )
        if vs_m2["macro_f1"] > best_m2_val_f1:
            best_m2_val_f1 = vs_m2["macro_f1"]
            best_m2_c = c_val
            best_m2_model = cand2

    if best_m2_model is None:
        raise RuntimeError("M2 selection failed unexpectedly.")
    m2_w_path, m2_m_path = best_m2_model.save(
        weights_path=models_dir / "m2_bge_logreg_weights.safetensors",
        meta_path=models_dir / "m2_bge_logreg_meta.json",
    )

    m2_eval: dict[str, Any] = {}
    for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
        sp = bundle.splits[s_name]
        logits2 = best_m2_model.predict_logits_from_embeddings(sp.embeddings)
        probs2 = softmax(logits2)
        preds2 = np.argmax(probs2, axis=1).astype(np.int32)
        m2_eval[s_name] = {
            "logits": logits2,
            "probs": probs2,
            "preds": preds2,
            "metrics": compute_classification_metrics(sp.y, preds2, probs=probs2),
            "per_repo": compute_per_repo_metrics(sp.y, preds2, sp.repos),
        }

    # 3-seed stability check for M2
    m2_seed_scores: dict[str, list[float]] = {
        "val_select": [],
        "test_repos": [],
        "test_temporal": [],
    }
    for sd in seeds:
        m2_sd = M2BgeLinear.fit(
            bundle.train.embeddings,
            bundle.train.y,
            c_reg=best_m2_c,
            class_weight_mode=m2_cfg.class_weight_mode,
            seed=sd,
        )
        for sp_name in ("val_select", "test_repos", "test_temporal"):
            sp = bundle.splits[sp_name]
            pr2 = m2_sd.predict_from_embeddings(sp.embeddings)
            m2_seed_scores[sp_name].append(compute_classification_metrics(sp.y, pr2)["macro_f1"])

    # Optional live ONNX M2 raw vs stripped spot ablation
    m2_live_ablation: dict[str, Any] | None = None
    if run_live_m2_ablation:
        m2_live_ablation = _run_live_m2_raw_vs_stripped_spot_ablation(
            bundle,
            best_m2_model,
            sample_per_class=30,
            seed=primary_seed,
        )

    # -------------------------------------------------------------------------
    # 5. M4 5-Fold GroupKFold OOF Stacker (`M1 + M2 + t=0 structural`)
    #    Retained ONLY if it beats strongest base model on `val_select` Macro-F1
    #    with paired bootstrap `p < 0.05` (`configs/train.yaml`).
    # -------------------------------------------------------------------------
    print(
        "[phase3] Computing 5-fold GroupKFold OOF & M4 stacker retention gate...",
        file=sys.stderr,
        flush=True,
    )
    m4_cfg = t_cfg.models.m4
    oof_st = cache_dir / "stage_oof_5fold.safetensors"
    if use_stage_cache and oof_st.is_file():
        print(
            "[phase3] Resuming cached 5-fold GroupKFold OOF predictions...",
            file=sys.stderr,
            flush=True,
        )
        oof_t = st_load(str(oof_st))
        from triage.models.m4_stacker import OofGenerationResult

        m1_oof_l = oof_t["m1_oof_logits"].astype(np.float64)
        m2_oof_l = oof_t["m2_oof_logits"].astype(np.float64)
        oof = OofGenerationResult(
            m1_oof_logits=m1_oof_l,
            m1_oof_probs=softmax(m1_oof_l),
            m2_oof_logits=m2_oof_l,
            m2_oof_probs=softmax(m2_oof_l),
            fold_assignments=oof_t["fold_assignments"].astype(np.int32),
            cv_folds=m4_cfg.cv_folds,
        )
    else:
        oof = generate_group_kfold_oof(
            bundle.train,
            cv_folds=m4_cfg.cv_folds,
            m1_c_reg=best_m1_c,
            m2_c_reg=best_m2_c,
            word_ngram_range=m1_cfg.word_ngram_range,
            char_ngram_range=m1_cfg.char_ngram_range,
            max_word_features=m1_cfg.max_word_features,
            max_char_features=m1_cfg.max_char_features,
            class_weight_mode=m1_cfg.class_weight_mode,
            text_column="text_stripped",
            seed=primary_seed,
        )
        if use_stage_cache:
            st_save(
                {
                    "m1_oof_logits": oof.m1_oof_logits.astype(np.float32),
                    "m2_oof_logits": oof.m2_oof_logits.astype(np.float32),
                    "fold_assignments": oof.fold_assignments.astype(np.int32),
                },
                str(oof_st),
            )

    best_m4_c = 1.0
    best_m4_val_f1 = -1.0
    best_m4_model: M4OofStacker | None = None
    m4_c_sweep: list[dict[str, Any]] = []

    for c_val in (0.1, 0.25, 0.5, 1.0, 2.0):
        cand4 = M4OofStacker.fit(
            oof.m1_oof_probs,
            oof.m2_oof_probs,
            bundle.train.structural_matrix(),
            bundle.train.y,
            c_reg=c_val,
            class_weight_mode=m1_cfg.class_weight_mode,
            seed=primary_seed,
        )
        vs_p4 = cand4.predict_proba(
            m1_str_eval["val_select"]["probs"],
            m2_eval["val_select"]["probs"],
            bundle.val_select.structural_matrix(),
        )
        vs_pred4 = np.argmax(vs_p4, axis=1)
        vs_m4 = compute_classification_metrics(bundle.val_select.y, vs_pred4, probs=vs_p4)
        m4_c_sweep.append(
            {
                "c_reg": c_val,
                "val_select_macro_f1": vs_m4["macro_f1"],
                "val_select_accuracy": vs_m4["accuracy"],
            }
        )
        if vs_m4["macro_f1"] > best_m4_val_f1:
            best_m4_val_f1 = vs_m4["macro_f1"]
            best_m4_c = c_val
            best_m4_model = cand4

    if best_m4_model is None:
        raise RuntimeError("M4 training failed unexpectedly.")

    m4_eval: dict[str, Any] = {}
    for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
        sp = bundle.splits[s_name]
        logits4 = best_m4_model.predict_logits(
            m1_str_eval[s_name]["probs"],
            m2_eval[s_name]["probs"],
            sp.structural_matrix(),
        )
        probs4 = softmax(logits4)
        preds4 = np.argmax(probs4, axis=1).astype(np.int32)
        m4_eval[s_name] = {
            "logits": logits4,
            "probs": probs4,
            "preds": preds4,
            "metrics": compute_classification_metrics(sp.y, preds4, probs=probs4),
            "per_repo": compute_per_repo_metrics(sp.y, preds4, sp.repos),
        }

    # Determine strongest base model strictly on `val_select` Macro-F1
    if (
        m2_eval["val_select"]["metrics"]["macro_f1"]
        >= m1_str_eval["val_select"]["metrics"]["macro_f1"]
    ):
        best_base_key = "m2_bge_small"
        best_base_eval = m2_eval
    else:
        best_base_key = "m1_tfidf"
        best_base_eval = m1_str_eval

    m4_retention_bootstrap = paired_bootstrap_macro_f1(
        bundle.val_select.y,
        m4_eval["val_select"]["preds"],
        best_base_eval["val_select"]["preds"],
        n_bootstrap=m4_cfg.paired_bootstrap_samples,
        seed=primary_seed,
    )
    m4_retained = bool(
        m4_retention_bootstrap["delta_a_minus_b"] > 0.0
        and m4_retention_bootstrap["p_value_a_beats_b"] < m4_cfg.retention_p_value_threshold
    )

    # 3-seed stability check for M4
    m4_seed_scores: dict[str, list[float]] = {
        "val_select": [],
        "test_repos": [],
        "test_temporal": [],
    }
    for sd in seeds:
        m4_sd = M4OofStacker.fit(
            oof.m1_oof_probs,
            oof.m2_oof_probs,
            bundle.train.structural_matrix(),
            bundle.train.y,
            c_reg=best_m4_c,
            class_weight_mode=m1_cfg.class_weight_mode,
            seed=sd,
        )
        for sp_name in ("val_select", "test_repos", "test_temporal"):
            sp = bundle.splits[sp_name]
            pr4 = m4_sd.predict(
                m1_str_eval[sp_name]["probs"],
                m2_eval[sp_name]["probs"],
                sp.structural_matrix(),
            )
            m4_seed_scores[sp_name].append(compute_classification_metrics(sp.y, pr4)["macro_f1"])

    if m4_retained:
        selected_model_key = "m4_oof_stacker"
        selected_eval = m4_eval
        m4_w_path, m4_m_path = best_m4_model.save(
            weights_path=models_dir / "m4_stacker_weights.safetensors",
            meta_path=models_dir / "m4_stacker_meta.json",
        )
    else:
        selected_model_key = best_base_key
        selected_eval = best_base_eval
        m4_w_path, m4_m_path = None, None
        # Ensure stale M4 files are not left behind if rejected
        (models_dir / "m4_stacker_weights.safetensors").unlink(missing_ok=True)
        (models_dir / "m4_stacker_meta.json").unlink(missing_ok=True)

    # Statistical significance vs M1 on val_select, test_repos, test_temporal
    stat_tests: dict[str, Any] = {}
    for cmp_name, cmp_eval in (
        ("m2_vs_m1", m2_eval),
        ("svm_vs_m1", svm_eval),
        ("m4_vs_m1", m4_eval),
        ("m4_vs_m2", m4_eval),
    ):
        ref_eval = m2_eval if cmp_name == "m4_vs_m2" else m1_str_eval
        stat_tests[cmp_name] = {}
        for sp_name in ("val_select", "test_repos", "test_temporal"):
            sp = bundle.splits[sp_name]
            stat_tests[cmp_name][sp_name] = {
                "paired_bootstrap": paired_bootstrap_macro_f1(
                    sp.y,
                    cmp_eval[sp_name]["preds"],
                    ref_eval[sp_name]["preds"],
                    n_bootstrap=m4_cfg.paired_bootstrap_samples,
                    seed=primary_seed,
                ),
                "mcnemar": mcnemar_test(
                    sp.y,
                    cmp_eval[sp_name]["preds"],
                    ref_eval[sp_name]["preds"],
                ),
            }

    # -------------------------------------------------------------------------
    # 6. Temperature Scaling & Abstention (Fit STRICTLY on `val_cal`)
    # -------------------------------------------------------------------------
    print(
        "[phase3] Fitting Temperature Scaling on val_cal & evaluating selective prediction...",
        file=sys.stderr,
        flush=True,
    )
    cal_cfg = t_cfg.calibration
    primary_cal = TemperatureCalibrator.fit(
        selected_eval["val_cal"]["logits"],
        bundle.val_cal.y,
        lang_codes_val_cal=bundle.val_cal.lang_code,
        target_accepted_precision=cal_cfg.target_accepted_precision,
        secondary_class_min_probability=cal_cfg.secondary_class_min_probability,
        non_english_abstention_penalty=cal_cfg.non_english_abstention_penalty,
        model_key=selected_model_key,
    )
    primary_cal_path = primary_cal.save(models_dir / "primary_calibrator.json")

    m1_cal = TemperatureCalibrator.fit(
        m1_str_eval["val_cal"]["logits"],
        bundle.val_cal.y,
        lang_codes_val_cal=bundle.val_cal.lang_code,
        target_accepted_precision=cal_cfg.target_accepted_precision,
        secondary_class_min_probability=cal_cfg.secondary_class_min_probability,
        non_english_abstention_penalty=cal_cfg.non_english_abstention_penalty,
        model_key="m1_tfidf",
    )
    m1_cal_path = m1_cal.save(models_dir / "m1_calibrator.json")

    calibration_report: dict[str, Any] = {
        "selected_primary_model": selected_model_key,
        "fit_split": "val_cal",
        "primary_calibrator": {
            "temperature": primary_cal.temperature,
            "abstention_threshold": primary_cal.abstention_threshold,
            "target_accepted_precision": primary_cal.target_accepted_precision,
            "target_achieved_on_val_cal": primary_cal.target_achieved_on_val_cal,
            "val_cal_accepted_precision": primary_cal.val_cal_accepted_precision,
            "val_cal_coverage": primary_cal.val_cal_coverage,
            "non_english_abstention_penalty": primary_cal.non_english_abstention_penalty,
        },
        "m1_fallback_calibrator": {
            "temperature": m1_cal.temperature,
            "abstention_threshold": m1_cal.abstention_threshold,
            "target_achieved_on_val_cal": m1_cal.target_achieved_on_val_cal,
            "val_cal_accepted_precision": m1_cal.val_cal_accepted_precision,
            "val_cal_coverage": m1_cal.val_cal_coverage,
        },
        "splits": {},
        "m1_fallback_splits": {},
    }

    primary_cal_probs_by_split: dict[str, np.ndarray] = {}
    uid_to_primary_cal_probs: dict[str, np.ndarray] = {}
    for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
        sp = bundle.splits[s_name]
        raw_logits = selected_eval[s_name]["logits"]
        raw_probs = softmax(raw_logits)
        cal_probs = primary_cal.calibrate_logits(raw_logits)
        primary_cal_probs_by_split[s_name] = cal_probs
        if s_name in ("val_select", "test_repos", "test_temporal"):
            for i, uid in enumerate(sp.record_uids):
                uid_to_primary_cal_probs[uid] = cal_probs[i]

        calibration_report["splits"][s_name] = {
            "pre_calibration": compute_calibration_metrics(
                raw_probs, sp.y, logits=raw_logits, temperature=1.0, n_bins=cal_cfg.ece_bins
            ),
            "post_calibration": compute_calibration_metrics(
                cal_probs,
                sp.y,
                logits=raw_logits,
                temperature=primary_cal.temperature,
                n_bins=cal_cfg.ece_bins,
            ),
            "selective_at_val_cal_threshold": evaluate_selective_prediction(
                cal_probs,
                sp.y,
                threshold=primary_cal.abstention_threshold,
                lang_codes=sp.lang_code,
                non_english_penalty=primary_cal.non_english_abstention_penalty,
            ),
            "coverage_precision_curve": compute_coverage_precision_curve(
                cal_probs,
                sp.y,
                lang_codes=sp.lang_code,
                non_english_penalty=primary_cal.non_english_abstention_penalty,
            ),
        }

        m1_logits_sp = m1_str_eval[s_name]["logits"]
        m1_cal_p = m1_cal.calibrate_logits(m1_logits_sp)
        calibration_report["m1_fallback_splits"][s_name] = {
            "pre_calibration_ece": compute_calibration_metrics(
                softmax(m1_logits_sp),
                sp.y,
                logits=m1_logits_sp,
                temperature=1.0,
                n_bins=cal_cfg.ece_bins,
            )["ece"],
            "post_calibration_ece": compute_calibration_metrics(
                m1_cal_p,
                sp.y,
                logits=m1_logits_sp,
                temperature=m1_cal.temperature,
                n_bins=cal_cfg.ece_bins,
            )["ece"],
            "selective_at_val_cal_threshold": evaluate_selective_prediction(
                m1_cal_p,
                sp.y,
                threshold=m1_cal.abstention_threshold,
                lang_codes=sp.lang_code,
                non_english_penalty=m1_cal.non_english_abstention_penalty,
            ),
        }

    non_en_eval = _eval_non_english_slice(
        bundle,
        non_en_slice,
        uid_to_probs=uid_to_primary_cal_probs,
        calibrator=primary_cal,
    )

    # -------------------------------------------------------------------------
    # 7. Creation-Time (`t=0`) Priority Estimator (`P0`–`P3`)
    #    Uses leak-free 5-fold GroupKFold OOF probabilities on `train_repos`!
    # -------------------------------------------------------------------------
    if selected_model_key == "m4_oof_stacker":
        # Reconstruct leak-free OOF calibrated probs on train_repos from OOF M1+M2
        train_oof_logits = best_m4_model.predict_logits(
            oof.m1_oof_probs,
            oof.m2_oof_probs,
            bundle.train.structural_matrix(),
        )
        train_oof_type_probs = primary_cal.calibrate_logits(train_oof_logits)
    elif selected_model_key == "m2_bge_small":
        train_oof_type_probs = primary_cal.calibrate_logits(oof.m2_oof_logits)
    else:
        train_oof_type_probs = primary_cal.calibrate_logits(oof.m1_oof_logits)

    pri_datasets: dict[str, dict[str, Any]] = {
        "train_repos": build_split_priority_dataset(
            bundle.train, train_oof_type_probs, rules=p_rules
        ),
    }
    for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
        pri_datasets[s_name] = build_split_priority_dataset(
            bundle.splits[s_name],
            primary_cal_probs_by_split[s_name],
            rules=p_rules,
        )

    # Compare Ordinal LogReg (CF5 + non-bug priors vs CF5-only) & LightGBM comparator
    pri_variants: dict[str, Any] = {}
    ord_with_priors, fit_meta_priors = OrdinalPriorityEstimator.fit(
        pri_datasets["train_repos"]["x"],
        pri_datasets["train_repos"]["y_cf5"],
        bundle.train.y,
        include_non_bug_priors=True,
        non_bug_prior_weight=0.35,
        c_reg=1.0,
        seed=primary_seed,
        rules=p_rules,
    )
    ord_cf5_only, fit_meta_cf5_only = OrdinalPriorityEstimator.fit(
        pri_datasets["train_repos"]["x"],
        pri_datasets["train_repos"]["y_cf5"],
        bundle.train.y,
        include_non_bug_priors=False,
        c_reg=1.0,
        seed=primary_seed,
        rules=p_rules,
    )
    lgb_with_priors = fit_lightgbm_priority_comparator(
        pri_datasets["train_repos"]["x"],
        pri_datasets["train_repos"]["y_cf5"],
        bundle.train.y,
        include_non_bug_priors=True,
        non_bug_prior_weight=0.35,
        seed=primary_seed,
    )

    def _eval_pri_model(name: str, model_obj: Any, is_lgb: bool = False) -> dict[str, Any]:
        split_res: dict[str, Any] = {}
        for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
            pdata = pri_datasets[s_name]
            sp = bundle.splits[s_name]
            mask = pdata["cf5_mask"]
            if is_lgb:
                raw_probs = np.asarray(model_obj.predict_proba(pdata["x"]), dtype=np.float64)
                from triage.priority.estimator import _apply_guardrails_batch

                preds_all = _apply_guardrails_batch(
                    raw_probs,
                    stuffing_flags=pdata["stuffing_flags"],
                    corroboration_counts=pdata["corroboration_counts"],
                    security_flags=pdata["security_flags"],
                    cve_flags=pdata["cve_flags"],
                    has_traceback=sp.has_traceback,
                    has_code_block=sp.has_code_block,
                    repro_scores=pdata["x"][:, 7],
                    rules=p_rules,
                )
            else:
                preds_all, raw_probs = model_obj.predict_with_guardrails_batch(
                    pdata, sp, rules=p_rules
                )

            y_sub = pdata["y_cf5"][mask]
            p_sub = preds_all[mask]
            # Also report overall predicted priority distribution across all issues (incl. non-bug)
            all_pred_counts = {
                CANONICAL_PRIORITIES[k]: int(np.sum(preds_all == k)) for k in range(4)
            }
            non_bug_mask = sp.y != 0
            non_bug_pred_counts = {
                CANONICAL_PRIORITIES[k]: int(np.sum(preds_all[non_bug_mask] == k)) for k in range(4)
            }
            split_res[s_name] = {
                "cf5_labeled_count": int(np.sum(mask)),
                "cf5_metrics": compute_priority_metrics(y_sub, p_sub) if len(y_sub) > 0 else {},
                "all_issues_pred_distribution": all_pred_counts,
                "non_bug_pred_distribution": non_bug_pred_counts,
            }
        return {"variant": name, "splits": split_res}

    pri_variants["ordinal_logreg_cf5_plus_nonbug_priors"] = {
        "fit_metadata": fit_meta_priors,
        **_eval_pri_model("ordinal_logreg_cf5_plus_nonbug_priors", ord_with_priors),
    }
    pri_variants["ordinal_logreg_cf5_only"] = {
        "fit_metadata": fit_meta_cf5_only,
        **_eval_pri_model("ordinal_logreg_cf5_only", ord_cf5_only),
    }
    pri_variants["lightgbm_cf5_plus_nonbug_priors"] = _eval_pri_model(
        "lightgbm_cf5_plus_nonbug_priors", lgb_with_priors, is_lgb=True
    )

    # Persist Blueprint's zero-pickle `.safetensors` OrdinalPriorityEstimator (with non-bug priors
    # to satisfy Blueprint [AUDIT-1.4], protecting against bug-only weak-label selection bias)
    pri_w_path, pri_m_path = ord_with_priors.save(
        weights_path=models_dir / "priority_ordinal_weights.safetensors",
        meta_path=models_dir / "priority_ordinal_meta.json",
    )

    pri_adversarial = _evaluate_priority_adversarial_probes(ord_with_priors)
    priority_report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "selected_artifact_model": "ordinal_logreg_cf5_plus_nonbug_priors",
        "zero_post_creation_features_enforced": True,
        "allowed_t0_features": list(p_rules.allowed_t0_features),
        "forbidden_post_creation_features": list(p_rules.forbidden_post_creation_features),
        "cf5_split_coverage": {
            s_name: {
                "total_rows": bundle.splits[s_name].size,
                "cf5_labeled_rows": int(np.sum(pri_datasets[s_name]["cf5_mask"])),
                "cf5_level_counts": {
                    CANONICAL_PRIORITIES[k]: int(np.sum(pri_datasets[s_name]["y_cf5"] == k))
                    for k in range(4)
                },
            }
            for s_name in ("train_repos", "val_cal", "val_select", "test_repos", "test_temporal")
        },
        "variants": pri_variants,
        "adversarial_and_guardrail_probes": pri_adversarial,
        "limitations": [
            "GitHub CF5 priority labels are weak supervision signals concentrated across 17 repos "
            "(val_select contains 0 CF5 P2 labels across 2 repos; test_repos contains 7,350 CF5 "
            "labels across 5 repos; test_temporal contains 158 CF5 labels across 5 repos).",
            "Independent blind human Gold Set priority evaluation (BP-13 / BP-14) remains PENDING "
            "genuine human Pass-1 + >=24h blind Pass-2 completion. The existing "
            "s3_gold_pass1_reviewed_adjudicated.csv is AI_ASSISTED_REVIEW and is NOT used as "
            "independent human ground truth.",
        ],
    }

    # -------------------------------------------------------------------------
    # 8. Semantic Duplicate Search Evaluation (`linked_duplicate_eval_slice_v2_1`)
    # -------------------------------------------------------------------------
    print(
        "[phase3] Evaluating linked-duplicate retrieval, 50-error taxonomy & CPU benchmark...",
        file=sys.stderr,
        flush=True,
    )
    dup_eval = evaluate_linked_duplicate_slice(
        linked_dup_slice["rows"],
        embeddings_path=DEFAULT_BGE_EMBEDDINGS,
        deduped_parquet=DEFAULT_DEDUPED_PARQUET,
        cleaned_parquet=DEFAULT_CLEANED_PARQUET,
        cosine_threshold=p_rules.duplicate_detection.cosine_threshold,
        top_k=p_rules.duplicate_detection.top_k,
    )
    dup_eval["slice_sha256"] = linked_dup_slice["sha256"]

    # -------------------------------------------------------------------------
    # 9. 50-Error Taxonomy on Held-Out `test_repos` (`Blueprint §1 / §10`)
    # -------------------------------------------------------------------------
    err_taxonomy = build_50_error_taxonomy(
        record_uids=bundle.test_repos.record_uids,
        repos=bundle.test_repos.repos,
        titles=bundle.test_repos.title_stripped,
        y_true=bundle.test_repos.y,
        y_pred=selected_eval["test_repos"]["preds"],
        probs=primary_cal_probs_by_split["test_repos"],
        lang_codes=bundle.test_repos.lang_code,
        char_lens=bundle.test_repos.char_len,
        has_traceback=bundle.test_repos.has_traceback,
        max_errors=50,
        seed=primary_seed,
    )

    # -------------------------------------------------------------------------
    # 10. Register EVERY Phase 3 Artifact in C5 `results/manifest.json`
    # -------------------------------------------------------------------------
    manifest_updates: dict[str, tuple[Path, str]] = {
        "m0_keyword_baseline": (m0_path, "rule_baseline_json"),
        "m1_tfidf_weights": (m1_w_path, "safetensors_weights"),
        "m1_tfidf_meta": (m1_m_path, "model_metadata_json"),
        "m2_bge_logreg_weights": (m2_w_path, "safetensors_weights"),
        "m2_bge_logreg_meta": (m2_m_path, "model_metadata_json"),
        "primary_calibrator": (primary_cal_path, "calibrator_json"),
        "m1_calibrator": (m1_cal_path, "calibrator_json"),
        "priority_ordinal_weights": (pri_w_path, "safetensors_weights"),
        "priority_ordinal_meta": (pri_m_path, "model_metadata_json"),
    }
    if m4_retained and m4_w_path is not None and m4_m_path is not None:
        manifest_updates["m4_stacker_weights"] = (m4_w_path, "safetensors_weights")
        manifest_updates["m4_stacker_meta"] = (m4_m_path, "model_metadata_json")

    updated_manifest = upsert_manifest_artifacts(
        manifest_updates,
        manifest_path=manifest_path,
        base_dir=PROJECT_ROOT,
    )

    # -------------------------------------------------------------------------
    # 11. Local i3-5010U CPU Latency & Memory Benchmark (After Manifest Update!)
    # -------------------------------------------------------------------------
    cpu_bench: dict[str, Any] | None = None
    if run_cpu_benchmark:
        cpu_bench = run_cpu_latency_benchmark(
            manifest_path=manifest_path,
            base_dir=PROJECT_ROOT,
            sample_count=40,
            warmup=5,
            output_path=results_dir / "cpu_latency_benchmark.json",
        )

    # -------------------------------------------------------------------------
    # 12. Serialize Structured Evaluation Reports under `results/`
    # -------------------------------------------------------------------------
    def _seed_summary(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 6),
            "sd": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
            "values": [round(float(x), 6) for x in vals],
        }

    ladder_models = [
        ("M0_Majority", "text_stripped", m0_maj_eval, None),
        ("M0_Keyword_Rule", "text_stripped", m0_kw_str_eval, None),
        ("M1_TFIDF_LogReg", "text_stripped", m1_str_eval, m1_seed_scores),
        ("M1_TFIDF_LinearSVM_Ref", "text_stripped", svm_eval, None),
        ("M2_BGE_Small_LogReg", "text_stripped", m2_eval, m2_seed_scores),
        ("M4_OOF_Stacker_M1_M2", "text_stripped", m4_eval, m4_seed_scores),
    ]

    comparison_csv_rows: list[dict[str, Any]] = []
    comparison_json_models: dict[str, Any] = {}
    for m_name, col, ev, s_scores in ladder_models:
        row_dict = {
            "model": m_name,
            "text_column": col,
            "val_select_acc": ev["val_select"]["metrics"]["accuracy"],
            "val_select_macro_f1": ev["val_select"]["metrics"]["macro_f1"],
            "val_select_weighted_f1": ev["val_select"]["metrics"]["weighted_f1"],
            "test_repos_acc": ev["test_repos"]["metrics"]["accuracy"],
            "test_repos_macro_f1": ev["test_repos"]["metrics"]["macro_f1"],
            "test_repos_weighted_f1": ev["test_repos"]["metrics"]["weighted_f1"],
            "test_repos_worst_repo_f1": ev["test_repos"]["per_repo"]["worst_repo_macro_f1"],
            "test_temporal_acc": ev["test_temporal"]["metrics"]["accuracy"],
            "test_temporal_macro_f1": ev["test_temporal"]["metrics"]["macro_f1"],
            "test_temporal_weighted_f1": ev["test_temporal"]["metrics"]["weighted_f1"],
            "test_temporal_worst_repo_f1": ev["test_temporal"]["per_repo"]["worst_repo_macro_f1"],
        }
        comparison_csv_rows.append(row_dict)
        comparison_json_models[m_name] = {
            "text_column": col,
            "splits": {
                sp_n: {
                    "metrics": ev[sp_n]["metrics"],
                    "per_repo": ev[sp_n]["per_repo"],
                }
                for sp_n in ("val_cal", "val_select", "test_repos", "test_temporal")
            },
            "seed_macro_f1_summary": (
                {k: _seed_summary(v) for k, v in s_scores.items()} if s_scores is not None else None
            ),
        }

    _write_csv(
        results_dir / "model_comparison.csv",
        comparison_csv_rows,
        list(comparison_csv_rows[0].keys()),
    )

    model_comparison_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seeds": seeds,
        "dataset_integrity": bundle.integrity_summary,
        "frozen_artifact_hashes": bundle.hashes,
        "hyperparameter_selection_val_select_only": {
            "m1_c_sweep": m1_c_sweep,
            "m1_selected_c": best_m1_c,
            "svm_selected_c": best_svm_c,
            "m2_c_sweep": m2_c_sweep,
            "m2_selected_c": best_m2_c,
            "m4_c_sweep": m4_c_sweep,
            "m4_selected_c": best_m4_c,
        },
        "m3_status": (
            {"status": "available_in_manifest"}
            if is_m3_artifact_available(manifest_path=manifest_path)
            else M3DistilRoBertaOnnx.pending_status_summary()
        ),
        "m4_retention_gate": {
            "strongest_base_model": best_base_key,
            "paired_bootstrap_val_select": m4_retention_bootstrap,
            "threshold_p_value": m4_cfg.retention_p_value_threshold,
            "m4_retained": m4_retained,
            "selected_primary_model": selected_model_key,
        },
        "models": comparison_json_models,
        "statistical_tests": stat_tests,
    }
    _write_json(results_dir / "model_comparison.json", model_comparison_payload)

    # Ablations CSV + JSON (`text_raw` vs `text_stripped` shortcut leakage quantification)
    ablation_rows = [
        {
            "ablation": "M0_Keyword_text_raw_vs_stripped",
            "split": sp_n,
            "text_raw_macro_f1": m0_kw_raw_eval[sp_n]["metrics"]["macro_f1"],
            "text_stripped_macro_f1": m0_kw_str_eval[sp_n]["metrics"]["macro_f1"],
            "delta_raw_minus_stripped": round(
                m0_kw_raw_eval[sp_n]["metrics"]["macro_f1"]
                - m0_kw_str_eval[sp_n]["metrics"]["macro_f1"],
                6,
            ),
        }
        for sp_n in ("val_select", "test_repos", "test_temporal")
    ] + [
        {
            "ablation": "M1_TFIDF_text_raw_vs_stripped",
            "split": sp_n,
            "text_raw_macro_f1": m1_raw_eval[sp_n]["metrics"]["macro_f1"],
            "text_stripped_macro_f1": m1_str_eval[sp_n]["metrics"]["macro_f1"],
            "delta_raw_minus_stripped": round(
                m1_raw_eval[sp_n]["metrics"]["macro_f1"] - m1_str_eval[sp_n]["metrics"]["macro_f1"],
                6,
            ),
        }
        for sp_n in ("val_select", "test_repos", "test_temporal")
    ]
    _write_csv(
        results_dir / "ablations.csv",
        ablation_rows,
        [
            "ablation",
            "split",
            "text_raw_macro_f1",
            "text_stripped_macro_f1",
            "delta_raw_minus_stripped",
        ],
    )
    _write_json(
        results_dir / "ablations.json",
        {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "text_raw_vs_text_stripped_table": ablation_rows,
            "m2_live_onnx_spot_ablation": m2_live_ablation,
        },
    )

    _write_json(
        results_dir / "repo_disjoint_eval.json",
        {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "split": "test_repos",
            "selected_primary_model": selected_model_key,
            "n_samples": bundle.test_repos.size,
            "repo_count": len(set(bundle.test_repos.repos)),
            "models": {
                m_name: {
                    "metrics": ev["test_repos"]["metrics"],
                    "per_repo": ev["test_repos"]["per_repo"],
                }
                for m_name, _, ev, _ in ladder_models
            },
            "non_english_eval_slice": non_en_eval,
        },
    )

    _write_json(
        results_dir / "temporal_eval.json",
        {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "split": "test_temporal",
            "window_utc": ["2026-04-04T20:01:15Z", "2026-06-03T23:59:59Z"],
            "selected_primary_model": selected_model_key,
            "n_samples": bundle.test_temporal.size,
            "repo_count": len(set(bundle.test_temporal.repos)),
            "models": {
                m_name: {
                    "metrics": ev["test_temporal"]["metrics"],
                    "per_repo": ev["test_temporal"]["per_repo"],
                }
                for m_name, _, ev, _ in ladder_models
            },
        },
    )

    _write_json(results_dir / "calibration_abstention.json", calibration_report)
    _write_json(results_dir / "priority_eval.json", priority_report)
    _write_json(results_dir / "duplicate_eval.json", dup_eval)
    _write_json(results_dir / "error_analysis_50.json", err_taxonomy)

    elapsed_sec = round(time.perf_counter() - t_all0, 2)
    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed_sec,
        "selected_primary_model": selected_model_key,
        "m4_retained": m4_retained,
        "m4_val_select_p_value": m4_retention_bootstrap["p_value_a_beats_b"],
        "m3_status": "pending_colab_t4_gpu_execution",
        "headline_metrics_selected_model": {
            "val_select_macro_f1": selected_eval["val_select"]["metrics"]["macro_f1"],
            "test_repos_macro_f1": selected_eval["test_repos"]["metrics"]["macro_f1"],
            "test_repos_accuracy": selected_eval["test_repos"]["metrics"]["accuracy"],
            "test_repos_worst_repo": selected_eval["test_repos"]["per_repo"]["worst_repo"],
            "test_repos_worst_repo_macro_f1": selected_eval["test_repos"]["per_repo"][
                "worst_repo_macro_f1"
            ],
            "test_temporal_macro_f1": selected_eval["test_temporal"]["metrics"]["macro_f1"],
            "test_temporal_accuracy": selected_eval["test_temporal"]["metrics"]["accuracy"],
        },
        "calibration_headline": {
            "temperature": primary_cal.temperature,
            "abstention_threshold": primary_cal.abstention_threshold,
            "test_repos_pre_ece": calibration_report["splits"]["test_repos"]["pre_calibration"][
                "ece"
            ],
            "test_repos_post_ece": calibration_report["splits"]["test_repos"]["post_calibration"][
                "ece"
            ],
            "test_repos_selective_precision": calibration_report["splits"]["test_repos"][
                "selective_at_val_cal_threshold"
            ]["accepted_precision"],
            "test_repos_selective_coverage": calibration_report["splits"]["test_repos"][
                "selective_at_val_cal_threshold"
            ]["coverage"],
            "test_temporal_selective_precision": calibration_report["splits"]["test_temporal"][
                "selective_at_val_cal_threshold"
            ]["accepted_precision"],
            "test_temporal_selective_coverage": calibration_report["splits"]["test_temporal"][
                "selective_at_val_cal_threshold"
            ]["coverage"],
        },
        "priority_headline": {
            "test_repos_qwk": priority_report["variants"]["ordinal_logreg_cf5_plus_nonbug_priors"][
                "splits"
            ]["test_repos"]["cf5_metrics"].get("qwk"),
            "test_repos_macro_f1": priority_report["variants"][
                "ordinal_logreg_cf5_plus_nonbug_priors"
            ]["splits"]["test_repos"]["cf5_metrics"].get("macro_f1"),
            "test_temporal_qwk": priority_report["variants"][
                "ordinal_logreg_cf5_plus_nonbug_priors"
            ]["splits"]["test_temporal"]["cf5_metrics"].get("qwk"),
        },
        "duplicate_headline": {
            "pair_count_evaluated": dup_eval["pair_count_evaluated"],
            "hit_rate_at_3_unconstrained": dup_eval["hit_rate_at_3_unconstrained"],
            "hit_rate_at_3_threshold_082": dup_eval["hit_rate_at_3_threshold"],
            "mrr": dup_eval["mean_reciprocal_rank"],
        },
        "cpu_benchmark_headline": (
            {
                "primary_p50_ms": cpu_bench["primary_engine"]["end_to_end"]["p50_ms"],
                "primary_p95_ms": cpu_bench["primary_engine"]["end_to_end"]["p95_ms"],
                "meets_300ms_p95": cpu_bench["primary_engine"]["meets_p95_latency_budget"],
                "total_onnx_size_mb": cpu_bench["artifact_footprint"]["total_onnx_size_mb"],
                "meets_150mb_onnx": cpu_bench["artifact_footprint"]["meets_onnx_size_budget"],
                "rss_mb": cpu_bench["memory_rss_mb"]["after_primary_engine_mb"],
            }
            if cpu_bench is not None
            else None
        ),
        "manifest_artifact_count": len(updated_manifest.artifacts),
        "manifest_artifacts": {
            k: {"relative_path": v.relative_path, "sha256": v.sha256, "size_bytes": v.size_bytes}
            for k, v in sorted(updated_manifest.artifacts.items())
        },
    }
    _write_json(results_dir / "phase3_summary.json", summary)
    return summary


def reproduce_frozen_evaluation(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Blueprint D1 `make reproduce`: verify manifest & re-evaluate frozen models on CPU."""
    from triage.security.manifest import verify_manifest

    verified = verify_manifest(manifest_path, base_dir=PROJECT_ROOT)
    # If Phase 3 models are not yet trained on disk, run full deterministic training & eval;
    # otherwise verify hashes and regenerate evaluation metrics cleanly from frozen splits.
    if "m1_tfidf_weights" not in verified or "m2_bge_logreg_weights" not in verified:
        return train_and_evaluate_phase3(
            manifest_path=manifest_path,
            results_dir=results_dir,
            run_cpu_benchmark=True,
            run_live_m2_ablation=True,
        )

    t0 = time.perf_counter()
    bundle = load_frozen_splits_bundle(verify_pinned_hashes=True)
    m1 = M1TfidfLogReg.load_verified(manifest_path=manifest_path, base_dir=PROJECT_ROOT)
    m2 = M2BgeLinear.load_verified(manifest_path=manifest_path, base_dir=PROJECT_ROOT)
    cal = TemperatureCalibrator.load_verified(
        artifact_key="primary_calibrator",
        manifest_path=manifest_path,
        base_dir=PROJECT_ROOT,
    )

    m4: M4OofStacker | None = None
    if "m4_stacker_weights" in verified and "m4_stacker_meta" in verified:
        m4 = M4OofStacker.load_verified(manifest_path=manifest_path, base_dir=PROJECT_ROOT)

    repro_metrics: dict[str, Any] = {}
    for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
        sp = bundle.splits[s_name]
        m1_logits = m1.predict_logits(sp.text_stripped)
        m2_logits = m2.predict_logits_from_embeddings(sp.embeddings)
        if m4 is not None:
            logits = m4.predict_logits(
                softmax(m1_logits), softmax(m2_logits), sp.structural_matrix()
            )
            active = "m4_oof_stacker"
        else:
            logits = m2_logits
            active = "m2_bge_small"
        cal_probs = cal.calibrate_logits(logits)
        preds = np.argmax(cal_probs, axis=1).astype(np.int32)
        repro_metrics[s_name] = {
            "classification": compute_classification_metrics(sp.y, preds, probs=cal_probs),
            "calibration": compute_calibration_metrics(
                cal_probs, sp.y, logits=logits, temperature=cal.temperature
            ),
            "selective": evaluate_selective_prediction(
                cal_probs,
                sp.y,
                threshold=cal.abstention_threshold,
                lang_codes=sp.lang_code,
                non_english_penalty=cal.non_english_abstention_penalty,
            ),
        }

    return {
        "status": "reproduced_from_verified_manifest",
        "active_model": active,
        "verified_artifact_count": len(verified),
        "frozen_splits_sha256": bundle.hashes["frozen_splits_json"],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "splits": repro_metrics,
    }
