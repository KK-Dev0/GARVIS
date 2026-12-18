"""Turnkey M3 (`distilroberta-base` int8 ONNX) Ingestion, Verification & Evidence-Based Gate.

After executing `notebooks/colab_finetune_m3.ipynb` on Colab/Kaggle T4 GPU and downloading
`model_int8.onnx`, `tokenizer.json`, and `m3_gpu_provenance.json` into `models/m3_distilroberta/`
on D:, run `python -m triage.cli ingest-m3` to:
1. Verify C5 artifact extensions, provenance SHA-256 digests, and total ONNX budget (`<= 150 MB`).
2. Register `m3_distilroberta_int8_onnx` & `m3_distilroberta_tokenizer` in `results/manifest.json`.
3. Evaluate `M3` on frozen `val_cal`, `val_select`, `test_repos`, and `test_temporal` splits.
4. Fit Temperature Scaling on `val_cal` and benchmark local CPU latency (`p95 <= 300 ms`).
5. Run 1,000-sample paired bootstrap comparing `M3` vs `M4` and `M1` on `val_select` Macro-F1.
   Selects `M3` ONLY if it statistically outperforms `M4` (`p < 0.05`) AND satisfies all hardware
   budgets (never replaces M4/M1 merely because M3 exists).
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from triage.calibrate.temperature import (
    TemperatureCalibrator,
    compute_calibration_metrics,
    evaluate_selective_prediction,
)
from triage.config import PROJECT_ROOT, load_all_configs
from triage.eval.metrics import (
    compute_classification_metrics,
    compute_per_repo_metrics,
    mcnemar_test,
    paired_bootstrap_macro_f1,
)
from triage.models.dataset import load_frozen_splits_bundle
from triage.models.m3_transformer import (
    M3_ONNX_ARTIFACT_KEY,
    M3_TOKENIZER_ARTIFACT_KEY,
    M3DistilRoBertaOnnx,
)
from triage.models.serialization import (
    DEFAULT_MANIFEST_PATH,
    softmax,
    upsert_manifest_artifacts,
)
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import (
    assert_safe_artifact_path,
    compute_file_sha256,
    load_manifest,
)

DEFAULT_M3_DIR = PROJECT_ROOT / "models" / "m3_distilroberta"


def validate_m3_export_bundle(
    model_dir: Path,
    *,
    base_dir: Path = PROJECT_ROOT,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Fail-closed validation of downloaded M3 ONNX, tokenizer, provenance, and size budget."""
    cfg = load_all_configs().train
    resolved_dir = model_dir.resolve()
    onnx_path = assert_safe_artifact_path(resolved_dir / "model_int8.onnx", base_dir=base_dir)
    tok_path = assert_safe_artifact_path(resolved_dir / "tokenizer.json", base_dir=base_dir)
    prov_path = resolved_dir / "m3_gpu_provenance.json"

    if not onnx_path.is_file():
        raise ManifestIntegrityError(f"M3 ONNX artifact missing: {onnx_path}")
    if not tok_path.is_file():
        raise ManifestIntegrityError(f"M3 tokenizer artifact missing: {tok_path}")

    onnx_sha = compute_file_sha256(onnx_path)
    tok_sha = compute_file_sha256(tok_path)
    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)

    # Check total ONNX budget combined with existing BGE-small ONNX (`<= 150 MB`)
    existing_onnx_mb = 0.0
    if manifest_path.is_file():
        manifest = load_manifest(manifest_path)
        for key, entry in manifest.artifacts.items():
            if key != M3_ONNX_ARTIFACT_KEY and entry.relative_path.lower().endswith(".onnx"):
                existing_onnx_mb += entry.size_bytes / (1024 * 1024)
    total_onnx_mb = existing_onnx_mb + onnx_mb
    max_mb = float(cfg.selection_constraints.max_total_onnx_size_mb)
    if total_onnx_mb > max_mb:
        raise ManifestIntegrityError(
            f"Combined ONNX size ({total_onnx_mb:.2f} MB) exceeds limit ({max_mb:.2f} MB)."
        )

    provenance: dict[str, Any] = {}
    if prov_path.is_file():
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
        exp_onnx = provenance.get("int8_onnx_sha256")
        exp_tok = provenance.get("tokenizer_sha256")
        if exp_onnx and exp_onnx.lower() != onnx_sha.lower():
            raise ManifestIntegrityError(
                f"M3 ONNX SHA-256 mismatch vs provenance: expected {exp_onnx}, got {onnx_sha}."
            )
        if exp_tok and exp_tok.lower() != tok_sha.lower():
            raise ManifestIntegrityError(
                f"M3 tokenizer SHA-256 mismatch vs provenance: expected {exp_tok}, got {tok_sha}."
            )

    return {
        "onnx_path": onnx_path,
        "tokenizer_path": tok_path,
        "onnx_sha256": onnx_sha,
        "tokenizer_sha256": tok_sha,
        "m3_onnx_mb": round(onnx_mb, 3),
        "combined_onnx_mb": round(total_onnx_mb, 3),
        "meets_150mb_budget": bool(total_onnx_mb <= max_mb),
        "provenance": provenance,
    }


def ingest_and_evaluate_m3(
    *,
    model_dir: Path = DEFAULT_M3_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    results_dir: Path = PROJECT_ROOT / "results",
    base_dir: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Verify, register, evaluate, calibrate, and statistically compare M3 against M1/M4."""
    cfg = load_all_configs().train
    validation = validate_m3_export_bundle(
        model_dir, base_dir=base_dir, manifest_path=manifest_path
    )

    upsert_manifest_artifacts(
        {
            M3_ONNX_ARTIFACT_KEY: (validation["onnx_path"], "onnx_classifier_int8"),
            M3_TOKENIZER_ARTIFACT_KEY: (validation["tokenizer_path"], "tokenizer_json"),
        },
        manifest_path=manifest_path,
        base_dir=base_dir,
    )

    m3 = M3DistilRoBertaOnnx.from_manifest(manifest_path=manifest_path, base_dir=base_dir)
    bundle = load_frozen_splits_bundle(verify_pinned_hashes=True)

    # Measure authentic single-issue CPU latency (`n=30`, `warmup=3`)
    sample_texts = list(bundle.test_repos.text_stripped[:33])
    for txt in sample_texts[:3]:
        m3.predict_logits([txt], batch_size=1)
    lat_ms: list[float] = []
    for txt in sample_texts[3:]:
        t0 = time.perf_counter()
        m3.predict_logits([txt], batch_size=1)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.asarray(lat_ms, dtype=np.float64)
    p50_ms = round(float(np.percentile(lat_arr, 50)), 3)
    p95_ms = round(float(np.percentile(lat_arr, 95)), 3)
    meets_p95 = bool(p95_ms <= float(cfg.selection_constraints.max_cpu_p95_latency_ms))

    split_evals: dict[str, Any] = {}
    logits_by_split: dict[str, np.ndarray] = {}
    preds_by_split: dict[str, np.ndarray] = {}
    for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
        sp = bundle.splits[s_name]
        logits = m3.predict_logits(sp.text_stripped, batch_size=16)
        probs = softmax(logits)
        preds = np.argmax(probs, axis=1).astype(np.int32)
        logits_by_split[s_name] = logits
        preds_by_split[s_name] = preds
        split_evals[s_name] = {
            "metrics": compute_classification_metrics(sp.y, preds, probs=probs),
            "per_repo": compute_per_repo_metrics(sp.y, preds, sp.repos),
        }

    cal = TemperatureCalibrator.fit(
        logits_by_split["val_cal"],
        bundle.val_cal.y,
        lang_codes_val_cal=bundle.val_cal.lang_code,
        target_accepted_precision=cfg.calibration.target_accepted_precision,
        secondary_class_min_probability=cfg.calibration.secondary_class_min_probability,
        non_english_abstention_penalty=cfg.calibration.non_english_abstention_penalty,
        model_key="m3_distilroberta",
    )

    cal_evals = {}
    for s_name in ("val_cal", "val_select", "test_repos", "test_temporal"):
        sp = bundle.splits[s_name]
        cal_p = cal.calibrate_logits(logits_by_split[s_name])
        cal_evals[s_name] = {
            "post_calibration": compute_calibration_metrics(
                cal_p, sp.y, logits=logits_by_split[s_name], temperature=cal.temperature
            ),
            "selective": evaluate_selective_prediction(
                cal_p,
                sp.y,
                threshold=cal.abstention_threshold,
                lang_codes=sp.lang_code,
                non_english_penalty=cal.non_english_abstention_penalty,
            ),
        }

    # Evidence-based comparison against existing M4 / M1 strictly on val_select
    from triage.models.m1_tfidf import M1TfidfLogReg
    from triage.models.m2_bge_linear import M2BgeLinear
    from triage.models.m4_stacker import M4OofStacker

    m1 = M1TfidfLogReg.load_verified(manifest_path=manifest_path, base_dir=base_dir)
    m2 = M2BgeLinear.load_verified(manifest_path=manifest_path, base_dir=base_dir)
    m4 = M4OofStacker.load_verified(manifest_path=manifest_path, base_dir=base_dir)
    vs_m1_p = m1.predict_proba(bundle.val_select.text_stripped)
    vs_m2_p = m2.predict_proba_from_embeddings(bundle.val_select.embeddings)
    vs_m4_preds = m4.predict(vs_m1_p, vs_m2_p, bundle.val_select.structural_matrix())
    vs_m1_preds = np.argmax(vs_m1_p, axis=1).astype(np.int32)

    boot_vs_m4 = paired_bootstrap_macro_f1(
        bundle.val_select.y,
        preds_by_split["val_select"],
        vs_m4_preds,
        n_bootstrap=cfg.models.m4.paired_bootstrap_samples,
        seed=42,
    )
    boot_vs_m1 = paired_bootstrap_macro_f1(
        bundle.val_select.y,
        preds_by_split["val_select"],
        vs_m1_preds,
        n_bootstrap=cfg.models.m4.paired_bootstrap_samples,
        seed=42,
    )
    mcnemar_vs_m4 = mcnemar_test(bundle.val_select.y, preds_by_split["val_select"], vs_m4_preds)
    recommend_m3 = bool(
        boot_vs_m4["significant_at_005"] and meets_p95 and validation["meets_150mb_budget"]
    )

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "artifact_validation": {
            "onnx_sha256": validation["onnx_sha256"],
            "tokenizer_sha256": validation["tokenizer_sha256"],
            "m3_onnx_mb": validation["m3_onnx_mb"],
            "combined_onnx_mb": validation["combined_onnx_mb"],
            "meets_150mb_budget": validation["meets_150mb_budget"],
            "provenance": validation["provenance"],
        },
        "cpu_latency_single_issue": {
            "sample_count": len(lat_ms),
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "meets_300ms_p95": meets_p95,
        },
        "splits": split_evals,
        "calibration": {
            "temperature": cal.temperature,
            "abstention_threshold": cal.abstention_threshold,
            "splits": cal_evals,
        },
        "comparison_val_select": {
            "m3_vs_m4_bootstrap": boot_vs_m4,
            "m3_vs_m4_mcnemar": mcnemar_vs_m4,
            "m3_vs_m1_bootstrap": boot_vs_m1,
            "recommend_promoting_m3_over_m4": recommend_m3,
        },
    }
    out_path = results_dir / "m3_evaluation.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
