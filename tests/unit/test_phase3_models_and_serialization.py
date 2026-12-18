"""Unit, integrity, and leakage-isolation tests for Phase 3 models & zero-pickle serialization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from triage.eval.metrics import (
    compute_classification_metrics,
    compute_per_repo_metrics,
    mcnemar_test,
    paired_bootstrap_macro_f1,
)
from triage.models.dataset import SplitData
from triage.models.m0_baseline import M0KeywordRuleBaseline, M0MajorityBaseline
from triage.models.m1_tfidf import M1TfidfLogReg
from triage.models.m2_bge_linear import M2BgeLinear
from triage.models.m3_transformer import M3DistilRoBertaOnnx
from triage.models.m4_stacker import M4OofStacker, generate_group_kfold_oof
from triage.models.serialization import compute_class_weights, upsert_manifest_artifacts
from triage.security.errors import ManifestIntegrityError


def _synthetic_texts_and_labels() -> tuple[list[str], np.ndarray]:
    texts = [
        "segfault crash traceback RuntimeError when parsing config file",
        "TypeError exception panic on startup with invalid unicode input",
        "regression broken build fails with AssertionError in worker",
        "memory leak and unhandled exception during batch export",
        "please add support for custom yaml formatter feature request",
        "proposal enhancement add dark mode toggle for settings view",
        "would be nice to allow configuring retry timeout interval",
        "feature request add jsonl streaming export endpoint",
        "typo in README installation documentation broken link on docs page",
        "missing api docs docstring spelling mistake in reference guide",
        "update documentation examples for python 3.12 migration guide",
        "dead link and grammar error in user manual readme",
        "how do I configure oauth scopes for private enterprise repo?",
        "is it possible to run offline without internet access?",
        "question about best practices for worker concurrency settings?",
        "could someone explain why cache directory lives on D drive?",
    ] * 4
    y = np.array(([0] * 4 + [1] * 4 + [2] * 4 + [3] * 4) * 4, dtype=np.int32)
    return texts, y


@pytest.mark.unit
def test_m0_baselines_deterministic_and_json_roundtrip(tmp_path: Path) -> None:
    texts, y = _synthetic_texts_and_labels()
    maj = M0MajorityBaseline.fit(y)
    kw = M0KeywordRuleBaseline.fit(y)

    assert maj.predict(texts[:4]).tolist() == [0, 0, 0, 0]
    p_kw = kw.predict_proba(texts[:16])
    assert p_kw.shape == (16, 4)
    assert np.allclose(p_kw.sum(axis=1), 1.0, atol=1e-6)
    # Keyword baseline should beat random/majority on clean synthetic examples
    kw_acc = float(np.mean(kw.predict(texts[:16]) == y[:16]))
    assert kw_acc >= 0.75

    out_path = kw.save(tmp_path / "m0.json", base_dir=tmp_path)
    reloaded = M0KeywordRuleBaseline.from_dict(json.loads(out_path.read_text(encoding="utf-8")))
    assert np.allclose(kw.predict_logits(texts[:16]), reloaded.predict_logits(texts[:16]))


@pytest.mark.unit
def test_inverse_sqrt_class_weights_are_bounded_and_normalized() -> None:
    y = np.array([0] * 100 + [1] * 25 + [2] * 16 + [3] * 4, dtype=np.int32)
    w = compute_class_weights(y, num_classes=4, mode="inverse_sqrt")
    assert w[3] > w[2] > w[1] > w[0] > 0.0
    assert np.isclose(np.mean(list(w.values())), 1.0, atol=1e-6)


@pytest.mark.unit
def test_m1_tfidf_zero_pickle_safetensors_parity_and_tamper_rejection(tmp_path: Path) -> None:
    texts, y = _synthetic_texts_and_labels()
    model = M1TfidfLogReg.fit(
        texts,
        y,
        max_word_features=500,
        max_char_features=500,
        c_reg=1.0,
        seed=42,
    )
    orig_logits = model.predict_logits(texts[:16])

    w_path, m_path = model.save(
        weights_path=tmp_path / "m1.safetensors",
        meta_path=tmp_path / "m1.json",
        base_dir=tmp_path,
    )
    # Zero pickle/joblib files exist
    assert all(p.suffix in {".safetensors", ".json"} for p in tmp_path.iterdir())

    manifest_path = tmp_path / "manifest.json"
    upsert_manifest_artifacts(
        {
            "m1_tfidf_weights": (w_path, "safetensors_weights"),
            "m1_tfidf_meta": (m_path, "model_metadata_json"),
        },
        manifest_path=manifest_path,
        base_dir=tmp_path,
    )

    reloaded = M1TfidfLogReg.load_verified(manifest_path=manifest_path, base_dir=tmp_path)
    reloaded_logits = reloaded.predict_logits(texts[:16])
    assert np.allclose(orig_logits, reloaded_logits, atol=1e-5)

    # Linear attribution works without ONNX
    phrases = reloaded.explain_influential_phrases(texts[0], top_k=3)
    assert len(phrases) >= 1

    # C5 tamper rejection: flip 1 byte in safetensors -> fail closed
    raw_bytes = bytearray(w_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    w_path.write_bytes(bytes(raw_bytes))
    with pytest.raises(ManifestIntegrityError):
        M1TfidfLogReg.load_verified(manifest_path=manifest_path, base_dir=tmp_path)


@pytest.mark.unit
def test_m1_vectorizer_cross_split_isolation() -> None:
    train_texts, y = _synthetic_texts_and_labels()
    secret_test_token = "xylophonequantumleakagetoken999"
    model = M1TfidfLogReg.fit(train_texts, y, max_word_features=500, max_char_features=500)
    assert secret_test_token not in model.word_vocab
    # Transforming unseen test tokens produces valid finite logits without mutating vocab
    logits = model.predict_logits([f"{secret_test_token} issue body"])
    assert np.all(np.isfinite(logits))
    assert secret_test_token not in model.word_vocab


@pytest.mark.unit
def test_m2_bge_linear_safetensors_roundtrip_and_tamper_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    y = np.repeat(np.arange(4, dtype=np.int32), 20)
    # Create linearly separable unit-norm 384-D synthetic embeddings
    centers = rng.normal(size=(4, 384)).astype(np.float32)
    x = centers[y] + 0.3 * rng.normal(size=(len(y), 384)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    m2 = M2BgeLinear.fit(x, y, c_reg=1.0, seed=42)
    orig_logits = m2.predict_logits_from_embeddings(x[:10])
    assert float(np.mean(m2.predict_from_embeddings(x) == y)) >= 0.95

    w_path, m_path = m2.save(
        weights_path=tmp_path / "m2.safetensors",
        meta_path=tmp_path / "m2.json",
        base_dir=tmp_path,
    )
    manifest_path = tmp_path / "manifest.json"
    upsert_manifest_artifacts(
        {
            "m2_bge_logreg_weights": (w_path, "safetensors_weights"),
            "m2_bge_logreg_meta": (m_path, "model_metadata_json"),
        },
        manifest_path=manifest_path,
        base_dir=tmp_path,
    )

    reloaded = M2BgeLinear.load_verified(manifest_path=manifest_path, base_dir=tmp_path)
    assert np.allclose(orig_logits, reloaded.predict_logits_from_embeddings(x[:10]), atol=1e-5)

    m_path.write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ManifestIntegrityError):
        M2BgeLinear.load_verified(manifest_path=manifest_path, base_dir=tmp_path)


@pytest.mark.unit
def test_m4_group_kfold_oof_and_paired_bootstrap_gate(tmp_path: Path) -> None:
    texts, y = _synthetic_texts_and_labels()
    rng = np.random.default_rng(7)
    n = len(y)
    # 4 distinct repos so GroupKFold has zero repo overlap across folds
    repos = tuple(f"org/repo_{i // 16}" for i in range(n))
    centers = rng.normal(size=(4, 16)).astype(np.float32)
    emb = centers[y] + 0.4 * rng.normal(size=(n, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    split = SplitData(
        name="train_repos",
        record_uids=tuple(f"uid_{i}" for i in range(n)),
        repos=repos,
        created_at_utc=tuple("2026-01-01T00:00:00Z" for _ in range(n)),
        y=y,
        text_raw=tuple(texts),
        text_stripped=tuple(texts),
        title_sanitized=tuple(t[:30] for t in texts),
        title_stripped=tuple(t[:30] for t in texts),
        has_traceback=np.array([lbl == 0 for lbl in y], dtype=np.bool_),
        has_code_block=np.array([lbl in (0, 1) for lbl in y], dtype=np.bool_),
        log_line_count=np.array([5 if lbl == 0 else 0 for lbl in y], dtype=np.int32),
        char_len=np.array([len(t) for t in texts], dtype=np.int32),
        lang_code=tuple("en" for _ in range(n)),
        raw_labels=tuple(() for _ in range(n)),
        embeddings=emb,
    )

    oof = generate_group_kfold_oof(
        split,
        cv_folds=4,
        max_word_features=300,
        max_char_features=300,
    )
    assert oof.m1_oof_probs.shape == (n, 4)
    assert oof.m2_oof_probs.shape == (n, 4)
    assert np.allclose(oof.m1_oof_probs.sum(axis=1), 1.0, atol=1e-6)

    stacker = M4OofStacker.fit(
        oof.m1_oof_probs,
        oof.m2_oof_probs,
        split.structural_matrix(),
        y,
    )
    w_path, m_path = stacker.save(
        weights_path=tmp_path / "m4.safetensors",
        meta_path=tmp_path / "m4.json",
        base_dir=tmp_path,
    )
    manifest_path = tmp_path / "manifest.json"
    upsert_manifest_artifacts(
        {
            "m4_stacker_weights": (w_path, "safetensors_weights"),
            "m4_stacker_meta": (m_path, "model_metadata_json"),
        },
        manifest_path=manifest_path,
        base_dir=tmp_path,
    )
    reloaded = M4OofStacker.load_verified(manifest_path=manifest_path, base_dir=tmp_path)
    assert np.allclose(
        stacker.predict_logits(oof.m1_oof_probs, oof.m2_oof_probs, split.structural_matrix()),
        reloaded.predict_logits(oof.m1_oof_probs, oof.m2_oof_probs, split.structural_matrix()),
        atol=1e-5,
    )

    # Verify paired bootstrap & McNemar significance math
    yt = np.repeat(np.arange(4, dtype=np.int32), 50)
    pred_strong = yt.copy()
    pred_weak = yt.copy()
    pred_weak[::4] = (pred_weak[::4] + 1) % 4
    boot = paired_bootstrap_macro_f1(yt, pred_strong, pred_weak, n_bootstrap=500, seed=42)
    assert boot["significant_at_005"] is True
    assert boot["delta_a_minus_b"] > 0.1
    mc = mcnemar_test(yt, pred_strong, pred_weak)
    assert mc["significant_at_005"] is True

    # Identical predictions must NEVER pass significance gate
    boot_tie = paired_bootstrap_macro_f1(yt, pred_strong, pred_strong, n_bootstrap=200, seed=42)
    assert boot_tie["significant_at_005"] is False


@pytest.mark.unit
def test_m3_pending_status_and_per_repo_metrics() -> None:
    status = M3DistilRoBertaOnnx.pending_status_summary()
    assert status["status"] == "pending_colab_t4_gpu_execution"
    assert "distilroberta-base" in status["pretrained_model_id"]

    yt = np.array([0, 1, 2, 3] * 10, dtype=np.int32)
    yp = yt.copy()
    yp[:10] = 0  # Repo A gets poor predictions
    repos = ["org/repo_a"] * 20 + ["org/repo_b"] * 20
    rep = compute_per_repo_metrics(yt, yp, repos, min_samples_for_worst=10)
    assert rep["worst_repo"] == "org/repo_a"
    assert rep["worst_repo_macro_f1"] < 1.0
    cm = compute_classification_metrics(yt, yp)
    assert cm["n_samples"] == 40
