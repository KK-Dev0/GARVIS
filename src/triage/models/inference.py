"""Unified C5-Verified CPU Triage Inference Engine with Automatic M1 TF-IDF Fallback.

Implements Blueprint v4.0 §4, D3, C1–C8, and §12.4:
- Verifies every `.onnx`, `.safetensors`, and `.json` artifact against `results/manifest.json`
  prior to loading (zero `pickle`/`joblib`).
- Automatically falls back to C5-verified M1 TF-IDF with explicit `fallback_active=True`
  and `"Fallback Model Active"` telemetry if ONNX fails checksum or runtime load.
- Executes deterministic local inference with zero generative LLM calls and zero GitHub writes.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from triage.calibrate.temperature import TemperatureCalibrator
from triage.clean.text_features import (
    clean_issue_record,
    extract_structural_features,
    mask_urls_mentions_hashes,
)
from triage.config import PROJECT_ROOT, load_all_configs
from triage.dedupe.retrieval import DuplicateCandidate, search_top_k_duplicates
from triage.features.embedder import BgeSmallOnnxEmbedder
from triage.models.m1_tfidf import M1TfidfLogReg
from triage.models.m2_bge_linear import M2BgeLinear
from triage.models.m4_stacker import M4OofStacker
from triage.models.serialization import DEFAULT_MANIFEST_PATH, softmax
from triage.priority.checklist import detect_spam_or_empty
from triage.priority.estimator import OrdinalPriorityEstimator
from triage.security.adversarial import detect_prompt_injection
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import load_manifest
from triage.security.pii import scrub_pii_and_secrets
from triage.security.sanitizer import sanitize_issue_fields

FALLBACK_BANNER = "Fallback Model Active"


@dataclass
class TriageInferenceEngine:
    """Self-contained local CPU inference engine with C5 manifest checks and graceful fallback."""

    m1_fallback: M1TfidfLogReg
    m1_calibrator: TemperatureCalibrator
    priority_model: OrdinalPriorityEstimator
    embedder: BgeSmallOnnxEmbedder | None = None
    m2_model: M2BgeLinear | None = None
    m4_stacker: M4OofStacker | None = None
    primary_calibrator: TemperatureCalibrator | None = None
    active_model_name: str = "M2_BGE_Small_LogReg"
    fallback_active: bool = False
    fallback_reason: str | None = None

    @classmethod
    def from_manifest(
        cls,
        *,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        base_dir: Path = PROJECT_ROOT,
        force_fallback: bool = False,
    ) -> TriageInferenceEngine:
        """Load C5-verified Phase 3 artifacts, falling back to M1 TF-IDF if ONNX fails."""
        m1 = M1TfidfLogReg.load_verified(manifest_path=manifest_path, base_dir=base_dir)
        m1_cal = TemperatureCalibrator.load_verified(
            artifact_key="m1_calibrator",
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        priority_model = OrdinalPriorityEstimator.load_verified(
            manifest_path=manifest_path,
            base_dir=base_dir,
        )

        if force_fallback:
            return cls(
                m1_fallback=m1,
                m1_calibrator=m1_cal,
                priority_model=priority_model,
                active_model_name="M1_TFIDF_LogReg_Fallback",
                fallback_active=True,
                fallback_reason="Fallback mode explicitly requested.",
            )

        manifest = load_manifest(manifest_path)
        try:
            embedder = BgeSmallOnnxEmbedder.from_manifest(
                manifest_path=manifest_path,
                base_dir=base_dir,
            )
            m2 = M2BgeLinear.load_verified(manifest_path=manifest_path, base_dir=base_dir)
            m4: M4OofStacker | None = None
            active_name = "M2_BGE_Small_LogReg"
            if (
                "m4_stacker_weights" in manifest.artifacts
                and "m4_stacker_meta" in manifest.artifacts
            ):
                m4 = M4OofStacker.load_verified(manifest_path=manifest_path, base_dir=base_dir)
                active_name = "M4_OOF_Stacker_M1_M2_Struct"

            primary_cal = TemperatureCalibrator.load_verified(
                artifact_key="primary_calibrator",
                manifest_path=manifest_path,
                base_dir=base_dir,
            )
            return cls(
                m1_fallback=m1,
                m1_calibrator=m1_cal,
                priority_model=priority_model,
                embedder=embedder,
                m2_model=m2,
                m4_stacker=m4,
                primary_calibrator=primary_cal,
                active_model_name=active_name,
                fallback_active=False,
                fallback_reason=None,
            )
        except (ManifestIntegrityError, OSError, RuntimeError, ValueError) as exc:
            return cls(
                m1_fallback=m1,
                m1_calibrator=m1_cal,
                priority_model=priority_model,
                active_model_name="M1_TFIDF_LogReg_Fallback",
                fallback_active=True,
                fallback_reason=f"ONNX primary path unavailable ({type(exc).__name__}: {exc})",
            )

    def triage_issue(
        self,
        *,
        title: str,
        body: str,
        candidate_embeddings: np.ndarray | None = None,
        candidate_metadata: Sequence[dict[str, Any]] | None = None,
        include_attribution: bool = False,
        exclude_uid: str | None = None,
    ) -> dict[str, Any]:
        """Run complete end-to-end deterministic local CPU triage on one untrusted GitHub issue."""
        t0 = time.perf_counter()
        configs = load_all_configs()
        rules = configs.priority_rules

        cleaned, drop_reason = clean_issue_record(
            title,
            body,
            data_cfg=configs.data_pipeline,
            drop_blank_title_after_prefix_strip=False,
        )
        if cleaned is not None:
            title_san = cleaned.title_sanitized
            body_san = cleaned.body_sanitized
            feats = cleaned.features
            text_input = cleaned.text_stripped or cleaned.text_raw
            pii_count = cleaned.pii_redaction_count
            had_bidi_zw = cleaned.had_bidi_or_zw
        else:
            # Handle short / empty-body runtime submissions cleanly (raises PayloadTooLargeError
            # on C1 oversized payloads as required by HTTP 413 defense)
            lim = configs.data_pipeline.sanitization_limits
            t_c1, b_c1 = sanitize_issue_fields(
                title,
                body,
                max_title_chars=lim.max_title_chars,
                max_body_chars=lim.max_body_chars,
            )
            t_c6 = scrub_pii_and_secrets(t_c1.text)
            b_c6 = scrub_pii_and_secrets(b_c1.text)
            title_san = t_c6.text
            body_san = b_c6.text
            feats = extract_structural_features(title_san, body_san)
            text_input = mask_urls_mentions_hashes(f"{title_san}\n\n{body_san}".strip())
            pii_count = t_c6.total_redactions + b_c6.total_redactions
            had_bidi_zw = (
                t_c1.had_bidi_chars
                or b_c1.had_bidi_chars
                or t_c1.had_zero_width_chars
                or b_c1.had_zero_width_chars
                or t_c1.had_null_bytes
                or b_c1.had_null_bytes
            )

        prompt_injections = detect_prompt_injection(f"{title_san}\n{body_san}")
        spam = detect_spam_or_empty(title_san, body_san)

        t_clean_ms = (time.perf_counter() - t0) * 1000.0
        t_cls_start = time.perf_counter()

        embedding_vec: np.ndarray | None = None
        if not self.fallback_active and self.embedder is not None and self.m2_model is not None:
            embedding_vec = self.embedder.encode([text_input], batch_size=1, sort_by_length=False)
            m2_logits = self.m2_model.predict_logits_from_embeddings(embedding_vec)
            if self.m4_stacker is not None:
                m1_probs = self.m1_fallback.predict_proba([text_input])
                m2_probs = softmax(m2_logits)
                struct_row = np.array(
                    [
                        [
                            float(feats.has_traceback),
                            float(feats.has_code_block),
                            float(np.log1p(max(feats.log_line_count, 0))),
                            float(np.log1p(max(feats.char_len, 0))),
                        ]
                    ],
                    dtype=np.float32,
                )
                logits = self.m4_stacker.predict_logits(m1_probs, m2_probs, struct_row)
            else:
                logits = m2_logits
            calibrator = self.primary_calibrator or self.m1_calibrator
        else:
            logits = self.m1_fallback.predict_logits([text_input])
            calibrator = self.m1_calibrator

        cls_decision = calibrator.decide_single(logits[0], lang_code=feats.lang_code)
        t_cls_ms = (time.perf_counter() - t_cls_start) * 1000.0

        t_pri_start = time.perf_counter()
        cal_probs_vec = [cls_decision["probabilities"][c] for c in calibrator.classes]
        pri_decision = self.priority_model.predict_single(
            title=title_san,
            body=body_san,
            type_probs=cal_probs_vec,
            has_traceback=feats.has_traceback,
            has_code_block=feats.has_code_block,
            log_line_count=feats.log_line_count,
            char_len=feats.char_len,
            rules=rules,
        )
        t_pri_ms = (time.perf_counter() - t_pri_start) * 1000.0

        duplicates: list[dict[str, Any]] = []
        if (
            embedding_vec is not None
            and candidate_embeddings is not None
            and candidate_metadata is not None
        ):
            cands: list[DuplicateCandidate] = search_top_k_duplicates(
                embedding_vec[0],
                candidate_embeddings,
                candidate_metadata,
                cosine_threshold=rules.duplicate_detection.cosine_threshold,
                top_k=rules.duplicate_detection.top_k,
                exclude_uid=exclude_uid,
            )
            duplicates = [
                {
                    "record_uid": c.record_uid,
                    "issue_number": c.issue_number,
                    "title": c.title,
                    "similarity": c.similarity,
                }
                for c in cands
            ]

        attribution: dict[str, Any] | None = None
        if include_attribution:
            if not self.fallback_active and self.embedder is not None and self.m2_model is not None:
                attribution = self.m2_model.explain_occlusion(
                    text_input,
                    self.embedder,
                    max_variants=configs.train.selection_constraints.occlusion_max_variants,
                    top_k=5,
                    temperature=calibrator.temperature,
                )
            else:
                attribution = {
                    "method": "tfidf_linear",
                    "phrases": self.m1_fallback.explain_influential_phrases(text_input, top_k=5),
                }

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "engine": {
                "active_model": self.active_model_name,
                "fallback_active": self.fallback_active,
                "status_banner": FALLBACK_BANNER
                if self.fallback_active
                else "Primary Model Active",
                "fallback_reason": self.fallback_reason,
                "dry_run_enforced": True,
                "zero_llm_verified": True,
            },
            "classification": cls_decision,
            "priority": pri_decision,
            "duplicates": duplicates,
            "attribution": attribution,
            "security": {
                "pii_redaction_count": pii_count,
                "had_bidi_or_zw": had_bidi_zw,
                "prompt_injection_matches": list(prompt_injections),
                "spam_or_empty_flagged": spam.flagged,
                "spam_reasons": list(spam.reasons),
                "cleaning_fallback_reason": drop_reason,
            },
            "features_t0": {
                "has_traceback": feats.has_traceback,
                "has_code_block": feats.has_code_block,
                "log_line_count": feats.log_line_count,
                "char_len": feats.char_len,
                "lang_code": feats.lang_code,
            },
            "latency_ms": {
                "clean_and_sanitize": round(t_clean_ms, 3),
                "embed_and_classify": round(t_cls_ms, 3),
                "priority_and_checklist": round(t_pri_ms, 3),
                "total": round(total_ms, 3),
            },
        }
