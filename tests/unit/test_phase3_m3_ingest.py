"""Unit tests for Stage A M3 (`distilroberta-base`) bundle validation & fail-closed guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from triage.eval.m3_ingest import validate_m3_export_bundle
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import compute_file_sha256


@pytest.mark.unit
def test_validate_m3_bundle_missing_files_fails_closed(tmp_path: Path) -> None:
    m3_dir = tmp_path / "models" / "m3_distilroberta"
    m3_dir.mkdir(parents=True)
    with pytest.raises(ManifestIntegrityError, match="missing"):
        validate_m3_export_bundle(m3_dir, base_dir=tmp_path, manifest_path=tmp_path / "m.json")


@pytest.mark.unit
def test_validate_m3_bundle_verifies_sha256_and_rejects_tamper(tmp_path: Path) -> None:
    m3_dir = tmp_path / "models" / "m3_distilroberta"
    m3_dir.mkdir(parents=True)
    onnx_f = m3_dir / "model_int8.onnx"
    tok_f = m3_dir / "tokenizer.json"
    onnx_f.write_bytes(b"fake-onnx-header-bytes-for-hash-check")
    tok_f.write_text('{"version": "1.0"}\n', encoding="utf-8")

    prov_f = m3_dir / "m3_gpu_provenance.json"
    prov_f.write_text(
        json.dumps(
            {
                "int8_onnx_sha256": compute_file_sha256(onnx_f),
                "tokenizer_sha256": compute_file_sha256(tok_f),
            }
        ),
        encoding="utf-8",
    )

    res = validate_m3_export_bundle(m3_dir, base_dir=tmp_path, manifest_path=tmp_path / "m.json")
    assert res["meets_150mb_budget"] is True
    assert res["onnx_sha256"] == compute_file_sha256(onnx_f)

    # Tamper ONNX bytes -> provenance hash mismatch must fail closed
    onnx_f.write_bytes(b"tampered-onnx-bytes")
    with pytest.raises(ManifestIntegrityError, match="SHA-256 mismatch"):
        validate_m3_export_bundle(m3_dir, base_dir=tmp_path, manifest_path=tmp_path / "m.json")
