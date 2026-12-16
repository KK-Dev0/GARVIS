"""Unit & adversarial tests for Stage D (Option D1) GPU handoff, SHA-256 & alignment safeguards."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from triage.clean.pipeline import CLEANED_CORPUS_SCHEMA
from triage.dedupe.gpu_handoff import (
    PINNED_BGE_SMALL_ARTIFACTS,
    compute_record_uid_order_sha256,
    export_minimal_embedding_input,
    validate_transferred_embeddings,
    verify_and_run_local_dedup_from_gpu_embeddings,
)
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import compute_file_sha256
from triage.security.pii import scrub_pii_and_secrets

pytestmark = pytest.mark.unit


def _write_synthetic_cleaned_parquet(
    path: Path,
    *,
    rows: list[dict],
) -> None:
    buf: dict[str, list] = {name: [] for name in CLEANED_CORPUS_SCHEMA.names}
    for i, r in enumerate(rows):
        dt = datetime(2026, 5, 1 + i, 12, 0, 0, tzinfo=UTC)
        buf["record_uid"].append(r["record_uid"])
        buf["source_corpus"].append("s2_graphql_v4")
        buf["repo_full_name"].append(r["repo"])
        buf["issue_number"].append(i + 1)
        buf["node_id"].append(f"I_{i + 1}")
        buf["created_at"].append(dt.replace(tzinfo=None))
        buf["created_at_utc"].append(r.get("created_at_utc", dt.isoformat()))
        buf["protocol_t1_partition"].append(r.get("partition", "primary_historical"))
        buf["split_role_constraint"].append("any")
        buf["canonical_label"].append(r["label"])
        buf["matched_canonical_count"].append(1)
        buf["raw_labels_json"].append(json.dumps([r["label"]]))
        buf["title_sanitized"].append(r["text"])
        buf["title_stripped"].append(r["text"])
        buf["text_raw"].append(r["text"])
        buf["text_stripped"].append(r["text"])
        buf["content_sha256"].append(r.get("sha", f"sha_{i}"))
        buf["has_traceback"].append(False)
        buf["has_code_block"].append(False)
        buf["log_line_count"].append(0)
        buf["char_len"].append(len(r["text"]))
        buf["lang_code"].append("en")
        buf["pii_redaction_count"].append(0)
        buf["had_bidi_or_zw"].append(False)
        buf["title_prefix_stripped"].append(False)
        buf["body_headers_stripped_count"].append(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pydict(buf, schema=CLEANED_CORPUS_SCHEMA), path)


@pytest.mark.adversarial
def test_unclosed_pem_private_key_redacted_by_c6_and_gpu_export(tmp_path: Path) -> None:
    """Regression: unclosed/truncated PEM private keys must be scrubbed by C6 & GPU export."""
    unclosed = (
        "Crash while loading TLS key:\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA1234567890abcdefABCDEF0123456789==\n"
        "truncated before END marker"
    )
    res = scrub_pii_and_secrets(unclosed)
    assert "BEGIN RSA PRIVATE KEY" not in res.text
    assert "MIIEowIBAAKCAQEA" not in res.text
    assert "[REDACTED_PRIVATE_KEY]" in res.text
    assert res.counts.get("private_key_unclosed", 0) == 1

    prim_pq = tmp_path / "primary.parquet"
    _write_synthetic_cleaned_parquet(
        prim_pq,
        rows=[
            {"record_uid": "org/a#1:I_1", "repo": "org/a", "label": "bug", "text": unclosed},
            {
                "record_uid": "org/a#2:I_2",
                "repo": "org/a",
                "label": "feature",
                "text": "Normal feature",
            },
        ],
    )
    manifest = export_minimal_embedding_input(
        source_primary_parquet=prim_pq,
        output_dir=tmp_path / "handoff",
    )
    assert manifest["row_count"] == 2
    assert manifest["columns_exported"] == ["row_index", "record_uid", "text_stripped"]
    assert manifest["unredacted_secret_hits"] == 0
    assert manifest["defense_in_depth_c6_redacted_rows"] == 1

    exported = pq.read_table(tmp_path / "handoff" / "t2_primary_embed_input.parquet")
    assert "BEGIN RSA PRIVATE KEY" not in exported.column("text_stripped")[0].as_py()


@pytest.mark.adversarial
def test_gpu_export_rejects_forbidden_post_creation_columns(tmp_path: Path) -> None:
    """Safeguard: GPU handoff export refuses any Parquet carrying t > 0 leakage columns."""
    bad_pq = tmp_path / "leaky.parquet"
    tbl = pa.Table.from_pydict(
        {
            "record_uid": ["org/a#1:I_1"],
            "text_stripped": ["clean issue"],
            "closed_at": ["2026-05-02T00:00:00Z"],
        }
    )
    pq.write_table(tbl, bad_pq)
    with pytest.raises(ManifestIntegrityError, match="forbidden post-creation"):
        export_minimal_embedding_input(source_primary_parquet=bad_pq, output_dir=tmp_path / "out")


def test_verify_and_run_local_dedup_from_gpu_embeddings_end_to_end(tmp_path: Path) -> None:
    """Safeguards #4-#15: verified GPU .npy embeddings cluster locally without touching sources."""
    prim_pq = tmp_path / "t2_primary_cleaned.parquet"
    fut_pq = tmp_path / "t2_future_drift_cleaned.parquet"
    _write_synthetic_cleaned_parquet(
        prim_pq,
        rows=[
            {
                "record_uid": "org/a#1:I_1",
                "repo": "org/a",
                "label": "bug",
                "text": "Crash on null pointer in parser",
                "created_at_utc": "2026-01-10T00:00:00+00:00",
                "partition": "primary_historical",
            },
            {
                "record_uid": "org/b#2:I_2",
                "repo": "org/b",
                "label": "bug",
                "text": "Parser crashes on null pointer input",
                "created_at_utc": "2026-05-10T00:00:00+00:00",
                "partition": "primary_temporal_window",
            },
            {
                "record_uid": "org/c#3:I_3",
                "repo": "org/c",
                "label": "documentation",
                "text": "Add installation guide for Windows PowerShell",
                "created_at_utc": "2026-02-15T00:00:00+00:00",
                "partition": "primary_historical",
            },
        ],
    )
    _write_synthetic_cleaned_parquet(
        fut_pq,
        rows=[
            {
                "record_uid": "org/a#99:I_99",
                "repo": "org/a",
                "label": "bug",
                "text": "Future drift issue July 2026",
                "created_at_utc": "2026-07-01T00:00:00+00:00",
                "partition": "future_drift_post_horizon",
            }
        ],
    )

    prim_sha_before = compute_file_sha256(prim_pq)
    fut_sha_before = compute_file_sha256(fut_pq)

    # Create controlled unit-norm (3, 384) float32 embeddings where row 0 & row 1 have cos=0.98
    emb = np.zeros((3, 384), dtype=np.float32)
    emb[0, 0] = 1.0
    emb[1, 0] = 0.98
    emb[1, 1] = float(np.sqrt(1.0 - 0.98**2))
    emb[2, 2] = 1.0

    emb_npy = tmp_path / "handoff" / "t2_primary_bge_embeddings.npy"
    emb_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_npy, emb)

    uid_order_sha = compute_record_uid_order_sha256(["org/a#1:I_1", "org/b#2:I_2", "org/c#3:I_3"])
    prov_path = tmp_path / "handoff" / "t2_primary_bge_embeddings_provenance.json"
    prov_path.write_text(
        json.dumps(
            {
                "embeddings_sha256": compute_file_sha256(emb_npy),
                "record_uid_order_sha256": uid_order_sha,
                "verified_model_artifacts": {
                    "tokenizer.json": PINNED_BGE_SMALL_ARTIFACTS["tokenizer.json"]["sha256"],
                    "model.safetensors": PINNED_BGE_SMALL_ARTIFACTS["model.safetensors"]["sha256"],
                },
            }
        ),
        encoding="utf-8",
    )

    out_dedup = tmp_path / "t2_primary_deduped.parquet"
    out_clusters = tmp_path / "t2_semantic_dedup_clusters.jsonl"
    out_report = tmp_path / "t2_semantic_dedup_report.json"

    report = verify_and_run_local_dedup_from_gpu_embeddings(
        source_primary_parquet=prim_pq,
        future_drift_parquet=fut_pq,
        embeddings_npy_path=emb_npy,
        provenance_json_path=prov_path,
        output_deduped_parquet=out_dedup,
        output_clusters_jsonl=out_clusters,
        output_report_json=out_report,
        cosine_threshold=0.95,
        run_local_int8_parity_check=False,
    )

    assert report["splits_frozen"] is False
    assert report["before_total"] == 3
    assert report["after_total"] == 2
    assert report["dedup_summary"]["removed_count"] == 1
    assert report["dedup_summary"]["removed_cross_repo"] == 1
    assert report["dedup_summary"]["prevented_temporal_boundary_leaks"] == 1
    assert compute_file_sha256(prim_pq) == prim_sha_before
    assert compute_file_sha256(fut_pq) == fut_sha_before


@pytest.mark.adversarial
def test_validate_transferred_embeddings_fails_closed_on_tamper_and_misalignment(
    tmp_path: Path,
) -> None:
    """Safeguards #2, #5, #7, #9: reject tampered .npy, wrong model hash, bad order, or NaN."""
    prim_pq = tmp_path / "primary.parquet"
    _write_synthetic_cleaned_parquet(
        prim_pq,
        rows=[
            {"record_uid": "org/a#1:I_1", "repo": "org/a", "label": "bug", "text": "one"},
            {"record_uid": "org/a#2:I_2", "repo": "org/a", "label": "bug", "text": "two"},
        ],
    )
    emb = np.zeros((2, 384), dtype=np.float32)
    emb[0, 0] = 1.0
    emb[1, 1] = 1.0
    emb_npy = tmp_path / "emb.npy"
    np.save(emb_npy, emb)
    good_sha = compute_file_sha256(emb_npy)
    good_order = compute_record_uid_order_sha256(["org/a#1:I_1", "org/a#2:I_2"])

    def _write_prov(overrides: dict) -> Path:
        payload = {
            "embeddings_sha256": good_sha,
            "record_uid_order_sha256": good_order,
            "verified_model_artifacts": {
                "tokenizer.json": PINNED_BGE_SMALL_ARTIFACTS["tokenizer.json"]["sha256"],
                "onnx/model.onnx": PINNED_BGE_SMALL_ARTIFACTS["onnx/model.onnx"]["sha256"],
            },
        }
        payload.update(overrides)
        p = tmp_path / "prov.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    # 1. Tampered embeddings_sha256 -> reject
    p_bad_sha = _write_prov({"embeddings_sha256": "0" * 64})
    with pytest.raises(ManifestIntegrityError, match="SHA-256 mismatch"):
        validate_transferred_embeddings(
            embeddings_npy_path=emb_npy,
            provenance_json_path=p_bad_sha,
            source_primary_parquet=prim_pq,
        )

    # 2. Swapped row order hash -> reject
    p_bad_ord = _write_prov(
        {"record_uid_order_sha256": compute_record_uid_order_sha256(["org/a#2:I_2", "org/a#1:I_1"])}
    )
    with pytest.raises(ManifestIntegrityError, match="Row-alignment mismatch"):
        validate_transferred_embeddings(
            embeddings_npy_path=emb_npy,
            provenance_json_path=p_bad_ord,
            source_primary_parquet=prim_pq,
        )

    # 3. Unverified pickle weights -> reject
    p_bad_wt = _write_prov(
        {
            "verified_model_artifacts": {
                "tokenizer.json": PINNED_BGE_SMALL_ARTIFACTS["tokenizer.json"]["sha256"],
                "pytorch_model.bin": "a" * 64,
            }
        }
    )
    with pytest.raises(ManifestIntegrityError, match="onnx/model.onnx"):
        validate_transferred_embeddings(
            embeddings_npy_path=emb_npy,
            provenance_json_path=p_bad_wt,
            source_primary_parquet=prim_pq,
        )

    # 4. Non-finite NaN embedding -> reject even if SHA-256 matches
    emb_nan = emb.copy()
    emb_nan[1, 0] = np.nan
    np.save(emb_npy, emb_nan)
    p_nan = _write_prov({"embeddings_sha256": compute_file_sha256(emb_npy)})
    with pytest.raises(ManifestIntegrityError, match="Non-finite"):
        validate_transferred_embeddings(
            embeddings_npy_path=emb_npy,
            provenance_json_path=p_nan,
            source_primary_parquet=prim_pq,
        )
