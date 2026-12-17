"""Unit, C5 integrity, and clustering tests for Stage D (BP-11) embedder & semantic dedupe."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from triage.dedupe.semantic_dedupe import (
    compute_embeddings_resumable,
    find_near_duplicate_clusters,
)
from triage.features.embedder import (
    DEFAULT_ONNX_ARTIFACT_KEY,
    DEFAULT_TOKENIZER_ARTIFACT_KEY,
    BgeSmallOnnxEmbedder,
    _assert_allowed_hf_url,
)
from triage.security.errors import ManifestIntegrityError, UnsafeArtifactFormatError
from triage.security.manifest import generate_manifest

pytestmark = pytest.mark.unit


def _build_synthetic_cls_onnx(onnx_path: Path, *, hidden_dim: int = 64) -> None:
    """Create a tiny valid deterministic ONNX model mapping `(B, S)` -> `(B, S, D)` float32."""
    import onnx
    from onnx import TensorProto, helper

    # Embed table of shape (64, hidden_dim) with deterministic sinusoidal rows
    table = np.zeros((64, hidden_dim), dtype=np.float32)
    for tok_id in range(64):
        for d in range(hidden_dim):
            table[tok_id, d] = np.sin((tok_id + 1) * (d + 1) * 0.37) + np.cos(
                (tok_id + 2) * (d + 3) * 0.19
            )

    emb_init = helper.make_tensor(
        name="emb_weight",
        data_type=TensorProto.FLOAT,
        dims=[64, hidden_dim],
        vals=table.flatten().tolist(),
    )
    mod_val = helper.make_tensor("mod_64", TensorProto.INT64, [1], [64])

    # Clamped index via Mod(input_ids, 64) -> Gather -> Mul by mask -> mean-shifted CLS
    # Gather(emb_weight, input_ids) + Sum(attention_mask) so CLS depends on content only.
    n_mod = helper.make_node("Mod", ["input_ids", "mod_64"], ["safe_ids"])
    n_gather = helper.make_node("Gather", ["emb_weight", "safe_ids"], ["tok_vecs"], axis=0)
    n_cast = helper.make_node("Cast", ["attention_mask"], ["mask_f"], to=TensorProto.FLOAT)
    n_unsq = helper.make_node("Unsqueeze", ["mask_f", "axis_last"], ["mask_3d"])
    n_mul = helper.make_node("Mul", ["tok_vecs", "mask_3d"], ["masked_vecs"])
    # Sum over sequence axis (axis=1) and broadcast-add to token_vecs so position 0 reflects content
    n_sum = helper.make_node("ReduceSum", ["masked_vecs", "axis_seq"], ["seq_sum"], keepdims=1)
    n_add = helper.make_node("Add", ["tok_vecs", "seq_sum"], ["last_hidden_state"])

    axis_last = helper.make_tensor("axis_last", TensorProto.INT64, [1], [-1])
    axis_seq = helper.make_tensor("axis_seq", TensorProto.INT64, [1], [1])

    graph = helper.make_graph(
        [n_mod, n_gather, n_cast, n_unsq, n_mul, n_sum, n_add],
        "synthetic_bge_cls_test",
        inputs=[
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "seq"]),
            helper.make_tensor_value_info("token_type_ids", TensorProto.INT64, ["batch", "seq"]),
        ],
        outputs=[
            helper.make_tensor_value_info(
                "last_hidden_state", TensorProto.FLOAT, ["batch", "seq", hidden_dim]
            )
        ],
        initializer=[emb_init, mod_val, axis_last, axis_seq],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(onnx_path))


def _build_synthetic_tokenizer(tok_path: Path) -> None:
    """Create a tiny deterministic WordLevel `tokenizer.json` without network access."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "crash": 4,
        "bug": 5,
        "memory": 6,
        "leak": 7,
        "feature": 8,
        "docs": 9,
        "traceback": 10,
        "segfault": 11,
        "token": 12,
        "tailerror": 13,
        "headword": 14,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))


def test_embedder_manifest_verification_cls_pooling_l2_and_head_tail(tmp_path: Path) -> None:
    """Verified ONNX embedder produces unit-norm CLS vectors, batch parity, and Head+Tail."""
    onnxruntime = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("tokenizers")
    assert onnxruntime is not None

    model_dir = tmp_path / "models" / "bge-small-en-v1.5"
    onnx_path = model_dir / "model_int8.onnx"
    tok_path = model_dir / "tokenizer.json"
    manifest_path = tmp_path / "results" / "manifest.json"

    _build_synthetic_cls_onnx(onnx_path, hidden_dim=64)
    _build_synthetic_tokenizer(tok_path)

    generate_manifest(
        {
            DEFAULT_ONNX_ARTIFACT_KEY: (onnx_path, "onnx_embedder_int8"),
            DEFAULT_TOKENIZER_ARTIFACT_KEY: (tok_path, "tokenizer_json"),
        },
        base_dir=tmp_path,
        output_path=manifest_path,
    )

    from triage.config import EmbedderConfig

    cfg = EmbedderConfig(
        model_id="synthetic/bge-test",
        pooling="cls",
        l2_normalize=True,
        quantization="int8",
        max_length=32,
        embedding_dim=64,
        onnx_threads=1,
    )
    embedder = BgeSmallOnnxEmbedder.from_manifest(
        manifest_path=manifest_path,
        base_dir=tmp_path,
        embedder_cfg=cfg,
    )

    # Verify Head+Tail truncation preserves both headword and tailerror within max_length=32
    long_text = "headword " + ("token " * 50) + "tailerror"
    seqs = embedder._tokenize_to_ids([long_text])
    assert len(seqs[0]) == 32
    assert seqs[0][0] == 2  # [CLS]
    assert seqs[0][-1] == 3  # [SEP]
    assert 14 in seqs[0]  # headword preserved
    assert 13 in seqs[0]  # tailerror preserved

    texts = [
        "crash bug memory leak",
        "docs",
        "feature crash bug memory leak traceback segfault",
        "bug segfault",
    ]
    vecs_sorted = embedder.encode(texts, batch_size=2, sort_by_length=True)
    vecs_unsorted = embedder.encode(texts, batch_size=4, sort_by_length=False)

    assert vecs_sorted.shape == (4, 64)
    assert vecs_sorted.dtype == np.float32
    norms = np.linalg.norm(vecs_sorted, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Padding tokens are masked out, so sorted dynamic batches match unsorted padded batches
    assert np.allclose(vecs_sorted, vecs_unsorted, atol=1e-5)


@pytest.mark.adversarial
def test_embedder_rejects_tampered_onnx_and_disallowed_extensions(tmp_path: Path) -> None:
    """C5 fail-closed check: tampered ONNX/tokenizer bytes or `.pkl` artifacts MUST be rejected."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("tokenizers")

    model_dir = tmp_path / "models" / "bge-small-en-v1.5"
    onnx_path = model_dir / "model_int8.onnx"
    tok_path = model_dir / "tokenizer.json"
    manifest_path = tmp_path / "results" / "manifest.json"

    _build_synthetic_cls_onnx(onnx_path, hidden_dim=16)
    _build_synthetic_tokenizer(tok_path)
    generate_manifest(
        {
            DEFAULT_ONNX_ARTIFACT_KEY: (onnx_path, "onnx_embedder_int8"),
            DEFAULT_TOKENIZER_ARTIFACT_KEY: (tok_path, "tokenizer_json"),
        },
        base_dir=tmp_path,
        output_path=manifest_path,
    )

    # Tamper 1 byte in ONNX file -> MUST fail closed
    raw = bytearray(onnx_path.read_bytes())
    raw[-1] ^= 0xFF
    onnx_path.write_bytes(bytes(raw))

    with pytest.raises(ManifestIntegrityError):
        BgeSmallOnnxEmbedder.from_manifest(manifest_path=manifest_path, base_dir=tmp_path)

    # Disallowed pickle artifact inside manifest -> MUST fail closed
    pkl_path = model_dir / "evil.pkl"
    pkl_path.write_bytes(b"not-a-safe-artifact")
    with pytest.raises(UnsafeArtifactFormatError):
        generate_manifest(
            {"evil": (pkl_path, "unsafe")},
            base_dir=tmp_path,
            output_path=tmp_path / "results" / "evil_manifest.json",
        )


@pytest.mark.adversarial
def test_hf_download_url_allowlist_blocks_ssrf_and_http() -> None:
    """Only HTTPS huggingface.co / hf.co URLs are permitted for model provisioning."""
    _assert_allowed_hf_url(
        "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/tokenizer.json"
    )
    _assert_allowed_hf_url("https://cdn-lfs.hf.co/repos/some-blob")
    with pytest.raises(ValueError):
        _assert_allowed_hf_url(
            "http://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/tokenizer.json"
        )
    with pytest.raises(ValueError):
        _assert_allowed_hf_url("https://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        _assert_allowed_hf_url("https://evil-huggingface.co.attacker.example/model.onnx")


def test_semantic_near_dedup_earliest_canonical_threshold_and_provenance() -> None:
    """Star-bounded exact + cosine > 0.95 keeps earliest root, blocks chains, flags conflicts."""
    # Construct unit vectors with exact controlled cosines:
    # v0 = [1, 0, 0, 0]
    # v1 = exact content dup of v0 (later timestamp, in 60d window -> prevents temporal leak!)
    # v2 = cosine 0.97 with v0 (cross-repo, same label -> merged!)
    # v2_conflict = cosine 0.97 with v0 (conflicting label -> FLAGGED, NOT silently merged!)
    # v3 = cosine 0.985 with v2, but cosine 0.92 < 0.95 with v0 (transitive chain -> MUST BE KEPT!)
    # v4 = cosine 0.94 with v0 (strictly <= 0.95 -> MUST BE KEPT!)
    v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.97, np.sqrt(1.0 - 0.97**2), 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.92, np.sqrt(1.0 - 0.92**2), 0.0, 0.0], dtype=np.float32)
    assert float(np.dot(v2, v3)) > 0.95
    assert float(np.dot(v0, v3)) < 0.95
    v4 = np.array([0.94, 0.0, np.sqrt(1.0 - 0.94**2), 0.0], dtype=np.float32)
    assert float(np.dot(v0, v4)) < 0.95
    assert float(np.dot(v2, v4)) < 0.95

    # Deliberately scramble input order to verify earliest-first sorting & permutation invariance
    embeddings = np.vstack([v3, v0, v4, v2, v0, v2])
    uids = ["repoB#3", "repoA#1", "repoC#5", "repoB#2", "repoA#4", "repoD#6"]
    repos = ["org/repoB", "org/repoA", "org/repoC", "org/repoB", "org/repoA", "org/repoD"]
    times = [
        "2026-05-10T00:00:00+00:00",  # repoB#3 (transitive chain -> MUST NOT merge into repoA#1)
        "2025-01-01T00:00:00+00:00",  # repoA#1 (EARLIEST -> canonical root!)
        "2025-06-01T00:00:00+00:00",  # repoC#5 (cos 0.94 -> kept)
        "2025-03-01T00:00:00+00:00",  # repoB#2 (cross-repo same-label semantic dup of repoA#1)
        "2026-05-01T00:00:00+00:00",  # repoA#4 (exact content_sha256 dup of repoA#1, 60d window)
        "2025-04-01T00:00:00+00:00",  # repoD#6 (conflicting label 'question' -> FLAGGED, kept)
    ]
    labels = ["bug", "bug", "feature", "bug", "bug", "question"]
    partitions = [
        "primary_temporal_window",
        "primary_historical",
        "primary_historical",
        "primary_historical",
        "primary_temporal_window",
        "primary_historical",
    ]
    shas = ["sha3", "sha1", "sha5", "sha2", "sha1", "sha6"]
    texts = [
        "Worker pool socket timeout during reconnect after restart",
        "Server crash during startup socket bind failure",
        "Add dark mode option for console output",
        "Server crash during startup socket bind failure on linux",
        "Server crash during startup socket bind failure",
        "Server crash during startup socket bind failure",
    ]

    kept_idx, removed, summary = find_near_duplicate_clusters(
        record_uids=uids,
        repos=repos,
        created_at_utcs=times,
        canonical_labels=labels,
        partitions=partitions,
        content_sha256s=shas,
        texts_stripped=texts,
        embeddings=embeddings,
        cosine_threshold=0.95,
        block_size=2,
    )

    kept_uids = {uids[i] for i in kept_idx}
    # Kept: repoA#1 (root), repoC#5 (<0.95), repoB#3 (blocked chain), repoD#6 (label conflict)
    assert kept_uids == {"repoA#1", "repoC#5", "repoB#3", "repoD#6"}
    assert summary["input_count"] == 6
    assert summary["kept_count"] == 4
    assert summary["removed_count"] == 2
    assert summary["non_singleton_clusters"] == 1
    assert summary["max_cluster_size"] == 3
    assert summary["removed_cross_repo"] == 1
    assert summary["removed_within_repo"] == 1
    assert summary["removed_with_label_conflict"] == 0
    assert summary["prevented_temporal_boundary_leaks"] == 1
    assert summary["canonical_similarity_stats"]["count_le_threshold"] == 0
    assert summary["flagged_by_reason"]["conflicting_canonical_label"] >= 1

    removed_by_uid = {r.removed_record_uid: r for r in removed}
    assert removed_by_uid["repoA#4"].canonical_record_uid == "repoA#1"
    assert removed_by_uid["repoA#4"].match_type == "exact_content_sha256"
    assert removed_by_uid["repoA#4"].prevented_temporal_boundary_leak is True
    assert removed_by_uid["repoB#2"].is_cross_repo is True
    assert removed_by_uid["repoB#2"].cosine_to_canonical > 0.95


def test_resumable_embeddings_checkpoint_recovers_identically(tmp_path: Path) -> None:
    """Interrupted embedding checkpoint resumes cleanly and matches unbroken execution."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("tokenizers")

    model_dir = tmp_path / "models"
    onnx_path = model_dir / "model_int8.onnx"
    tok_path = model_dir / "tokenizer.json"
    _build_synthetic_cls_onnx(onnx_path, hidden_dim=16)
    _build_synthetic_tokenizer(tok_path)

    embedder = BgeSmallOnnxEmbedder(
        onnx_path=onnx_path,
        tokenizer_path=tok_path,
        max_length=16,
        embedding_dim=16,
        onnx_threads=1,
    )
    texts = [
        "crash bug",
        "feature docs",
        "memory leak segfault",
        "traceback bug",
        "docs feature",
    ]
    expected = embedder.encode(texts, batch_size=2, sort_by_length=True)

    npy_path = tmp_path / "emb.npy"
    ckpt_path = tmp_path / "emb_ckpt.json"

    # Simulate partial checkpoint after first 2 rows
    mmap = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float32, shape=(5, 16))
    mmap[:2] = expected[:2]
    mmap.flush()
    del mmap
    ckpt_path.write_text(
        json.dumps(
            {
                "total_rows": 5,
                "completed_rows": 2,
                "embedding_dim": 16,
                "onnx_path": str(embedder.onnx_path),
                "completed": False,
            }
        ),
        encoding="utf-8",
    )

    resumed_arr, stats = compute_embeddings_resumable(
        embedder,
        texts,
        output_npy_path=npy_path,
        checkpoint_json_path=ckpt_path,
        batch_size=2,
        chunk_size=2,
        progress_every_chunks=0,
    )
    assert stats["resumed_from_row"] == 2
    assert stats["newly_encoded_rows"] == 3
    assert np.allclose(np.asarray(resumed_arr), expected, atol=1e-5)
