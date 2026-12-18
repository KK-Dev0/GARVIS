"""M3 Fine-Tuned `distilroberta-base` int8 ONNX Runtime Loader (Blueprint v4.0 §7).

M3 fine-tuning (`distilroberta-base`, 3 seeds, Head+Tail 192+64=256 tokens, label
smoothing 0.05, AdamW lr=2e-5) targets Colab/Kaggle T4 GPU (`configs/train.yaml`).
This module provides the verified CPU ONNX inference contract with mandatory C5 SHA-256
manifest verification and honest unavailable/pending reporting when GPU-exported ONNX
weights have not yet been produced.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from triage import CANONICAL_CLASSES
from triage.config import PROJECT_ROOT, load_all_configs
from triage.models.serialization import DEFAULT_MANIFEST_PATH, softmax
from triage.security.errors import ManifestIntegrityError
from triage.security.manifest import load_manifest, verify_single_artifact

M3_ONNX_ARTIFACT_KEY = "m3_distilroberta_int8_onnx"
M3_TOKENIZER_ARTIFACT_KEY = "m3_distilroberta_tokenizer"


def is_m3_artifact_available(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    base_dir: Path = PROJECT_ROOT,
) -> bool:
    """Return True strictly if M3 int8 ONNX and tokenizer are registered and C5-verified."""
    if not manifest_path.is_file():
        return False
    try:
        manifest = load_manifest(manifest_path)
        if (
            M3_ONNX_ARTIFACT_KEY not in manifest.artifacts
            or M3_TOKENIZER_ARTIFACT_KEY not in manifest.artifacts
        ):
            return False
        verify_single_artifact(M3_ONNX_ARTIFACT_KEY, manifest_path=manifest_path, base_dir=base_dir)
        verify_single_artifact(
            M3_TOKENIZER_ARTIFACT_KEY,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        return True
    except (ManifestIntegrityError, OSError, ValueError):
        return False


class M3DistilRoBertaOnnx:
    """Verified int8 ONNX CPU inference wrapper for fine-tuned `distilroberta-base`."""

    def __init__(
        self,
        *,
        onnx_path: Path,
        tokenizer_path: Path,
        max_length: int = 256,
        head_tokens: int = 192,
        tail_tokens: int = 64,
        onnx_threads: int = 2,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.onnx_path = Path(onnx_path).resolve()
        self.tokenizer_path = Path(tokenizer_path).resolve()
        self.max_length = int(max_length)
        self.head_tokens = int(head_tokens)
        self.tail_tokens = int(tail_tokens)
        self.classes = CANONICAL_CLASSES

        self._tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self._bos_id = int(self._tokenizer.token_to_id("<s>") or 0)
        self._eos_id = int(self._tokenizer.token_to_id("</s>") or 2)
        self._pad_id = int(self._tokenizer.token_to_id("<pad>") or 1)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(onnx_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    @classmethod
    def from_manifest(
        cls,
        *,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        base_dir: Path = PROJECT_ROOT,
    ) -> M3DistilRoBertaOnnx:
        cfg = load_all_configs().train
        onnx_path = verify_single_artifact(
            M3_ONNX_ARTIFACT_KEY,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        tok_path = verify_single_artifact(
            M3_TOKENIZER_ARTIFACT_KEY,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
        return cls(
            onnx_path=onnx_path,
            tokenizer_path=tok_path,
            max_length=cfg.models.m3.max_length,
            head_tokens=cfg.models.m3.head_tokens,
            tail_tokens=cfg.models.m3.tail_tokens,
            onnx_threads=cfg.embedder.onnx_threads,
        )

    def _tokenize(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        max_inner = self.max_length - 2
        tail = min(self.tail_tokens, max_inner // 2)
        head = max_inner - tail
        encs = self._tokenizer.encode_batch(
            [t if isinstance(t, str) else "" for t in texts],
            add_special_tokens=False,
        )
        seqs: list[list[int]] = []
        for enc in encs:
            ids = enc.ids
            if len(ids) > max_inner:
                ids = ids[:head] + (ids[-tail:] if tail > 0 else [])
            seqs.append([self._bos_id, *ids, self._eos_id])

        seq_len = max(len(s) for s in seqs)
        input_ids = np.full((len(seqs), seq_len), self._pad_id, dtype=np.int64)
        mask = np.zeros((len(seqs), seq_len), dtype=np.int64)
        for idx, seq in enumerate(seqs):
            n = len(seq)
            input_ids[idx, :n] = seq
            mask[idx, :n] = 1
        return input_ids, mask

    def predict_logits(self, texts: Sequence[str], *, batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.empty((0, len(self.classes)), dtype=np.float64)
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            ids, mask = self._tokenize(batch)
            out = self._session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            chunks.append(np.asarray(out, dtype=np.float64))
        return np.vstack(chunks)

    def predict_proba(self, texts: Sequence[str], *, batch_size: int = 16) -> np.ndarray:
        return softmax(self.predict_logits(texts, batch_size=batch_size))

    @staticmethod
    def pending_status_summary() -> dict[str, Any]:
        cfg = load_all_configs().train.models.m3
        return {
            "model_name": cfg.name,
            "pretrained_model_id": cfg.pretrained_model_id,
            "execution_target": cfg.execution_target,
            "status": "pending_colab_t4_gpu_execution",
            "reason": (
                "Local development hardware is CPU-only (Intel i3-5010U, 2 cores, 12 GB RAM). "
                "Per Blueprint v4.0 §7 and configs/train.yaml, M3 fine-tuning targets a "
                "Colab/Kaggle T4 GPU with int8 ONNX export registered in results/manifest.json. "
                "No GPU run has been fabricated."
            ),
            "notebook_path": "notebooks/colab_finetune_m3.ipynb",
        }
