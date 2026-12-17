"""Post-GPU Phase 2 Finalization Orchestrator (Workstreams 2D -> 3 -> 4 -> 6).

Executes the exact fail-closed dependency chain once external T4 GPU v2 embeddings
(`delta_patch` or `full_regen`) are transferred into `data/processed/gpu_handoff_v2/`:

1. Assemble/verify row-aligned v2 embeddings (`assemble-v2` or full-regen verify + >=0.98 parity).
2. Run star-bounded `cosine > 0.95` semantic deduplication (`t2_primary_deduped_v2.parquet`,
   clusters JSONL, flagged JSONL, report JSON; fail-closed on canonical similarity or conflict).
3. Freeze 2D orthogonal Protocol T1 splits into `data/splits/frozen_splits.json` (+ SHA-256).
4. Regenerate held-out Stage G evaluation slices (`data/processed/eval_slices_v2/`) with
   zero-leakage verification against final frozen `train_repos + val_cal`.
5. Refresh/verify blind Stage F Gold Set (`data/processed/gold_audit_v2/`) strictly from
   `t2_primary_deduped_v2.parquet` so ZERO Gold Set issues are removed by deduplication.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from triage.clean.splits import freeze_orthogonal_splits
from triage.config import PROJECT_ROOT
from triage.dedupe.gpu_handoff import (
    assemble_and_verify_v2_embeddings,
    verify_and_run_local_dedup_from_gpu_embeddings,
)
from triage.eval.gold_set import export_s3_gold_annotation_sheets
from triage.eval.slices import build_linked_duplicate_slice, build_non_english_slice
from triage.features.embedder import BgeSmallOnnxEmbedder
from triage.security.manifest import compute_file_sha256


def run_post_gpu_phase2_finalization(
    *,
    mode: str = "delta_patch",
    base_dir: Path = PROJECT_ROOT,
    seed: int = 42,
    run_local_int8_parity_check: bool = True,
) -> dict[str, Any]:
    """Run complete fail-closed Stage D -> E -> G -> F post-GPU Phase 2 finalization."""
    if mode not in ("delta_patch", "full_regen"):
        raise ValueError(f"mode must be 'delta_patch' or 'full_regen', got {mode!r}")

    proc = base_dir / "data" / "processed"
    v1_gpu = proc / "gpu_handoff"
    v2_gpu = proc / "gpu_handoff_v2"
    v2_cleaned = proc / "t2_primary_cleaned_v2.parquet"
    v2_future = proc / "t2_future_drift_cleaned_v2.parquet"

    embedder = (
        BgeSmallOnnxEmbedder.from_manifest(
            manifest_path=base_dir / "results" / "manifest.json",
            base_dir=base_dir,
        )
        if run_local_int8_parity_check
        else None
    )

    if mode == "delta_patch":
        v2_emb_npy = v2_gpu / "t2_v2_primary_bge_embeddings.npy"
        v2_emb_prov = v2_gpu / "t2_v2_primary_bge_embeddings_provenance.json"
        assembly_info = assemble_and_verify_v2_embeddings(
            v2_primary_parquet=v2_cleaned,
            v1_embed_input_parquet=v1_gpu / "t2_primary_embed_input.parquet",
            v1_embeddings_npy_path=v1_gpu / "t2_primary_bge_embeddings.npy",
            v1_provenance_json_path=v1_gpu / "t2_primary_bge_embeddings_provenance.json",
            delta_embed_input_parquet=v2_gpu / "t2_v2_changed_embed_input.parquet",
            delta_embeddings_npy_path=v2_gpu / "t2_v2_changed_bge_embeddings.npy",
            delta_provenance_json_path=v2_gpu / "t2_v2_changed_bge_embeddings_provenance.json",
            output_v2_embeddings_npy=v2_emb_npy,
            output_v2_provenance_json=v2_emb_prov,
            local_parity_embedder=embedder,
        )
    else:
        v2_emb_npy = v2_gpu / "t2_v2_full_bge_embeddings.npy"
        v2_emb_prov = v2_gpu / "t2_v2_full_bge_embeddings_provenance.json"
        assembly_info = {"mode": "full_regen", "embeddings_npy": str(v2_emb_npy)}

    dedup_pq = proc / "t2_primary_deduped_v2.parquet"
    dedup_clusters = proc / "t2_semantic_dedup_clusters_v2.jsonl"
    dedup_flagged = proc / "t2_semantic_dedup_flagged_v2.jsonl"
    dedup_report_json = proc / "t2_semantic_dedup_report_v2.json"

    dedup_report = verify_and_run_local_dedup_from_gpu_embeddings(
        source_primary_parquet=v2_cleaned,
        future_drift_parquet=v2_future,
        embeddings_npy_path=v2_emb_npy,
        provenance_json_path=v2_emb_prov,
        output_deduped_parquet=dedup_pq,
        output_clusters_jsonl=dedup_clusters,
        output_flagged_jsonl=dedup_flagged,
        output_report_json=dedup_report_json,
        cosine_threshold=0.95,
        run_local_int8_parity_check=(mode == "full_regen" and run_local_int8_parity_check),
        base_dir=base_dir,
    )

    # Workstream 3 (Stage E — BP-05 / BP-12): Freeze 2D orthogonal splits strictly from deduped v2
    frozen_splits_path = base_dir / "data" / "splits" / "frozen_splits.json"
    frozen_payload = freeze_orthogonal_splits(
        deduped_primary_parquet=dedup_pq,
        output_frozen_json=frozen_splits_path,
        clusters_jsonl_path=dedup_clusters,
        allow_write=True,
        seed=seed,
    )
    frozen_sha = compute_file_sha256(frozen_splits_path)
    frozen_manifest_path = base_dir / "data" / "splits" / "frozen_splits_manifest.json"
    frozen_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "frozen_splits_filename": frozen_splits_path.name,
                "frozen_splits_sha256": frozen_sha,
                "payload_sha256": frozen_payload["payload_sha256"],
                "source_parquet_name": dedup_pq.name,
                "source_parquet_sha256": dedup_report["output_deduped_parquet_sha256"],
                "integrity_audit": frozen_payload["integrity_audit"],
                "split_stats": frozen_payload["metadata"]["split_stats"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Workstream 4 (Stage G — BP-15): Regenerate evaluation slices strictly against deduped v2
    slices_v2 = proc / "eval_slices_v2"
    ne_manifest = build_non_english_slice(
        primary_parquet=dedup_pq,
        output_jsonl=slices_v2 / "non_english_eval_slice_v2.jsonl",
        output_manifest_json=slices_v2 / "non_english_eval_manifest_v2.json",
        seed=seed,
    )
    ld_manifest = build_linked_duplicate_slice(
        primary_parquet=dedup_pq,
        output_jsonl=slices_v2 / "linked_duplicate_eval_slice_v2.jsonl",
        output_manifest_json=slices_v2 / "linked_duplicate_eval_manifest_v2.json",
        seed=seed,
    )

    # Workstream 6 (Stage F — BP-13): Refresh blank 150-row Gold Set strictly from deduped v2
    gold_v2_dir = proc / "gold_audit_v2_post_dedup"
    gold_summary = export_s3_gold_annotation_sheets(
        primary_parquet=dedup_pq,
        output_dir=gold_v2_dir,
        seed=seed,
    )

    return {
        "mode": mode,
        "assembly": assembly_info,
        "dedup_summary": dedup_report["dedup_summary"],
        "dedup_parquet_sha256": dedup_report["output_deduped_parquet_sha256"],
        "frozen_splits_path": str(frozen_splits_path),
        "frozen_splits_sha256": frozen_sha,
        "frozen_split_integrity": frozen_payload["integrity_audit"],
        "stage_g_non_english_v2": ne_manifest["leakage_audit"],
        "stage_g_linked_duplicate_v2": ld_manifest["leakage_audit"],
        "stage_f_gold_v2_post_dedup": gold_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m triage.clean.remediation_finalize",
        description="Execute post-GPU Stage D -> E -> G -> F Phase 2 finalization.",
    )
    parser.add_argument(
        "--mode",
        choices=("delta_patch", "full_regen"),
        default="delta_patch",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-parity-check", action="store_true")
    args = parser.parse_args(argv)
    res = run_post_gpu_phase2_finalization(
        mode=args.mode,
        seed=args.seed,
        run_local_int8_parity_check=not args.skip_parity_check,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
