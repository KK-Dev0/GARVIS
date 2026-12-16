"""Pre-split exact & semantic near-duplicate removal (BP-11) and runtime search."""

from triage.dedupe.semantic_dedupe import (
    RemovedDuplicateProvenance,
    compute_embeddings_resumable,
    find_near_duplicate_clusters,
    run_presplit_semantic_deduplication,
)

__all__ = [
    "RemovedDuplicateProvenance",
    "compute_embeddings_resumable",
    "find_near_duplicate_clusters",
    "run_presplit_semantic_deduplication",
]
