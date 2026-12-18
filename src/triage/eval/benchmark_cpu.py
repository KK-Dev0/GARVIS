"""Authentic Local CPU Latency, Memory & Artifact Size Benchmark (Blueprint v4.0 §7, §11).

Measures real single-issue (`batch_size=1`) end-to-end CPU inference latency (`p50`, `p95`,
`mean`, `max`), per-stage latency breakdown, process RSS memory, and on-disk model sizes on
the local Intel i3-5010U CPU without simulating or extrapolating any values.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from triage.config import PROJECT_ROOT, load_all_configs
from triage.models.inference import TriageInferenceEngine
from triage.models.serialization import DEFAULT_MANIFEST_PATH
from triage.security.manifest import load_manifest


def get_process_rss_mb() -> float | None:
    """Read authentic current process working-set / RSS memory in MiB without extra packages."""
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
        return None
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss_kb / 1024.0, 2)
    except Exception:
        return None


def _load_sample_issues(sample_count: int = 40) -> list[tuple[str, str]]:
    """Load real representative issues (offline demo + held-out test_repos sample)."""
    issues: list[tuple[str, str]] = []
    demo_path = PROJECT_ROOT / "data/sample/demo_issues.jsonl"
    if demo_path.is_file():
        for line in demo_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            issues.append((str(obj.get("title", "")), str(obj.get("body", ""))))

    # Augment with real held-out test_repos issues if parquet is present
    dedup_path = PROJECT_ROOT / "data/processed/t2_primary_deduped_v2_1.parquet"
    splits_path = PROJECT_ROOT / "data/splits/frozen_splits.json"
    if len(issues) < sample_count and dedup_path.is_file() and splits_path.is_file():
        import pyarrow.parquet as pq

        splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
        test_uids = set(splits_data["splits"]["test_repos"][:500])
        tbl = pq.read_table(
            dedup_path,
            columns=["record_uid", "title_sanitized", "text_raw"],
        )
        uids = tbl["record_uid"].to_pylist()
        titles = tbl["title_sanitized"].to_pylist()
        texts = tbl["text_raw"].to_pylist()
        need = sample_count - len(issues)
        step = max(1, len(test_uids) // max(need, 1))
        found = 0
        for u, t, txt in zip(uids, titles, texts, strict=True):
            if u in test_uids:
                if found % step == 0:
                    issues.append((str(t or ""), str(txt or "")))
                    if len(issues) >= sample_count:
                        break
                found += 1

    return issues[:sample_count]


def _summarize_ms(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
    }


def run_cpu_latency_benchmark(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    base_dir: Path = PROJECT_ROOT,
    sample_count: int = 40,
    warmup: int = 5,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute authentic local CPU latency, memory, and model-footprint benchmark."""
    cfg = load_all_configs().train
    issues = _load_sample_issues(sample_count=sample_count)
    if not issues:
        raise RuntimeError("No benchmark issues available.")

    rss_before_mb = get_process_rss_mb()

    # 1. Measure artifact disk sizes from verified manifest
    manifest = load_manifest(manifest_path)
    artifact_sizes_mb: dict[str, float] = {}
    total_onnx_mb = 0.0
    total_all_mb = 0.0
    for key, entry in sorted(manifest.artifacts.items()):
        mb = round(entry.size_bytes / (1024 * 1024), 4)
        artifact_sizes_mb[key] = mb
        total_all_mb += entry.size_bytes / (1024 * 1024)
        if entry.relative_path.lower().endswith(".onnx"):
            total_onnx_mb += entry.size_bytes / (1024 * 1024)

    # 2. Primary ONNX Engine (M2 or M4)
    t_load0 = time.perf_counter()
    primary_engine = TriageInferenceEngine.from_manifest(
        manifest_path=manifest_path,
        base_dir=base_dir,
        force_fallback=False,
    )
    primary_load_ms = (time.perf_counter() - t_load0) * 1000.0

    for title, body in issues[:warmup]:
        primary_engine.triage_issue(title=title, body=body, include_attribution=False)

    primary_totals: list[float] = []
    primary_clean: list[float] = []
    primary_cls: list[float] = []
    primary_pri: list[float] = []
    for title, body in issues:
        res = primary_engine.triage_issue(title=title, body=body, include_attribution=False)
        primary_totals.append(float(res["latency_ms"]["total"]))
        primary_clean.append(float(res["latency_ms"]["clean_and_sanitize"]))
        primary_cls.append(float(res["latency_ms"]["embed_and_classify"]))
        primary_pri.append(float(res["latency_ms"]["priority_and_checklist"]))

    # Benchmark on-demand occlusion on 5 representative issues
    occ_ms: list[float] = []
    for title, body in issues[:5]:
        t_occ0 = time.perf_counter()
        res_occ = primary_engine.triage_issue(title=title, body=body, include_attribution=True)
        occ_info = res_occ.get("attribution") or {}
        occ_ms.append(float(occ_info.get("elapsed_ms", (time.perf_counter() - t_occ0) * 1000.0)))

    rss_after_primary_mb = get_process_rss_mb()

    # 3. M1 TF-IDF Runtime Fallback Engine
    fallback_engine = TriageInferenceEngine.from_manifest(
        manifest_path=manifest_path,
        base_dir=base_dir,
        force_fallback=True,
    )
    for title, body in issues[:warmup]:
        fallback_engine.triage_issue(title=title, body=body, include_attribution=False)

    fallback_totals: list[float] = []
    for title, body in issues:
        res_fb = fallback_engine.triage_issue(title=title, body=body, include_attribution=False)
        fallback_totals.append(float(res_fb["latency_ms"]["total"]))

    rss_after_fallback_mb = get_process_rss_mb()

    primary_summary = _summarize_ms(primary_totals)
    fallback_summary = _summarize_ms(fallback_totals)
    occ_summary = _summarize_ms(occ_ms)

    max_p95_budget = float(cfg.selection_constraints.max_cpu_p95_latency_ms)
    max_onnx_budget = float(cfg.selection_constraints.max_total_onnx_size_mb)
    max_ram_gb = float(cfg.selection_constraints.max_runtime_ram_gb)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "python_version": platform.python_version(),
            "onnx_threads": cfg.embedder.onnx_threads,
        },
        "benchmark_config": {
            "sample_count": len(issues),
            "warmup_runs": warmup,
            "batch_size": 1,
        },
        "artifact_footprint": {
            "per_artifact_mb": artifact_sizes_mb,
            "total_onnx_size_mb": round(total_onnx_mb, 4),
            "total_all_manifest_artifacts_mb": round(total_all_mb, 4),
            "budget_max_onnx_size_mb": max_onnx_budget,
            "meets_onnx_size_budget": bool(total_onnx_mb <= max_onnx_budget),
        },
        "memory_rss_mb": {
            "before_engine_load_mb": rss_before_mb,
            "after_primary_engine_mb": rss_after_primary_mb,
            "after_fallback_engine_mb": rss_after_fallback_mb,
            "budget_max_ram_gb": max_ram_gb,
            "meets_ram_budget": (
                bool((rss_after_primary_mb / 1024.0) <= max_ram_gb)
                if rss_after_primary_mb is not None
                else None
            ),
        },
        "primary_engine": {
            "active_model": primary_engine.active_model_name,
            "fallback_active": primary_engine.fallback_active,
            "cold_load_ms": round(primary_load_ms, 2),
            "end_to_end": primary_summary,
            "stage_breakdown": {
                "clean_and_sanitize": _summarize_ms(primary_clean),
                "embed_and_classify": _summarize_ms(primary_cls),
                "priority_and_checklist": _summarize_ms(primary_pri),
            },
            "budget_max_p95_ms": max_p95_budget,
            "meets_p95_latency_budget": bool(primary_summary["p95_ms"] <= max_p95_budget),
        },
        "m1_fallback_engine": {
            "active_model": fallback_engine.active_model_name,
            "fallback_active": fallback_engine.fallback_active,
            "end_to_end": fallback_summary,
            "meets_p95_latency_budget": bool(fallback_summary["p95_ms"] <= max_p95_budget),
        },
        "on_demand_occlusion": {
            "sample_count": len(occ_ms),
            "target_cpu_ms": float(cfg.selection_constraints.occlusion_target_cpu_ms),
            "summary": occ_summary,
            "meets_45ms_target": bool(
                occ_summary["p50_ms"] <= float(cfg.selection_constraints.occlusion_target_cpu_ms)
            ),
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
