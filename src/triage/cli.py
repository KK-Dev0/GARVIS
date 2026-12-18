"""Cross-platform CLI runner for GARVIS.

GitHub Automated Repository Validation & Intelligence System.
Mirrors Makefile targets on Windows PowerShell and POSIX environments alike.
Unimplemented downstream commands exit cleanly with an explicit phase notice
rather than simulating or faking output.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from triage import APP_FULL_NAME, APP_NAME, APP_TAGLINE, __version__
from triage.config import PROJECT_ROOT, get_cache_env_report, get_settings, load_all_configs
from triage.db.engine import purge_sqlite_database


def _cmd_check_env() -> int:
    settings = get_settings()
    py_exe = Path(sys.executable).resolve()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    disk_summary: dict[str, dict[str, float]] = {}
    for drive_root in [Path("C:/"), Path("D:/")] if sys.platform == "win32" else [Path("/")]:
        if drive_root.exists():
            usage = shutil.disk_usage(drive_root)
            disk_summary[str(drive_root)] = {
                "total_gb": round(usage.total / (1024**3), 2),
                "free_gb": round(usage.free / (1024**3), 4),
            }

    report = {
        "product_name": APP_NAME,
        "product_full_name": APP_FULL_NAME,
        "tagline": APP_TAGLINE,
        "package_version": __version__,
        "python_version": py_ver,
        "python_312_compliant": (sys.version_info.major, sys.version_info.minor) == (3, 12),
        "python_executable": str(py_exe),
        "project_root": str(PROJECT_ROOT),
        "venv_on_same_drive_as_project": (
            py_exe.drive.upper() == PROJECT_ROOT.drive.upper() if sys.platform == "win32" else True
        ),
        "dry_run_default": settings.triage_dry_run,
        "db_path_resolved": str(settings.resolve_path(settings.triage_db_path)),
        "cache_env": get_cache_env_report(),
        "disk_space": disk_summary,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["python_312_compliant"] else 1


def _cmd_validate_configs() -> int:
    configs = load_all_configs()
    summary = {
        "status": "valid",
        "canonical_classes": configs.label_map.classes,
        "canonical_priorities": configs.priority_map.levels,
        "seeds": configs.train.seeds,
        "zero_pickle": configs.train.serialization_policy.zero_pickle,
        "zero_joblib": configs.train.serialization_policy.zero_joblib,
        "embedder_model": configs.train.embedder.model_id,
        "m3_pretrained_model": configs.train.models.m3.pretrained_model_id,
        "max_onnx_size_mb": configs.train.selection_constraints.max_total_onnx_size_mb,
        "max_cpu_p95_latency_ms": configs.train.selection_constraints.max_cpu_p95_latency_ms,
        "allowed_t0_priority_features": len(configs.priority_rules.allowed_t0_features),
        "forbidden_post_creation_features": len(
            configs.priority_rules.forbidden_post_creation_features
        ),
        "completeness_checklist_items": len(configs.priority_rules.completeness_checklist),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_purge_data() -> int:
    settings = get_settings()
    db_path = settings.resolve_path(settings.triage_db_path)
    removed = purge_sqlite_database(db_path)
    payload = {
        "status": "purged",
        "db_path": str(db_path),
        "removed_files": [str(p) for p in removed],
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_unimplemented(command_name: str, target_phase: str) -> int:
    message = (
        f"[NOT IMPLEMENTED YET] Command '{command_name}' is scheduled for {target_phase}. "
        "No placeholder or fabricated behavior is executed."
    )
    print(message, file=sys.stderr)
    return 2


def _cmd_reproduce() -> int:
    from triage.eval.phase3_pipeline import reproduce_frozen_evaluation

    summary = reproduce_frozen_evaluation()
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_train_phase3(*, skip_benchmark: bool = False) -> int:
    from triage.eval.phase3_pipeline import train_and_evaluate_phase3

    summary = train_and_evaluate_phase3(run_cpu_benchmark=not skip_benchmark)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_benchmark_cpu(sample_count: int = 40) -> int:
    from triage.eval.benchmark_cpu import run_cpu_latency_benchmark

    report = run_cpu_latency_benchmark(
        sample_count=sample_count,
        output_path=PROJECT_ROOT / "results" / "cpu_latency_benchmark.json",
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_ingest_m3(model_dir: str) -> int:
    from triage.eval.m3_ingest import ingest_and_evaluate_m3

    report = ingest_and_evaluate_m3(model_dir=Path(model_dir))
    print(json.dumps(report, indent=2))
    return 0


def _cmd_serve(*, host: str | None = None, port: int | None = None) -> int:
    import uvicorn

    from triage.api.app import create_app

    settings = get_settings()
    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=host or settings.triage_host,
        port=port or settings.triage_port,
        log_level=settings.triage_log_level.lower(),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="triage",
        description=f"{APP_NAME} — {APP_FULL_NAME} ({APP_TAGLINE})",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-env", help="Verify Python 3.12 runtime, paths, caches, and disk space.")
    sub.add_parser("validate-configs", help="Validate all blueprint YAML configuration schemas.")
    sub.add_parser("reproduce", help="Verify manifest and reproduce frozen CPU evaluation metrics.")
    train_p = sub.add_parser(
        "train-phase3",
        help="Train M0-M2/M4, calibrate on val_cal, train t=0 priority, evaluate & benchmark CPU.",
    )
    train_p.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Skip single-issue CPU latency benchmark.",
    )
    bench_p = sub.add_parser("benchmark-cpu", help="Run local CPU latency & memory benchmark.")
    bench_p.add_argument("--samples", type=int, default=40, help="Number of issues to benchmark.")
    m3_p = sub.add_parser(
        "ingest-m3",
        help="Verify, register, evaluate, and gate downloaded M3 DistilRoBERTa int8 ONNX bundle.",
    )
    m3_p.add_argument(
        "--model-dir",
        default="models/m3_distilroberta",
        help="Directory containing model_int8.onnx, tokenizer.json, and m3_gpu_provenance.json.",
    )
    serve_p = sub.add_parser("serve", help="Start GARVIS FastAPI + Atelier Tactical Console.")
    serve_p.add_argument("--host", default=None, help="Bind host (default from settings).")
    serve_p.add_argument(
        "--port", type=int, default=None, help="Bind port (default from settings)."
    )
    sub.add_parser("purge-data", help="Purge local SQLite runtime database and WAL/SHM files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check-env":
        return _cmd_check_env()
    if args.command == "validate-configs":
        return _cmd_validate_configs()
    if args.command == "reproduce":
        return _cmd_reproduce()
    if args.command == "train-phase3":
        return _cmd_train_phase3(skip_benchmark=bool(args.skip_benchmark))
    if args.command == "benchmark-cpu":
        return _cmd_benchmark_cpu(sample_count=int(args.samples))
    if args.command == "ingest-m3":
        return _cmd_ingest_m3(str(args.model_dir))
    if args.command == "serve":
        return _cmd_serve(host=args.host, port=args.port)
    if args.command == "purge-data":
        return _cmd_purge_data()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
