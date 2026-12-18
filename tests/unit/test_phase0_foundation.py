"""Phase 0 verification tests for environment bootstrap, configs, and foundation invariants."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from triage import CANONICAL_CLASSES, CANONICAL_PRIORITIES
from triage.cli import main as cli_main
from triage.config import (
    PROJECT_ROOT,
    AppSettings,
    LabelMapConfig,
    PriorityRulesConfig,
    load_all_configs,
)

pytestmark = pytest.mark.unit


def test_python_runtime_is_312_on_project_drive() -> None:
    assert (sys.version_info.major, sys.version_info.minor) == (3, 12)
    py_exe = Path(sys.executable).resolve()
    if sys.platform == "win32":
        assert py_exe.drive.upper() == PROJECT_ROOT.drive.upper()
        assert ".venv" in py_exe.parts


def test_all_blueprint_yaml_configs_load_and_validate() -> None:
    configs = load_all_configs()

    # Blueprint Section 5.1 canonical 4-class taxonomy
    assert tuple(configs.label_map.classes) == CANONICAL_CLASSES
    assert configs.label_map.precedence == ["bug", "documentation", "feature", "question"]
    assert set(configs.label_map.mapping.keys()) == set(CANONICAL_CLASSES)

    # Blueprint Section 5.2 canonical priority taxonomy & guardrails
    assert tuple(configs.priority_map.levels) == CANONICAL_PRIORITIES
    assert configs.priority_map.guardrails.security_with_trace_min_level == "P1"
    assert configs.priority_map.guardrails.uncorroborated_keyword_max_level == "P1"

    # Blueprint Section 6 2D split invariants
    splits = configs.data_pipeline.splits
    assert splits.dev_repo_fraction == pytest.approx(0.85)
    assert splits.test_repo_fraction == pytest.approx(0.15)
    assert splits.temporal_cutoff_days == 60
    assert configs.data_pipeline.ingestion.allowed_graphql_typename == "Issue"
    assert configs.data_pipeline.ingestion.train_max_issues_per_repo == 500
    assert configs.data_pipeline.sanitization_limits.max_title_chars == 300
    assert configs.data_pipeline.sanitization_limits.max_body_chars == 20000

    # Blueprint Section 7 modeling, calibration & hardware constraints
    assert len(configs.train.seeds) == 3
    assert configs.train.serialization_policy.zero_pickle is True
    assert configs.train.serialization_policy.zero_joblib is True
    assert configs.train.embedder.model_id == "BAAI/bge-small-en-v1.5"
    assert configs.train.models.m3.pretrained_model_id == "distilroberta-base"
    assert configs.train.models.m3.head_tokens + configs.train.models.m3.tail_tokens == 256
    assert configs.train.calibration.fit_split == "val_cal"
    assert configs.train.calibration.target_accepted_precision == pytest.approx(0.90)
    assert configs.train.selection_constraints.max_total_onnx_size_mb <= 150.0
    assert configs.train.selection_constraints.max_cpu_p95_latency_ms <= 300.0

    # Blueprint Section 7 zero post-creation leakage in priority rules
    overlap = set(configs.priority_rules.allowed_t0_features) & set(
        configs.priority_rules.forbidden_post_creation_features
    )
    assert not overlap
    assert len(configs.priority_rules.completeness_checklist) == 5
    assert configs.priority_rules.duplicate_detection.cosine_threshold == pytest.approx(0.82)
    assert configs.priority_rules.duplicate_detection.top_k == 3


def test_app_settings_defaults_enforce_dry_run() -> None:
    settings = AppSettings(_env_file=None)
    assert settings.triage_dry_run is True
    assert settings.triage_db_path == Path("data/runtime/triage.db")


def test_schema_rejects_invalid_taxonomy_or_future_leakage() -> None:
    with pytest.raises(ValidationError):
        LabelMapConfig.model_validate(
            {
                "classes": ["bug", "feature", "other", "question"],
                "precedence": ["bug", "other", "feature", "question"],
                "mapping": {"bug": ["bug"], "feature": ["feat"], "other": ["o"], "question": ["q"]},
            }
        )

    configs = load_all_configs()
    leaked_rules = configs.priority_rules.model_dump()
    leaked_rules["allowed_t0_features"].append("comment_count")
    with pytest.raises(ValidationError):
        PriorityRulesConfig.model_validate(leaked_rules)


def test_zero_pickle_or_joblib_imports_in_source_tree() -> None:
    src_root = PROJECT_ROOT / "src" / "triage"
    forbidden = {"pickle", "_pickle", "cPickle", "joblib", "dill", "cloudpickle"}
    violations: list[str] = []

    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in forbidden:
                        violations.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in forbidden:
                    violations.append(f"{py_file}: from {node.module} import ...")

    assert not violations, f"Forbidden unsafe serializer imports found: {violations}"


def test_cli_check_env_and_validate_configs(capsys: pytest.CaptureFixture[str]) -> None:
    rc_env = cli_main(["check-env"])
    assert rc_env == 0
    env_payload = json.loads(capsys.readouterr().out)
    assert env_payload["python_312_compliant"] is True
    assert env_payload["dry_run_default"] is True

    rc_cfg = cli_main(["validate-configs"])
    assert rc_cfg == 0
    cfg_payload = json.loads(capsys.readouterr().out)
    assert cfg_payload["status"] == "valid"
    assert cfg_payload["zero_pickle"] is True


def test_python_version_pin_matches_blueprint() -> None:
    pin = (PROJECT_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert pin == "3.12"


def test_cli_unimplemented_downstream_commands_fail_honestly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from triage.cli import _cmd_unimplemented, build_parser

    # Verify the honest not-implemented helper contract remains intact
    rc = _cmd_unimplemented("future-cmd", "Future Scope")
    assert rc == 2
    err = capsys.readouterr().err
    assert "NOT IMPLEMENTED YET" in err

    # Verify all implemented Phase 0-4 CLI subcommands parse cleanly
    parser = build_parser()
    for cmd in ("check-env", "validate-configs", "reproduce", "serve", "ingest-m3", "purge-data"):
        ns = parser.parse_args([cmd])
        assert ns.command == cmd
