"""Centralized configuration, environment settings, and YAML schema validation.

All blueprint YAML files (`data/label_map.yaml`, `data/priority_map.yaml`,
`configs/data.yaml`, `configs/train.yaml`, `configs/priority_rules.yaml`) are
validated through strict Pydantic v2 models so misconfiguration fails fast.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from triage import CANONICAL_CLASSES, CANONICAL_PRIORITIES

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class StrictBaseModel(BaseModel):
    """Base schema rejecting unknown YAML keys to catch typos early."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LabelMapConfig(StrictBaseModel):
    """Schema for `data/label_map.yaml` (Blueprint Section 5.1)."""

    classes: list[str]
    precedence: list[str]
    mapping: dict[str, list[str]]

    @model_validator(mode="after")
    def validate_canonical_taxonomy(self) -> LabelMapConfig:
        expected = list(CANONICAL_CLASSES)
        if self.classes != expected:
            raise ValueError(
                f"classes must equal canonical taxonomy {expected}, got {self.classes}"
            )
        if set(self.precedence) != set(expected) or len(self.precedence) != len(expected):
            raise ValueError("precedence must be a permutation of the 4 canonical classes")
        if set(self.mapping.keys()) != set(expected):
            raise ValueError("mapping keys must match the 4 canonical classes exactly")
        for cls_name, aliases in self.mapping.items():
            if not aliases:
                raise ValueError(f"mapping for class '{cls_name}' must not be empty")
        return self


class PriorityMapGuardrails(StrictBaseModel):
    security_with_trace_min_level: Literal["P0", "P1", "P2", "P3"]
    uncorroborated_keyword_max_level: Literal["P0", "P1", "P2", "P3"]


class PriorityMapConfig(StrictBaseModel):
    """Schema for `data/priority_map.yaml` (Blueprint Section 5.2 + approved CF5 repo scoping)."""

    levels: list[str]
    mapping: dict[str, list[str]]
    repo_scoped_mapping: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    guardrails: PriorityMapGuardrails

    @model_validator(mode="after")
    def validate_levels(self) -> PriorityMapConfig:
        expected = list(CANONICAL_PRIORITIES)
        if self.levels != expected:
            raise ValueError(f"levels must equal {expected}, got {self.levels}")
        if set(self.mapping.keys()) != set(expected):
            raise ValueError("mapping keys must match P0..P3 exactly")

        global_aliases: set[str] = set()
        for lvl, aliases in self.mapping.items():
            for raw_alias in aliases:
                norm = raw_alias.strip().lower()
                if not norm:
                    raise ValueError(f"Empty alias in global priority mapping for {lvl}")
                if norm in global_aliases:
                    raise ValueError(f"Duplicate global priority alias '{norm}'")
                global_aliases.add(norm)

        expected_set = set(expected)
        seen_repos: set[str] = set()
        for repo_slug, repo_levels in self.repo_scoped_mapping.items():
            parts = repo_slug.split("/")
            if len(parts) != 2 or not all(p.strip() for p in parts):
                raise ValueError(
                    f"Invalid repo_scoped_mapping key '{repo_slug}'; expected 'owner/repo'"
                )
            repo_lower = repo_slug.strip().lower()
            if repo_lower in seen_repos:
                raise ValueError(f"Duplicate repo_scoped_mapping entry for '{repo_slug}'")
            seen_repos.add(repo_lower)

            repo_aliases: set[str] = set()
            for lvl, aliases in repo_levels.items():
                if lvl not in expected_set:
                    raise ValueError(
                        f"Invalid priority level '{lvl}' in repo_scoped_mapping['{repo_slug}']"
                    )
                for raw_alias in aliases:
                    norm = raw_alias.strip().lower()
                    if not norm:
                        raise ValueError(
                            f"Empty alias in repo_scoped_mapping['{repo_slug}']['{lvl}']"
                        )
                    if norm in global_aliases:
                        raise ValueError(
                            f"Repo-scoped alias '{norm}' for '{repo_slug}' duplicates global alias"
                        )
                    if norm in repo_aliases:
                        raise ValueError(
                            f"Duplicate repo-scoped alias '{norm}' inside '{repo_slug}'"
                        )
                    repo_aliases.add(norm)
        return self


class IngestionConfig(StrictBaseModel):
    allowed_graphql_typename: Literal["Issue"]
    domains: list[str] = Field(min_length=5)
    min_target_repos: int = Field(ge=1)
    max_target_repos: int = Field(ge=1)
    train_max_issues_per_repo: int = Field(ge=1, le=5000)
    bot_login_patterns: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def check_repo_bounds(self) -> IngestionConfig:
        if self.min_target_repos > self.max_target_repos:
            raise ValueError("min_target_repos cannot exceed max_target_repos")
        return self


class SanitizationLimitsConfig(StrictBaseModel):
    min_word_count: int = Field(ge=1)
    max_title_chars: int = Field(ge=1, le=1000)
    max_body_chars: int = Field(ge=1, le=100000)
    normalize_unicode: Literal["NFKC"]


class CodeCollapseConfig(StrictBaseModel):
    placeholder: str = Field(min_length=1)
    keep_top_error_lines: int = Field(ge=0)
    keep_bottom_error_lines: int = Field(ge=0)


class DeduplicationConfig(StrictBaseModel):
    exact_hash_algorithm: Literal["sha256"]
    near_duplicate_cosine_threshold: float = Field(gt=0.0, lt=1.0)


class SplitFractionsConfig(StrictBaseModel):
    train_repos: float = Field(gt=0.0, lt=1.0)
    val_cal: float = Field(gt=0.0, lt=1.0)
    val_select: float = Field(gt=0.0, lt=1.0)
    test_repos: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def check_sum_to_one(self) -> SplitFractionsConfig:
        total = self.train_repos + self.val_cal + self.val_select + self.test_repos
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"target_overall_fractions must sum to 1.0, got {total}")
        return self


class SplitsConfig(StrictBaseModel):
    random_seed: int
    dev_repo_fraction: float = Field(gt=0.0, lt=1.0)
    test_repo_fraction: float = Field(gt=0.0, lt=1.0)
    temporal_cutoff_days: int = Field(ge=1)
    target_overall_fractions: SplitFractionsConfig

    @model_validator(mode="after")
    def check_dev_test_sum(self) -> SplitsConfig:
        if abs((self.dev_repo_fraction + self.test_repo_fraction) - 1.0) > 1e-6:
            raise ValueError("dev_repo_fraction + test_repo_fraction must equal 1.0")
        if abs(self.test_repo_fraction - self.target_overall_fractions.test_repos) > 1e-6:
            raise ValueError("test_repo_fraction must match target_overall_fractions.test_repos")
        return self


class GoldAuditConfig(StrictBaseModel):
    target_issue_count: int = Field(ge=1)
    blind_reannotation_subset: int = Field(ge=1)
    reannotation_gap_hours: int = Field(ge=1)

    @model_validator(mode="after")
    def check_subset(self) -> GoldAuditConfig:
        if self.blind_reannotation_subset > self.target_issue_count:
            raise ValueError("blind_reannotation_subset cannot exceed target_issue_count")
        return self


class DataPipelineConfig(StrictBaseModel):
    """Schema for `configs/data.yaml`."""

    schema_version: str
    ingestion: IngestionConfig
    sanitization_limits: SanitizationLimitsConfig
    code_collapse: CodeCollapseConfig
    deduplication: DeduplicationConfig
    splits: SplitsConfig
    template_strip_patterns: list[str] = Field(min_length=1)
    gold_audit: GoldAuditConfig


class SerializationPolicyConfig(StrictBaseModel):
    zero_pickle: Literal[True]
    zero_joblib: Literal[True]
    allowed_artifact_extensions: list[str]
    manifest_path: str
    hash_algorithm: Literal["sha256"]

    @field_validator("allowed_artifact_extensions")
    @classmethod
    def forbid_unsafe_extensions(cls, exts: list[str]) -> list[str]:
        forbidden = {".pkl", ".pickle", ".joblib", ".dill"}
        if any(ext.lower() in forbidden for ext in exts):
            raise ValueError("Pickle/joblib artifact extensions are strictly forbidden")
        return exts


class EmbedderConfig(StrictBaseModel):
    model_id: str
    pooling: Literal["cls"]
    l2_normalize: Literal[True]
    quantization: Literal["int8"]
    max_length: int = Field(ge=32, le=512)
    embedding_dim: int = Field(ge=64)
    onnx_threads: int = Field(ge=1, le=16)


class M0Config(StrictBaseModel):
    name: str
    type: Literal["rule_baseline"]


class M1Config(StrictBaseModel):
    name: str
    type: Literal["tfidf_logreg"]
    runtime_fallback: Literal[True]
    word_ngram_range: tuple[int, int]
    char_ngram_range: tuple[int, int]
    max_word_features: int = Field(ge=100)
    max_char_features: int = Field(ge=100)
    class_weight_mode: Literal["inverse_sqrt", "balanced"]


class M2Config(StrictBaseModel):
    name: str
    type: Literal["embedding_logreg"]
    class_weight_mode: Literal["inverse_sqrt", "balanced"]


class M3Config(StrictBaseModel):
    name: str
    type: Literal["transformer_onnx"]
    pretrained_model_id: str
    execution_target: Literal["colab_t4_gpu", "local_gpu"]
    max_length: int = Field(ge=64, le=512)
    head_tokens: int = Field(ge=16)
    tail_tokens: int = Field(ge=16)
    label_smoothing: float = Field(ge=0.0, lt=0.5)
    learning_rate: float = Field(gt=0.0, lt=1.0)
    early_stopping_metric: str
    quantization: Literal["int8"]
    onnx_opset: int = Field(ge=14)

    @model_validator(mode="after")
    def check_head_tail_budget(self) -> M3Config:
        if self.head_tokens + self.tail_tokens != self.max_length:
            raise ValueError("head_tokens + tail_tokens must equal max_length")
        return self


class M4Config(StrictBaseModel):
    name: str
    type: Literal["oof_stacker_logreg"]
    cv_folds: int = Field(ge=2)
    cv_strategy: Literal["GroupKFold"]
    retention_p_value_threshold: float = Field(gt=0.0, lt=0.5)
    paired_bootstrap_samples: int = Field(ge=100)


class ModelsLadderConfig(StrictBaseModel):
    m0: M0Config
    m1: M1Config
    m2: M2Config
    m3: M3Config
    m4: M4Config


class CalibrationConfig(StrictBaseModel):
    method: Literal["temperature_scaling"]
    fit_split: Literal["val_cal"]
    target_accepted_precision: float = Field(gt=0.5, lt=1.0)
    secondary_class_min_probability: float = Field(gt=0.0, lt=1.0)
    non_english_abstention_penalty: float = Field(ge=0.0, lt=0.5)
    ece_bins: int = Field(ge=5, le=50)


class SelectionConstraintsConfig(StrictBaseModel):
    selection_split: Literal["val_select"]
    primary_text_column: Literal["text_stripped"]
    primary_metric: Literal["macro_f1"]
    max_total_onnx_size_mb: float = Field(gt=0.0, le=150.0)
    max_cpu_p95_latency_ms: float = Field(gt=0.0, le=300.0)
    max_runtime_ram_gb: float = Field(gt=0.0, le=1.1)
    occlusion_max_variants: int = Field(ge=1, le=64)
    occlusion_target_cpu_ms: float = Field(gt=0.0)


class TrainConfig(StrictBaseModel):
    """Schema for `configs/train.yaml`."""

    schema_version: str
    seeds: list[int] = Field(min_length=3)
    serialization_policy: SerializationPolicyConfig
    embedder: EmbedderConfig
    models: ModelsLadderConfig
    calibration: CalibrationConfig
    selection_constraints: SelectionConstraintsConfig


class SeverityLexiconConfig(StrictBaseModel):
    critical_terms: list[str] = Field(min_length=1)
    high_terms: list[str] = Field(min_length=1)
    negation_prefixes: list[str] = Field(min_length=1)


class PriorityRulesGuardrails(StrictBaseModel):
    security_with_trace_min_level: Literal["P0", "P1", "P2", "P3"]
    uncorroborated_keyword_max_level: Literal["P0", "P1", "P2", "P3"]
    min_corroboration_signals_for_p0: int = Field(ge=1)
    security_advisory_badge: str = Field(min_length=1)


class DuplicateDetectionConfig(StrictBaseModel):
    cosine_threshold: float = Field(gt=0.0, lt=1.0)
    top_k: int = Field(ge=1, le=10)


class ChecklistItemConfig(StrictBaseModel):
    key: str = Field(min_length=1)
    label: str = Field(min_length=1)


class PriorityRulesConfig(StrictBaseModel):
    """Schema for `configs/priority_rules.yaml`."""

    schema_version: str
    levels: list[str]
    allowed_t0_features: list[str] = Field(min_length=1)
    forbidden_post_creation_features: list[str] = Field(min_length=1)
    severity_lexicon: SeverityLexiconConfig
    security_intent_patterns: list[str] = Field(min_length=1)
    guardrails: PriorityRulesGuardrails
    duplicate_detection: DuplicateDetectionConfig
    completeness_checklist: list[ChecklistItemConfig] = Field(min_length=5, max_length=5)
    dry_run_reply_notice: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_zero_future_leakage_overlap(self) -> PriorityRulesConfig:
        if self.levels != list(CANONICAL_PRIORITIES):
            raise ValueError(f"levels must equal {list(CANONICAL_PRIORITIES)}")
        overlap = set(self.allowed_t0_features) & set(self.forbidden_post_creation_features)
        if overlap:
            raise ValueError(f"Post-creation leakage detected in allowed_t0_features: {overlap}")
        return self


class AppSettings(BaseSettings):
    """Runtime application settings loaded from environment and optional `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    triage_env: Literal["development", "production", "test"] = "development"
    triage_host: str = "127.0.0.1"
    triage_port: int = Field(default=8000, ge=1, le=65535)
    triage_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Non-negotiable safety default: GitHub write actions are disabled.
    triage_dry_run: bool = True

    triage_db_path: Path = Path("data/runtime/triage.db")
    triage_models_dir: Path = Path("models")
    triage_results_dir: Path = Path("results")
    triage_data_dir: Path = Path("data")
    triage_configs_dir: Path = Path("configs")
    triage_cache_dir: Path = Path(".cache")

    github_token: str = ""
    github_webhook_secret: str = ""

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative paths against PROJECT_ROOT deterministically."""
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


class ValidatedConfigs(StrictBaseModel):
    """Aggregate bundle of all validated YAML configuration artifacts."""

    label_map: LabelMapConfig
    priority_map: PriorityMapConfig
    data_pipeline: DataPipelineConfig
    train: TrainConfig
    priority_rules: PriorityRulesConfig


def _load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(payload).__name__}")
    return payload


def load_all_configs(settings: AppSettings | None = None) -> ValidatedConfigs:
    """Load and strictly validate every blueprint YAML file."""
    cfg = settings or get_settings()
    data_dir = cfg.resolve_path(cfg.triage_data_dir)
    configs_dir = cfg.resolve_path(cfg.triage_configs_dir)

    return ValidatedConfigs(
        label_map=LabelMapConfig.model_validate(_load_yaml_file(data_dir / "label_map.yaml")),
        priority_map=PriorityMapConfig.model_validate(
            _load_yaml_file(data_dir / "priority_map.yaml")
        ),
        data_pipeline=DataPipelineConfig.model_validate(_load_yaml_file(configs_dir / "data.yaml")),
        train=TrainConfig.model_validate(_load_yaml_file(configs_dir / "train.yaml")),
        priority_rules=PriorityRulesConfig.model_validate(
            _load_yaml_file(configs_dir / "priority_rules.yaml")
        ),
    )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached runtime settings."""
    return AppSettings()


def get_cache_env_report() -> dict[str, str]:
    """Inspect active cache environment variables for storage-isolation verification."""
    keys = (
        "TEMP",
        "TMP",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "UV_PYTHON_BIN_DIR",
        "UV_TOOL_DIR",
        "UV_TOOL_BIN_DIR",
        "HF_HOME",
        "PLAYWRIGHT_BROWSERS_PATH",
    )
    return {k: os.environ.get(k, "<unset>") for k in keys}
