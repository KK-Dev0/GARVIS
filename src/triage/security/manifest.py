"""C5 Safe Artifact Loading & SHA-256 Manifest Verification.

Strictly bans pickle/joblib/arbitrary Python object deserialization and verifies
every `.onnx`, `.safetensors`, and `.json` artifact against `results/manifest.json`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from triage.security.errors import ManifestIntegrityError, UnsafeArtifactFormatError

ALLOWED_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset({".onnx", ".safetensors", ".json"})
FORBIDDEN_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset(
    {".pkl", ".pickle", ".joblib", ".dill", ".pt", ".pth", ".bin", ".ckpt"}
)
_SHA256_HEX_LEN = 64
_CHUNK_SIZE = 65_536


class ArtifactEntry(BaseModel):
    """Single verified file entry inside `results/manifest.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str = Field(min_length=1)
    sha256: str = Field(min_length=_SHA256_HEX_LEN, max_length=_SHA256_HEX_LEN)
    size_bytes: int = Field(ge=0)
    artifact_type: str = Field(min_length=1)

    @field_validator("sha256")
    @classmethod
    def validate_hex(cls, value: str) -> str:
        lower = value.lower()
        if any(ch not in "0123456789abcdef" for ch in lower):
            raise ValueError("sha256 must be a 64-character lowercase hexadecimal string.")
        return lower


class ArtifactManifest(BaseModel):
    """Schema for `results/manifest.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    generated_at: str
    hash_algorithm: Literal["sha256"] = "sha256"
    artifacts: dict[str, ArtifactEntry]


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest using bounded memory chunks."""
    if not path.is_file():
        raise ManifestIntegrityError(f"Artifact file does not exist: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def assert_safe_artifact_path(artifact_path: Path, *, base_dir: Path) -> Path:
    """Reject path traversal outside `base_dir` and ban unsafe/pickle artifact extensions."""
    resolved_base = base_dir.resolve()
    resolved_target = (
        artifact_path.resolve()
        if artifact_path.is_absolute()
        else (resolved_base / artifact_path).resolve()
    )

    if not resolved_target.is_relative_to(resolved_base):
        raise ManifestIntegrityError(
            f"Artifact path '{artifact_path}' escapes allowed base directory '{resolved_base}'."
        )

    suffix = resolved_target.suffix.lower()
    if suffix in FORBIDDEN_ARTIFACT_EXTENSIONS or suffix not in ALLOWED_ARTIFACT_EXTENSIONS:
        raise UnsafeArtifactFormatError(
            f"Artifact '{resolved_target.name}' has disallowed extension '{suffix}'. "
            f"Allowed formats: {sorted(ALLOWED_ARTIFACT_EXTENSIONS)}."
        )

    return resolved_target


def generate_manifest(
    artifact_specs: dict[str, tuple[Path, str]],
    *,
    base_dir: Path,
    output_path: Path | None = None,
) -> ArtifactManifest:
    """Hash safe artifacts and optionally write `results/manifest.json`."""
    resolved_base = base_dir.resolve()
    entries: dict[str, ArtifactEntry] = {}

    for key, (path, artifact_type) in sorted(artifact_specs.items()):
        safe_path = assert_safe_artifact_path(path, base_dir=resolved_base)
        if not safe_path.is_file():
            raise ManifestIntegrityError(f"Cannot hash missing artifact '{key}': {safe_path}")
        rel_posix = safe_path.relative_to(resolved_base).as_posix()
        entries[key] = ArtifactEntry(
            relative_path=rel_posix,
            sha256=compute_file_sha256(safe_path),
            size_bytes=safe_path.stat().st_size,
            artifact_type=artifact_type,
        )

    manifest = ArtifactManifest(
        generated_at=datetime.now(UTC).isoformat(),
        artifacts=entries,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(manifest.model_dump(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return manifest


def load_manifest(manifest_path: Path) -> ArtifactManifest:
    """Load and schema-validate `results/manifest.json`."""
    if not manifest_path.is_file():
        raise ManifestIntegrityError(f"Artifact manifest not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return ArtifactManifest.model_validate(raw)
    except Exception as exc:
        raise ManifestIntegrityError(f"Invalid manifest at {manifest_path}: {exc}") from exc


def verify_single_artifact(
    artifact_key: str,
    *,
    manifest_path: Path,
    base_dir: Path,
) -> Path:
    """Verify a named artifact's extension, path containment, size, and SHA-256 checksum."""
    manifest = load_manifest(manifest_path)
    if artifact_key not in manifest.artifacts:
        raise ManifestIntegrityError(f"Artifact '{artifact_key}' is missing from manifest.")

    entry = manifest.artifacts[artifact_key]
    resolved_path = assert_safe_artifact_path(Path(entry.relative_path), base_dir=base_dir)
    if not resolved_path.is_file():
        raise ManifestIntegrityError(
            f"Manifest artifact '{artifact_key}' missing on disk: {resolved_path}"
        )

    actual_size = resolved_path.stat().st_size
    if actual_size != entry.size_bytes:
        raise ManifestIntegrityError(
            f"Size mismatch for '{artifact_key}': expected {entry.size_bytes}B, got {actual_size}B."
        )

    actual_sha256 = compute_file_sha256(resolved_path)
    if not hmac.compare_digest(actual_sha256, entry.sha256):
        raise ManifestIntegrityError(
            f"SHA-256 mismatch for '{artifact_key}': expected {entry.sha256}, got {actual_sha256}."
        )

    return resolved_path


def verify_manifest(manifest_path: Path, *, base_dir: Path) -> dict[str, Path]:
    """Verify every artifact declared in `manifest_path`; fail closed on any mismatch."""
    manifest = load_manifest(manifest_path)
    verified: dict[str, Path] = {}
    for key in manifest.artifacts:
        verified[key] = verify_single_artifact(
            key,
            manifest_path=manifest_path,
            base_dir=base_dir,
        )
    return verified
