"""S1 Provisional Benchmark (`open-index/open-github-issues`, `data/issues/` only).

Downloads ONLY the approved `data/issues/**/*.parquet` files to `D:`, verifies
file sizes and SHA-256 digests against Hugging Face Git LFS OIDs, filters pull
requests and bot authors, immediately removes all post-creation (`t > 0`)
metadata, cleans text via C1/C6, maps labels STRICTLY via unmodified
`data/label_map.yaml`, and produces an honest dataset-yield audit report.

Does NOT modify `data/label_map.yaml`, invent synonyms, or freeze splits.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from triage import CANONICAL_CLASSES
from triage.config import DataPipelineConfig, LabelMapConfig, load_all_configs
from triage.security.errors import PayloadTooLargeError
from triage.security.manifest import compute_file_sha256
from triage.security.pii import scrub_pii_and_secrets
from triage.security.sanitizer import sanitize_issue_fields

S1_DATASET_ID = "open-index/open-github-issues"
S1_LICENSE = "ODC-By-1.0"
S1_API_BASE = f"https://huggingface.co/api/datasets/{S1_DATASET_ID}"
S1_RESOLVE_BASE = f"https://huggingface.co/datasets/{S1_DATASET_ID}/resolve/main"
S1_ISSUES_PREFIX = "data/issues"

# Columns projected during read; `author` is used strictly for bot filtering then discarded.
S1_READ_COLUMNS: tuple[str, ...] = (
    "number",
    "node_id",
    "is_pull_request",
    "title",
    "body",
    "author",
    "created_at",
    "labels",
)

# Post-creation / forbidden columns that MUST NEVER appear in cleaned output.
FORBIDDEN_POST_CREATION_COLUMNS: frozenset[str] = frozenset(
    {
        "state",
        "state_reason",
        "updated_at",
        "closed_at",
        "assignees",
        "milestone_title",
        "milestone_number",
        "reactions",
        "comment_count",
        "locked",
        "lock_reason",
        "author",
        "author_association",
    }
)

CLEANED_SCHEMA = pa.schema(
    [
        ("repo_full_name", pa.string()),
        ("issue_number", pa.int64()),
        ("node_id", pa.string()),
        ("created_at", pa.timestamp("us")),
        ("canonical_label", pa.string()),
        ("matched_canonical_count", pa.int32()),
        ("matched_canonical_labels_json", pa.string()),
        ("raw_labels_json", pa.string()),
        ("title_sanitized", pa.string()),
        ("body_sanitized", pa.string()),
        ("content_sha256", pa.string()),
        ("pii_redaction_count", pa.int32()),
        ("had_bidi_or_zw", pa.bool_()),
        ("source_dataset", pa.string()),
        ("source_commit_sha", pa.string()),
    ]
)


@dataclass(frozen=True)
class RemoteParquetEntry:
    """Upstream Hugging Face metadata for a single `data/issues/` Parquet file."""

    path: str
    repo_full_name: str
    size_bytes: int
    expected_sha256: str


def _parse_repo_from_parquet_path(rel_path: str) -> str:
    parts = rel_path.strip("/").split("/")
    if len(parts) < 5 or parts[0] != "data" or parts[1] != "issues":
        raise ValueError(f"Unexpected S1 Parquet path format: {rel_path}")
    return f"{parts[2]}/{parts[3]}"


def fetch_s1_remote_manifest(
    *,
    timeout_seconds: float = 30.0,
    client: httpx.Client | None = None,
) -> tuple[str, list[RemoteParquetEntry]]:
    """Fetch upstream dataset commit SHA and exact `data/issues/**/*.parquet` LFS SHA-256 list."""
    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=True,
        headers={"User-Agent": "garvis-s1-audit/0.1.0"},
    )
    try:
        meta_resp = http.get(S1_API_BASE)
        meta_resp.raise_for_status()
        commit_sha = str(meta_resp.json().get("sha", "unknown"))

        tree_resp = http.get(f"{S1_API_BASE}/tree/main/{S1_ISSUES_PREFIX}?recursive=true")
        tree_resp.raise_for_status()
        entries: list[RemoteParquetEntry] = []
        for item in tree_resp.json():
            if item.get("type") != "file":
                continue
            path = str(item.get("path", ""))
            if not path.startswith(f"{S1_ISSUES_PREFIX}/") or not path.endswith(".parquet"):
                continue
            lfs = item.get("lfs") or {}
            oid = str(lfs.get("oid", "")).lower()
            size_bytes = int(lfs.get("size") or item.get("size") or 0)
            if len(oid) != 64:
                raise ValueError(f"Missing 64-hex LFS SHA-256 OID for {path}: {oid!r}")
            entries.append(
                RemoteParquetEntry(
                    path=path,
                    repo_full_name=_parse_repo_from_parquet_path(path),
                    size_bytes=size_bytes,
                    expected_sha256=oid,
                )
            )
        entries.sort(key=lambda e: e.path)
        return commit_sha, entries
    finally:
        if owns_client:
            http.close()


def download_s1_issues_parquet(
    raw_dir: Path,
    *,
    timeout_seconds: float = 120.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Download ONLY `data/issues/**/*.parquet` into `raw_dir` on `D:` and verify LFS SHA-256."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=True,
        headers={"User-Agent": "garvis-s1-audit/0.1.0"},
    )

    try:
        commit_sha, entries = fetch_s1_remote_manifest(client=http)
        downloaded_records: list[dict[str, Any]] = []
        total_bytes = 0

        for entry in entries:
            dest = (raw_dir / entry.path).resolve()
            if not dest.is_relative_to(raw_dir.resolve()):
                raise ValueError(f"Refusing path escape for {entry.path}")
            dest.parent.mkdir(parents=True, exist_ok=True)

            # Reuse already-verified file on disk if exact size & SHA-256 match
            needs_download = True
            if dest.is_file() and dest.stat().st_size == entry.size_bytes:
                existing_sha = compute_file_sha256(dest)
                if hmac.compare_digest(existing_sha, entry.expected_sha256):
                    needs_download = False

            if needs_download:
                tmp_dest = dest.with_suffix(".parquet.part")
                url = f"{S1_RESOLVE_BASE}/{entry.path}"
                hasher = hashlib.sha256()
                bytes_written = 0
                with http.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_dest.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=131_072):
                            fh.write(chunk)
                            hasher.update(chunk)
                            bytes_written += len(chunk)

                actual_sha = hasher.hexdigest()
                if bytes_written != entry.size_bytes:
                    tmp_dest.unlink(missing_ok=True)
                    raise ValueError(
                        f"Byte size mismatch for {entry.path}: "
                        f"expected {entry.size_bytes}, got {bytes_written}"
                    )
                if not hmac.compare_digest(actual_sha, entry.expected_sha256):
                    tmp_dest.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for {entry.path}: "
                        f"expected {entry.expected_sha256}, got {actual_sha}"
                    )
                tmp_dest.replace(dest)
            else:
                actual_sha = entry.expected_sha256

            total_bytes += entry.size_bytes
            downloaded_records.append(
                {
                    "path": entry.path,
                    "repo_full_name": entry.repo_full_name,
                    "size_bytes": entry.size_bytes,
                    "size_mb": round(entry.size_bytes / (1024 * 1024), 2),
                    "sha256": actual_sha,
                    "sha256_verified": True,
                }
            )

        provenance = {
            "dataset_id": S1_DATASET_ID,
            "license": S1_LICENSE,
            "source_url": f"https://huggingface.co/datasets/{S1_DATASET_ID}",
            "commit_sha": commit_sha,
            "downloaded_at_utc": datetime.now(UTC).isoformat(),
            "file_count": len(downloaded_records),
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "files": downloaded_records,
        }
        prov_path = raw_dir / "provenance.json"
        prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        return provenance
    finally:
        if owns_client:
            http.close()


def is_bot_author(author: str | None, bot_patterns: list[str]) -> bool:
    """Return True if GitHub login matches any configured bot pattern."""
    if not author:
        return False
    lower = author.strip().lower()
    return any(pat.lower() in lower for pat in bot_patterns)


def parse_raw_labels(raw_labels: Any) -> list[str]:
    """Parse JSON-encoded or list-typed GitHub labels into normalized strings."""
    if raw_labels is None:
        return []
    if isinstance(raw_labels, list):
        return [str(x).strip() for x in raw_labels if str(x).strip()]
    if isinstance(raw_labels, str):
        text = raw_labels.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            result: list[str] = []
            for item in parsed:
                if isinstance(item, str) and item.strip():
                    result.append(item.strip())
                elif isinstance(item, dict) and item.get("name"):
                    result.append(str(item["name"]).strip())
            return result
    return []


def build_strict_alias_lookup(label_map: LabelMapConfig) -> dict[str, str]:
    """Invert unmodified `data/label_map.yaml` into a lowercase exact-match lookup."""
    lookup: dict[str, str] = {}
    for canonical, aliases in label_map.mapping.items():
        for alias in aliases:
            lookup[alias.strip().lower()] = canonical
    return lookup


def map_labels_strict(
    raw_labels: list[str],
    label_map: LabelMapConfig,
    alias_lookup: dict[str, str] | None = None,
) -> tuple[str | None, list[str]]:
    """Map raw GitHub labels strictly using `data/label_map.yaml` with zero invented synonyms."""
    lookup = alias_lookup if alias_lookup is not None else build_strict_alias_lookup(label_map)
    matched_set: set[str] = set()
    for lbl in raw_labels:
        canonical = lookup.get(lbl.strip().lower())
        if canonical is not None:
            matched_set.add(canonical)

    if not matched_set:
        return None, []

    ordered = [cls for cls in label_map.precedence if cls in matched_set]
    return ordered[0], ordered


_TS_UNIT_DIVISORS: dict[str, float] = {
    "s": 1.0,
    "ms": 1_000.0,
    "us": 1_000_000.0,
    "ns": 1_000_000_000.0,
}


def _extract_utc_datetimes_from_array(col: pa.Array) -> list[datetime | None]:
    """Convert Arrow timestamp or ISO-string arrays to UTC datetimes without requiring tzdata."""
    if pa.types.is_timestamp(col.type):
        divisor = _TS_UNIT_DIVISORS[col.type.unit]
        int_vals = col.cast(pa.int64()).to_pylist()
        return [
            datetime.fromtimestamp(v / divisor, tz=UTC) if v is not None else None for v in int_vals
        ]
    return [_to_utc_datetime(v) for v in col.to_pylist()]


def _batch_to_safe_pydict(batch: pa.RecordBatch) -> dict[str, list[Any]]:
    """Convert an Arrow RecordBatch to Python lists without Windows zoneinfo/tzdata failures."""
    out: dict[str, list[Any]] = {}
    for name in batch.schema.names:
        col = batch.column(name)
        if name == "created_at" or pa.types.is_timestamp(col.type):
            out[name] = _extract_utc_datetimes_from_array(col)
        else:
            out[name] = col.to_pylist()
    return out


def _to_utc_datetime(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.astimezone(UTC) if val.tzinfo is not None else val.replace(tzinfo=UTC)
    if isinstance(val, str) and val.strip():
        try:
            dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
            return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        except ValueError:
            return None
    return None


def _count_words(title: str, body: str) -> int:
    return len(f"{title} {body}".split())


def audit_and_clean_s1(
    raw_dir: Path,
    *,
    cleaned_parquet_path: Path,
    audit_report_path: Path,
    label_map: LabelMapConfig | None = None,
    data_cfg: DataPipelineConfig | None = None,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Verify schemas, strip t>0 metadata, clean via C1/C6, and audit strict 4-class yield.

    Does NOT freeze splits or alter `data/label_map.yaml`.
    """
    if label_map is None or data_cfg is None:
        all_cfg = load_all_configs()
        label_map = label_map or all_cfg.label_map
        data_cfg = data_cfg or all_cfg.data_pipeline

    alias_lookup = build_strict_alias_lookup(label_map)
    bot_patterns = data_cfg.ingestion.bot_login_patterns
    min_words = data_cfg.sanitization_limits.min_word_count
    max_title = data_cfg.sanitization_limits.max_title_chars
    max_body = data_cfg.sanitization_limits.max_body_chars
    temporal_days = data_cfg.splits.temporal_cutoff_days

    prov_path = raw_dir / "provenance.json"
    commit_sha = "unknown"
    if prov_path.is_file():
        prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
        commit_sha = str(prov_data.get("commit_sha", "unknown"))

    parquet_files = sorted((raw_dir / S1_ISSUES_PREFIX).rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found under {raw_dir / S1_ISSUES_PREFIX}")

    schema_signatures: dict[str, list[str]] = defaultdict(list)
    funnel: Counter[str] = Counter()
    overall_classes: Counter[str] = Counter()
    overall_single_label_classes: Counter[str] = Counter()
    unmapped_raw_labels: Counter[str] = Counter()
    per_repo_stats: dict[str, dict[str, Any]] = {}

    seen_hashes_global: set[str] = set()
    exact_dupes_global = 0
    exact_dupes_within_repo = 0

    # Keep lightweight timestamps + repo + class per cleaned row for 60-day temporal audit
    cleaned_timestamps: list[tuple[str, str, datetime]] = []

    cleaned_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(cleaned_parquet_path, CLEANED_SCHEMA, compression="zstd")

    try:
        for pq_path in parquet_files:
            rel_posix = pq_path.relative_to(raw_dir).as_posix()
            repo_name = _parse_repo_from_parquet_path(rel_posix)
            pf = pq.ParquetFile(pq_path)
            arrow_schema = pf.schema_arrow

            sig = ", ".join(f"{f.name}:{f.type}" for f in arrow_schema)
            schema_signatures[sig].append(repo_name)

            missing_cols = [c for c in S1_READ_COLUMNS if c not in arrow_schema.names]
            if missing_cols:
                raise ValueError(f"Parquet {rel_posix} missing required columns: {missing_cols}")

            repo_classes: Counter[str] = Counter()
            repo_single_classes: Counter[str] = Counter()
            repo_funnel: Counter[str] = Counter()
            repo_unmapped_top: Counter[str] = Counter()
            repo_seen_hashes: set[str] = set()
            repo_min_dt: datetime | None = None
            repo_max_dt: datetime | None = None

            out_cols: dict[str, list[Any]] = {name: [] for name in CLEANED_SCHEMA.names}

            def _flush_batch(cols_buf: dict[str, list[Any]] = out_cols) -> None:
                if not cols_buf["repo_full_name"]:
                    return
                table = pa.Table.from_pydict(cols_buf, schema=CLEANED_SCHEMA)
                writer.write_table(table)
                for key in cols_buf:
                    cols_buf[key].clear()

            for batch in pf.iter_batches(batch_size=batch_size, columns=list(S1_READ_COLUMNS)):
                d = _batch_to_safe_pydict(batch)
                n_rows = len(d["number"])
                for idx in range(n_rows):
                    funnel["total_raw_rows"] += 1
                    repo_funnel["total_raw_rows"] += 1

                    if bool(d["is_pull_request"][idx]):
                        funnel["dropped_pull_requests"] += 1
                        repo_funnel["dropped_pull_requests"] += 1
                        continue

                    # Bot check uses `author` ONLY here; `author` is immediately discarded.
                    if is_bot_author(d["author"][idx], bot_patterns):
                        funnel["dropped_bots"] += 1
                        repo_funnel["dropped_bots"] += 1
                        continue

                    funnel["human_issues_total"] += 1
                    repo_funnel["human_issues_total"] += 1

                    raw_title = d["title"][idx]
                    raw_body = d["body"][idx]
                    if not isinstance(raw_title, str) or not isinstance(raw_body, str):
                        funnel["dropped_null_or_empty_body"] += 1
                        repo_funnel["dropped_null_or_empty_body"] += 1
                        continue
                    if not raw_body.strip():
                        funnel["dropped_null_or_empty_body"] += 1
                        repo_funnel["dropped_null_or_empty_body"] += 1
                        continue

                    if _count_words(raw_title, raw_body) < min_words:
                        funnel["dropped_too_short_lt_3_words"] += 1
                        repo_funnel["dropped_too_short_lt_3_words"] += 1
                        continue

                    created_dt = _to_utc_datetime(d["created_at"][idx])
                    if created_dt is None:
                        funnel["dropped_missing_timestamp"] += 1
                        repo_funnel["dropped_missing_timestamp"] += 1
                        continue

                    raw_labels = parse_raw_labels(d["labels"][idx])
                    if not raw_labels:
                        funnel["dropped_unlabeled"] += 1
                        repo_funnel["dropped_unlabeled"] += 1
                        continue

                    canonical_label, matched_list = map_labels_strict(
                        raw_labels, label_map, alias_lookup
                    )
                    if canonical_label is None:
                        funnel["dropped_unmapped_labels"] += 1
                        repo_funnel["dropped_unmapped_labels"] += 1
                        for raw_lbl in raw_labels:
                            norm_lbl = raw_lbl.strip().lower()
                            unmapped_raw_labels[norm_lbl] += 1
                            repo_unmapped_top[norm_lbl] += 1
                        continue

                    try:
                        title_c1, body_c1 = sanitize_issue_fields(
                            raw_title,
                            raw_body,
                            max_title_chars=max_title,
                            max_body_chars=max_body,
                        )
                    except PayloadTooLargeError:
                        funnel["dropped_oversized_c1_limits"] += 1
                        repo_funnel["dropped_oversized_c1_limits"] += 1
                        continue

                    title_c6 = scrub_pii_and_secrets(title_c1.text)
                    body_c6 = scrub_pii_and_secrets(body_c1.text)
                    pii_count = title_c6.total_redactions + body_c6.total_redactions
                    had_bidi_zw = (
                        title_c1.had_bidi_chars
                        or body_c1.had_bidi_chars
                        or title_c1.had_zero_width_chars
                        or body_c1.had_zero_width_chars
                        or title_c1.had_null_bytes
                        or body_c1.had_null_bytes
                    )
                    content_sha = hashlib.sha256(
                        f"{title_c6.text}\n{body_c6.text}".encode()
                    ).hexdigest()

                    if content_sha in repo_seen_hashes:
                        exact_dupes_within_repo += 1
                    else:
                        repo_seen_hashes.add(content_sha)

                    if content_sha in seen_hashes_global:
                        exact_dupes_global += 1
                    else:
                        seen_hashes_global.add(content_sha)

                    funnel["cleaned_mapped_issues"] += 1
                    repo_funnel["cleaned_mapped_issues"] += 1
                    if len(matched_list) > 1:
                        funnel["multi_canonical_precedence_resolved"] += 1
                        repo_funnel["multi_canonical_precedence_resolved"] += 1
                    else:
                        overall_single_label_classes[canonical_label] += 1
                        repo_single_classes[canonical_label] += 1

                    overall_classes[canonical_label] += 1
                    repo_classes[canonical_label] += 1
                    if pii_count > 0:
                        funnel["issues_with_pii_redacted"] += 1
                    if had_bidi_zw:
                        funnel["issues_with_bidi_or_zw_stripped"] += 1

                    if repo_min_dt is None or created_dt < repo_min_dt:
                        repo_min_dt = created_dt
                    if repo_max_dt is None or created_dt > repo_max_dt:
                        repo_max_dt = created_dt

                    cleaned_timestamps.append((repo_name, canonical_label, created_dt))

                    out_cols["repo_full_name"].append(repo_name)
                    out_cols["issue_number"].append(int(d["number"][idx]))
                    out_cols["node_id"].append(str(d["node_id"][idx] or ""))
                    out_cols["created_at"].append(created_dt.replace(tzinfo=None))
                    out_cols["canonical_label"].append(canonical_label)
                    out_cols["matched_canonical_count"].append(len(matched_list))
                    out_cols["matched_canonical_labels_json"].append(json.dumps(matched_list))
                    out_cols["raw_labels_json"].append(json.dumps(raw_labels))
                    out_cols["title_sanitized"].append(title_c6.text)
                    out_cols["body_sanitized"].append(body_c6.text)
                    out_cols["content_sha256"].append(content_sha)
                    out_cols["pii_redaction_count"].append(pii_count)
                    out_cols["had_bidi_or_zw"].append(had_bidi_zw)
                    out_cols["source_dataset"].append(S1_DATASET_ID)
                    out_cols["source_commit_sha"].append(commit_sha)

                    if len(out_cols["repo_full_name"]) >= 2048:
                        _flush_batch()

            _flush_batch()

            per_repo_stats[repo_name] = {
                "funnel": dict(repo_funnel),
                "class_counts": {c: int(repo_classes.get(c, 0)) for c in CANONICAL_CLASSES},
                "single_canonical_class_counts": {
                    c: int(repo_single_classes.get(c, 0)) for c in CANONICAL_CLASSES
                },
                "min_created_at": repo_min_dt.isoformat() if repo_min_dt else None,
                "max_created_at": repo_max_dt.isoformat() if repo_max_dt else None,
                "top_unmapped_labels": repo_unmapped_top.most_common(8),
            }
    finally:
        writer.close()

    # Verify zero forbidden t>0 columns exist in output Parquet schema
    written_schema = pq.read_schema(cleaned_parquet_path)
    leaked_cols = set(written_schema.names) & FORBIDDEN_POST_CREATION_COLUMNS
    if leaked_cols:
        raise AssertionError(f"Post-creation columns leaked into cleaned Parquet: {leaked_cols}")

    # Compute 60-day temporal-window coverage relative to global max(created_at)
    global_min_dt = min((dt for _, _, dt in cleaned_timestamps), default=None)
    global_max_dt = max((dt for _, _, dt in cleaned_timestamps), default=None)
    t_split = (global_max_dt - timedelta(days=temporal_days)) if global_max_dt else None

    temporal_window_classes: Counter[str] = Counter()
    temporal_window_by_repo: dict[str, Counter[str]] = defaultdict(Counter)
    if t_split is not None:
        for r_name, cls_name, dt in cleaned_timestamps:
            if dt >= t_split:
                temporal_window_classes[cls_name] += 1
                temporal_window_by_repo[r_name][cls_name] += 1

    # Assess repo-level class coverage for unseen-repo holdout feasibility
    repos_with_class = {
        c: sum(1 for st in per_repo_stats.values() if st["class_counts"][c] > 0)
        for c in CANONICAL_CLASSES
    }
    repos_with_ge_20_class = {
        c: sum(1 for st in per_repo_stats.values() if st["class_counts"][c] >= 20)
        for c in CANONICAL_CLASSES
    }
    repos_with_all_4 = [
        r
        for r, st in per_repo_stats.items()
        if all(st["class_counts"][c] > 0 for c in CANONICAL_CLASSES)
    ]

    total_cleaned = int(funnel["cleaned_mapped_issues"])
    class_distribution = {
        c: {
            "count": int(overall_classes.get(c, 0)),
            "pct": round(100.0 * overall_classes.get(c, 0) / total_cleaned, 2)
            if total_cleaned
            else 0.0,
            "single_canonical_only_count": int(overall_single_label_classes.get(c, 0)),
        }
        for c in CANONICAL_CLASSES
    }

    report = {
        "source_dataset": S1_DATASET_ID,
        "license": S1_LICENSE,
        "commit_sha": commit_sha,
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "cleaned_parquet_path": str(cleaned_parquet_path),
        "cleaned_parquet_bytes": cleaned_parquet_path.stat().st_size,
        "cleaned_schema_columns": list(written_schema.names),
        "forbidden_post_creation_columns_present": sorted(leaked_cols),
        "raw_schema_consistent_across_all_files": len(schema_signatures) == 1,
        "raw_schema_variants": [
            {"schema": sig, "repos": repos} for sig, repos in schema_signatures.items()
        ],
        "repository_count": len(per_repo_stats),
        "blueprint_s2_target_repo_range": [
            data_cfg.ingestion.min_target_repos,
            data_cfg.ingestion.max_target_repos,
        ],
        "meets_35_to_50_repo_target": False,
        "funnel": dict(funnel),
        "exact_duplicates": {
            "within_repo_exact_sha256_dupes": exact_dupes_within_repo,
            "global_exact_sha256_dupes": exact_dupes_global,
            "cross_repo_exact_sha256_dupes": max(0, exact_dupes_global - exact_dupes_within_repo),
        },
        "overall_class_distribution": class_distribution,
        "temporal_coverage": {
            "global_min_created_at": global_min_dt.isoformat() if global_min_dt else None,
            "global_max_created_at": global_max_dt.isoformat() if global_max_dt else None,
            "t_split_60d_cutoff": t_split.isoformat() if t_split else None,
            "issues_in_last_60d": sum(temporal_window_classes.values()),
            "last_60d_class_counts": {
                c: int(temporal_window_classes.get(c, 0)) for c in CANONICAL_CLASSES
            },
            "last_60d_by_repo": {
                r: {c: int(cnt.get(c, 0)) for c in CANONICAL_CLASSES}
                for r, cnt in sorted(temporal_window_by_repo.items())
            },
        },
        "repo_holdout_feasibility": {
            "repos_with_gt_0_per_class": repos_with_class,
            "repos_with_ge_20_per_class": repos_with_ge_20_class,
            "repos_containing_all_4_classes": sorted(repos_with_all_4),
            "count_repos_containing_all_4_classes": len(repos_with_all_4),
        },
        "top_30_unmapped_raw_labels": unmapped_raw_labels.most_common(30),
        "per_repository": per_repo_stats,
    }

    audit_report_path.parent.mkdir(parents=True, exist_ok=True)
    audit_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
