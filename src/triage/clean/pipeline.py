"""Stage C (BP-10) non-destructive Scenario T2 corpus cleaning pipeline.

Reads raw S1 Parquet files (`13` admitted Scenario T2 repos) and raw S2 GraphQL JSONL files
(`24` admitted Scenario T2 repos), applies Stage A locked hygiene policies + Stage C BP-10
cleaning/structural-feature extraction + exact SHA-256 deduplication, and writes strictly
separated Protocol T1 primary and future-drift Parquet outputs on `D:` alongside a full
drop-counted funnel audit JSON.

NEVER mutates raw S1/S2 files, `data/label_map.yaml`, `data/priority_map.yaml`, or
`data/processed/s1_cleaned.parquet`, and NEVER creates or freezes `data/splits/frozen_splits.json`.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from triage import CANONICAL_CLASSES
from triage.clean.text_features import clean_issue_record
from triage.collect.graphql_collector import (
    PROTOCOL_T1_END_PRIMARY_UTC,
    PROTOCOL_T1_SPLIT_PRIMARY_UTC,
    classify_protocol_t1_partition,
)
from triage.collect.hygiene import (
    SCENARIO_T2_S1_REPOS,
    SCENARIO_T2_S2_REPOS,
    TRAIN_ONLY_REPOS,
    S2HygienePolicy,
    apply_repo_label_policy,
    detect_automated_bot_body,
    detect_automated_tracker_issue,
    get_quarantine_reason,
)
from triage.collect.s1_open_github import (
    FORBIDDEN_POST_CREATION_COLUMNS,
    S1_ISSUES_PREFIX,
    S1_READ_COLUMNS,
    _batch_to_safe_pydict,
    _parse_repo_from_parquet_path,
    _to_utc_datetime,
    build_strict_alias_lookup,
    is_bot_author,
    map_labels_strict,
    parse_raw_labels,
)
from triage.config import DataPipelineConfig, LabelMapConfig, load_all_configs
from triage.security.manifest import compute_file_sha256

CLEANED_CORPUS_SCHEMA = pa.schema(
    [
        ("record_uid", pa.string()),
        ("source_corpus", pa.string()),
        ("repo_full_name", pa.string()),
        ("issue_number", pa.int64()),
        ("node_id", pa.string()),
        ("created_at", pa.timestamp("us")),
        ("created_at_utc", pa.string()),
        ("protocol_t1_partition", pa.string()),
        ("split_role_constraint", pa.string()),
        ("canonical_label", pa.string()),
        ("matched_canonical_count", pa.int32()),
        ("raw_labels_json", pa.string()),
        ("title_sanitized", pa.string()),
        ("title_stripped", pa.string()),
        ("text_raw", pa.string()),
        ("text_stripped", pa.string()),
        ("content_sha256", pa.string()),
        ("has_traceback", pa.bool_()),
        ("has_code_block", pa.bool_()),
        ("log_line_count", pa.int32()),
        ("char_len", pa.int32()),
        ("lang_code", pa.string()),
        ("pii_redaction_count", pa.int32()),
        ("had_bidi_or_zw", pa.bool_()),
        ("title_prefix_stripped", pa.bool_()),
        ("body_headers_stripped_count", pa.int32()),
        ("bpo_blocks_stripped_count", pa.int32()),
        ("swift_jira_blocks_stripped_count", pa.int32()),
        ("html_comments_stripped_count", pa.int32()),
        ("body_empty_after_migration_strip", pa.bool_()),
    ]
)

# Compile-time / import-time safety invariant: zero post-creation (t > 0) columns in cleaned schema
_SCHEMA_LEAK = set(CLEANED_CORPUS_SCHEMA.names) & set(FORBIDDEN_POST_CREATION_COLUMNS)
if _SCHEMA_LEAK:
    raise RuntimeError(f"Forbidden post-creation columns in CLEANED_CORPUS_SCHEMA: {_SCHEMA_LEAK}")


def _new_column_buffer() -> dict[str, list[Any]]:
    return {name: [] for name in CLEANED_CORPUS_SCHEMA.names}


def _flush_buffer(writer: pq.ParquetWriter, buf: dict[str, list[Any]]) -> None:
    if not buf["record_uid"]:
        return
    table = pa.Table.from_pydict(buf, schema=CLEANED_CORPUS_SCHEMA)
    writer.write_table(table)
    for vals in buf.values():
        vals.clear()


def _append_record(
    buf: dict[str, list[Any]],
    *,
    source_corpus: str,
    repo_full_name: str,
    issue_number: int,
    node_id: str,
    created_at: datetime,
    partition: str,
    split_role_constraint: str,
    canonical_label: str,
    matched_count: int,
    raw_labels: list[str],
    cleaned: Any,
) -> None:
    uid = f"{repo_full_name}#{issue_number}:{node_id}"
    buf["record_uid"].append(uid)
    buf["source_corpus"].append(source_corpus)
    buf["repo_full_name"].append(repo_full_name)
    buf["issue_number"].append(int(issue_number))
    buf["node_id"].append(str(node_id))
    dt_utc = created_at.astimezone(UTC) if created_at.tzinfo else created_at.replace(tzinfo=UTC)
    buf["created_at"].append(dt_utc.replace(tzinfo=None))
    buf["created_at_utc"].append(dt_utc.isoformat())
    buf["protocol_t1_partition"].append(partition)
    buf["split_role_constraint"].append(split_role_constraint)
    buf["canonical_label"].append(canonical_label)
    buf["matched_canonical_count"].append(int(matched_count))
    buf["raw_labels_json"].append(json.dumps(raw_labels, ensure_ascii=False))
    buf["title_sanitized"].append(cleaned.title_sanitized)
    buf["title_stripped"].append(cleaned.title_stripped)
    buf["text_raw"].append(cleaned.text_raw)
    buf["text_stripped"].append(cleaned.text_stripped)
    buf["content_sha256"].append(cleaned.content_sha256)
    buf["has_traceback"].append(bool(cleaned.features.has_traceback))
    buf["has_code_block"].append(bool(cleaned.features.has_code_block))
    buf["log_line_count"].append(int(cleaned.features.log_line_count))
    buf["char_len"].append(int(cleaned.features.char_len))
    buf["lang_code"].append(str(cleaned.features.lang_code))
    buf["pii_redaction_count"].append(int(cleaned.pii_redaction_count))
    buf["had_bidi_or_zw"].append(bool(cleaned.had_bidi_or_zw))
    buf["title_prefix_stripped"].append(bool(cleaned.title_prefix_rules))
    buf["body_headers_stripped_count"].append(int(cleaned.body_headers_stripped_count))
    buf["bpo_blocks_stripped_count"].append(int(cleaned.bpo_blocks_stripped_count))
    buf["swift_jira_blocks_stripped_count"].append(int(cleaned.swift_jira_blocks_stripped_count))
    buf["html_comments_stripped_count"].append(int(cleaned.html_comments_stripped_count))
    buf["body_empty_after_migration_strip"].append(bool(cleaned.body_empty_after_migration_strip))


def run_t2_cleaning_pipeline(
    *,
    s1_raw_dir: Path,
    s2_raw_dir: Path,
    primary_output_parquet: Path,
    future_output_parquet: Path,
    report_json_path: Path,
    s1_repos: frozenset[str] = SCENARIO_T2_S1_REPOS,
    s2_repos: frozenset[str] = SCENARIO_T2_S2_REPOS,
    train_only_repos: frozenset[str] = TRAIN_ONLY_REPOS,
    policy: S2HygienePolicy | None = None,
    label_map: LabelMapConfig | None = None,
    data_cfg: DataPipelineConfig | None = None,
    batch_flush_size: int = 4096,
) -> dict[str, Any]:
    """Execute full BP-10 cleaning + exact SHA-256 dedup on the locked 37-repo T2 roster.

    Strictly separates Protocol T1 Primary (`<= 2026-06-03T23:59:59Z`) from post-horizon
    Future-Drift (`> 2026-06-03T23:59:59Z`). Does NOT freeze splits or mutate raw files.
    """
    all_cfg = load_all_configs()
    lmap = label_map or all_cfg.label_map
    dcfg = data_cfg or all_cfg.data_pipeline
    pol = policy or S2HygienePolicy()
    alias_lookup = build_strict_alias_lookup(lmap)
    bot_patterns = dcfg.ingestion.bot_login_patterns

    primary_output_parquet.parent.mkdir(parents=True, exist_ok=True)
    future_output_parquet.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.parent.mkdir(parents=True, exist_ok=True)

    primary_writer = pq.ParquetWriter(
        primary_output_parquet, CLEANED_CORPUS_SCHEMA, compression="zstd"
    )
    future_writer = pq.ParquetWriter(
        future_output_parquet, CLEANED_CORPUS_SCHEMA, compression="zstd"
    )
    prim_buf = _new_column_buffer()
    fut_buf = _new_column_buffer()

    funnel: Counter[str] = Counter()
    primary_classes: Counter[str] = Counter()
    primary_60d_classes: Counter[str] = Counter()
    future_classes: Counter[str] = Counter()
    lang_counts_primary: Counter[str] = Counter()
    structural_summary: Counter[str] = Counter()
    per_repo: dict[str, dict[str, Any]] = {}

    seen_sha_primary_global: set[str] = set()
    seen_sha_future_global: set[str] = set()

    def _process_single(
        *,
        source_corpus: str,
        repo_name: str,
        issue_number: int,
        node_id: str,
        created_dt: datetime | None,
        raw_title: Any,
        raw_body: Any,
        raw_labels: list[str],
        repo_funnel: Counter[str],
        repo_prim_classes: Counter[str],
        repo_60d_classes: Counter[str],
        repo_fut_classes: Counter[str],
        repo_seen_sha_prim: set[str],
    ) -> None:
        if created_dt is None:
            funnel["dropped_missing_timestamp"] += 1
            repo_funnel["dropped_missing_timestamp"] += 1
            return

        partition = classify_protocol_t1_partition(
            created_dt,
            t_split_primary_utc=PROTOCOL_T1_SPLIT_PRIMARY_UTC,
            t_end_primary_utc=PROTOCOL_T1_END_PRIMARY_UTC,
        )
        is_future = partition == "future_drift_post_horizon"
        is_60d = partition == "primary_temporal_window"

        if not raw_labels:
            funnel["dropped_unlabeled"] += 1
            repo_funnel["dropped_unlabeled"] += 1
            return

        # Apply Stage A repo-scoped label exclusions non-destructively (global YAML untouched)
        lbl_pol = apply_repo_label_policy(
            repo_name, raw_labels, repo_excluded_raw_labels=pol.repo_excluded_raw_labels
        )
        if lbl_pol.excluded_labels_hit:
            funnel["repo_policy_excluded_label_hits"] += len(lbl_pol.excluded_labels_hit)
            repo_funnel["repo_policy_excluded_label_hits"] += len(lbl_pol.excluded_labels_hit)

        canonical_label, matched_list = map_labels_strict(
            list(lbl_pol.filtered_labels), lmap, alias_lookup
        )
        if canonical_label is None:
            if lbl_pol.excluded_labels_hit:
                funnel["dropped_by_repo_label_policy"] += 1
                repo_funnel["dropped_by_repo_label_policy"] += 1
            else:
                funnel["dropped_unmapped_labels"] += 1
                repo_funnel["dropped_unmapped_labels"] += 1
            return

        cleaned, drop_reason = clean_issue_record(
            raw_title,
            raw_body,
            data_cfg=dcfg,
            form_prefix_rules=pol.form_prefix_rules,
            drop_blank_title_after_prefix_strip=True,
        )
        if drop_reason is not None or cleaned is None:
            reason_key = drop_reason or "dropped_unknown"
            funnel[reason_key] += 1
            repo_funnel[reason_key] += 1
            return

        # Apply Stage A title tracker & Stage C body-bot exclusions
        if pol.exclude_automated_trackers:
            trk = detect_automated_tracker_issue(cleaned.title_sanitized, rules=pol.tracker_rules)
            if trk.is_automated_tracker:
                funnel["dropped_automated_ci_release_tracker"] += 1
                repo_funnel["dropped_automated_ci_release_tracker"] += 1
                return
        if pol.exclude_automated_body_bots:
            bot_body = detect_automated_bot_body(cleaned.body_sanitized, rules=pol.body_bot_rules)
            if bot_body.is_automated_tracker:
                funnel["dropped_automated_mergebot_notice"] += 1
                repo_funnel["dropped_automated_mergebot_notice"] += 1
                return

        role_constraint = "train_only" if repo_name in train_only_repos else "any"

        if is_future:
            if cleaned.content_sha256 in seen_sha_future_global:
                funnel["dropped_exact_duplicate_future"] += 1
                repo_funnel["dropped_exact_duplicate_future"] += 1
                return
            seen_sha_future_global.add(cleaned.content_sha256)
            funnel["retained_future_drift"] += 1
            repo_funnel["retained_future_drift"] += 1
            future_classes[canonical_label] += 1
            repo_fut_classes[canonical_label] += 1
            _append_record(
                fut_buf,
                source_corpus=source_corpus,
                repo_full_name=repo_name,
                issue_number=issue_number,
                node_id=node_id,
                created_at=created_dt,
                partition=partition,
                split_role_constraint=role_constraint,
                canonical_label=canonical_label,
                matched_count=len(matched_list),
                raw_labels=raw_labels,
                cleaned=cleaned,
            )
            if len(fut_buf["record_uid"]) >= batch_flush_size:
                _flush_buffer(future_writer, fut_buf)
            return

        # Primary exact SHA-256 deduplication (strictly before splitting)
        if cleaned.content_sha256 in repo_seen_sha_prim:
            funnel["dropped_exact_duplicate_primary_within_repo"] += 1
            repo_funnel["dropped_exact_duplicate_primary_within_repo"] += 1
            return
        if cleaned.content_sha256 in seen_sha_primary_global:
            funnel["dropped_exact_duplicate_primary_cross_repo"] += 1
            repo_funnel["dropped_exact_duplicate_primary_cross_repo"] += 1
            return

        repo_seen_sha_prim.add(cleaned.content_sha256)
        seen_sha_primary_global.add(cleaned.content_sha256)

        funnel["retained_primary_exact_unique"] += 1
        repo_funnel["retained_primary_exact_unique"] += 1
        primary_classes[canonical_label] += 1
        repo_prim_classes[canonical_label] += 1
        if is_60d:
            primary_60d_classes[canonical_label] += 1
            repo_60d_classes[canonical_label] += 1

        lang_counts_primary[cleaned.features.lang_code] += 1
        if cleaned.features.has_traceback:
            structural_summary["has_traceback"] += 1
        if cleaned.features.has_code_block:
            structural_summary["has_code_block"] += 1
        if cleaned.pii_redaction_count > 0:
            structural_summary["issues_with_pii_redactions"] += 1
        if cleaned.had_bidi_or_zw:
            structural_summary["issues_with_bidi_or_zw"] += 1
        if cleaned.title_prefix_rules:
            structural_summary["issues_with_title_prefix_stripped"] += 1
        if cleaned.body_headers_stripped_count > 0:
            structural_summary["issues_with_body_headers_stripped"] += 1
        if cleaned.bpo_blocks_stripped_count > 0:
            structural_summary["issues_with_bpo_metadata_stripped"] += 1
        if cleaned.swift_jira_blocks_stripped_count > 0:
            structural_summary["issues_with_swift_jira_metadata_stripped"] += 1
        if cleaned.html_comments_stripped_count > 0:
            structural_summary["issues_with_html_comments_stripped"] += 1
        if cleaned.body_empty_after_migration_strip:
            structural_summary["issues_title_only_after_migration_strip"] += 1

        _append_record(
            prim_buf,
            source_corpus=source_corpus,
            repo_full_name=repo_name,
            issue_number=issue_number,
            node_id=node_id,
            created_at=created_dt,
            partition=partition,
            split_role_constraint=role_constraint,
            canonical_label=canonical_label,
            matched_count=len(matched_list),
            raw_labels=raw_labels,
            cleaned=cleaned,
        )
        if len(prim_buf["record_uid"]) >= batch_flush_size:
            _flush_buffer(primary_writer, prim_buf)

    try:
        # 1. Process admitted S1 Scenario T2 repositories (`13` repos)
        s1_files = sorted((s1_raw_dir / S1_ISSUES_PREFIX).rglob("*.parquet"))
        for pq_path in s1_files:
            repo_name = _parse_repo_from_parquet_path(pq_path.relative_to(s1_raw_dir).as_posix())
            if repo_name not in s1_repos:
                continue
            repo_funnel: Counter[str] = Counter()
            repo_prim: Counter[str] = Counter()
            repo_60d: Counter[str] = Counter()
            repo_fut: Counter[str] = Counter()
            repo_seen_sha: set[str] = set()

            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=4096, columns=list(S1_READ_COLUMNS)):
                d = _batch_to_safe_pydict(batch)
                for idx in range(len(d["number"])):
                    funnel["total_raw_rows_scanned"] += 1
                    repo_funnel["total_raw_rows_scanned"] += 1
                    if bool(d["is_pull_request"][idx]):
                        funnel["dropped_pull_requests"] += 1
                        repo_funnel["dropped_pull_requests"] += 1
                        continue
                    if is_bot_author(d["author"][idx], bot_patterns):
                        funnel["dropped_bots"] += 1
                        repo_funnel["dropped_bots"] += 1
                        continue
                    _process_single(
                        source_corpus="s1_open_github_issues",
                        repo_name=repo_name,
                        issue_number=int(d["number"][idx]),
                        node_id=str(d["node_id"][idx] or ""),
                        created_dt=_to_utc_datetime(d["created_at"][idx]),
                        raw_title=d["title"][idx],
                        raw_body=d["body"][idx],
                        raw_labels=parse_raw_labels(d["labels"][idx]),
                        repo_funnel=repo_funnel,
                        repo_prim_classes=repo_prim,
                        repo_60d_classes=repo_60d,
                        repo_fut_classes=repo_fut,
                        repo_seen_sha_prim=repo_seen_sha,
                    )
            per_repo[repo_name] = {
                "source_corpus": "s1_open_github_issues",
                "split_role_constraint": "train_only" if repo_name in train_only_repos else "any",
                "funnel": dict(repo_funnel),
                "primary_classes": {c: repo_prim[c] for c in CANONICAL_CLASSES},
                "primary_60d_classes": {c: repo_60d[c] for c in CANONICAL_CLASSES},
                "future_classes": {c: repo_fut[c] for c in CANONICAL_CLASSES},
            }

        # 2. Process admitted S2 Scenario T2 repositories (`24` repos)
        for repo_name in sorted(s2_repos):
            if (
                get_quarantine_reason(repo_name, quarantined_repos=pol.quarantined_repos)
                is not None
            ):
                continue
            owner, repo = repo_name.split("/", 1)
            jsonl_path = s2_raw_dir / f"{owner}__{repo}.jsonl"
            if not jsonl_path.is_file():
                raise FileNotFoundError(f"Missing raw S2 JSONL for admitted T2 repo: {jsonl_path}")

            repo_funnel = Counter()
            repo_prim = Counter()
            repo_60d = Counter()
            repo_fut = Counter()
            repo_seen_sha = set()

            # S2 GraphQL JSONLs are written CREATED_AT DESC; reverse-iterating preserves
            # the earliest chronological issue as the canonical record during exact dedup.
            # Use newline="\n" (NOT str.splitlines()) so embedded U+2028/U+2029 inside
            # JSON strings never split a valid JSONL record across lines.
            with jsonl_path.open("r", encoding="utf-8", newline="\n") as fh:
                raw_lines = fh.readlines()
            for line in reversed(raw_lines):
                stripped = line.strip()
                if not stripped:
                    continue
                funnel["total_raw_rows_scanned"] += 1
                repo_funnel["total_raw_rows_scanned"] += 1
                rec = json.loads(stripped)
                raw_labels = [str(x).strip() for x in (rec.get("labels") or []) if str(x).strip()]
                _process_single(
                    source_corpus="s2_graphql_v4",
                    repo_name=repo_name,
                    issue_number=int(rec.get("issue_number") or 0),
                    node_id=str(rec.get("node_id") or ""),
                    created_dt=_to_utc_datetime(rec.get("created_at")),
                    raw_title=rec.get("title"),
                    raw_body=rec.get("body"),
                    raw_labels=raw_labels,
                    repo_funnel=repo_funnel,
                    repo_prim_classes=repo_prim,
                    repo_60d_classes=repo_60d,
                    repo_fut_classes=repo_fut,
                    repo_seen_sha_prim=repo_seen_sha,
                )
            per_repo[repo_name] = {
                "source_corpus": "s2_graphql_v4",
                "split_role_constraint": "train_only" if repo_name in train_only_repos else "any",
                "funnel": dict(repo_funnel),
                "primary_classes": {c: repo_prim[c] for c in CANONICAL_CLASSES},
                "primary_60d_classes": {c: repo_60d[c] for c in CANONICAL_CLASSES},
                "future_classes": {c: repo_fut[c] for c in CANONICAL_CLASSES},
            }

        _flush_buffer(primary_writer, prim_buf)
        _flush_buffer(future_writer, fut_buf)
    finally:
        primary_writer.close()
        future_writer.close()

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "roster": "Scenario_T2",
        "admitted_repo_count": len(per_repo),
        "s1_admitted_count": sum(
            1 for d in per_repo.values() if d["source_corpus"] == "s1_open_github_issues"
        ),
        "s2_admitted_count": sum(
            1 for d in per_repo.values() if d["source_corpus"] == "s2_graphql_v4"
        ),
        "train_only_repos": sorted(train_only_repos),
        "policy": pol.to_audit_dict(),
        "primary_output_parquet": str(primary_output_parquet),
        "primary_output_parquet_sha256": compute_file_sha256(primary_output_parquet),
        "future_output_parquet": str(future_output_parquet),
        "future_output_parquet_sha256": compute_file_sha256(future_output_parquet),
        "forbidden_post_creation_columns_present": sorted(_SCHEMA_LEAK),
        "funnel": dict(funnel),
        "primary_total": sum(primary_classes.values()),
        "primary_classes": {c: primary_classes[c] for c in CANONICAL_CLASSES},
        "primary_60d_total": sum(primary_60d_classes.values()),
        "primary_60d_classes": {c: primary_60d_classes[c] for c in CANONICAL_CLASSES},
        "future_drift_total": sum(future_classes.values()),
        "future_drift_classes": {c: future_classes[c] for c in CANONICAL_CLASSES},
        "primary_language_distribution": dict(lang_counts_primary.most_common()),
        "structural_feature_summary": dict(structural_summary),
        "per_repo": per_repo,
    }
    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
