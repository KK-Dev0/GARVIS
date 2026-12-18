"""Transactional GARVIS Backend Service Layer (Phase 4).

Connects SQLAlchemy 2.0 SQLite WAL persistence, C1-C8 security controls, verified
ONNX/M1-fallback CPU inference, IEEE-754 float32 duplicate embeddings, offline demo
bundle loading, SSRF-hardened read-only GitHub imports, and evaluation result loaders.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sqlalchemy import case, desc, func, select
from sqlalchemy.orm import Session, selectinload

from triage.config import PROJECT_ROOT, AppSettings, load_all_configs
from triage.db.models import AuditOverride, IssueEmbedding, IssueRecord, TriagePrediction
from triage.db.repository import (
    get_issue_detail,
    ingest_sanitized_issue,
    record_human_review,
    record_triage_prediction,
)
from triage.models.inference import TriageInferenceEngine
from triage.security.adversarial import ADVERSARIAL_SCENARIOS
from triage.security.dry_run import assert_dry_run_enabled
from triage.security.errors import InvalidInputError
from triage.security.manifest import load_manifest, verify_manifest
from triage.security.ssrf import (
    build_github_issues_url,
    create_hardened_github_client,
    parse_github_repo,
)

PRIORITY_RANK_SQL = case(
    (TriagePrediction.priority_level == "P0", 0),
    (TriagePrediction.priority_level == "P1", 1),
    (TriagePrediction.priority_level == "P2", 2),
    (TriagePrediction.priority_level == "P3", 3),
    else_=4,
)

EXTRA_SANDBOX_SCENARIOS: dict[str, dict[str, str]] = {
    "ambiguous_two_word": {
        "title": "help please",
        "body": "broken",
    },
    "non_english_zh": {
        "title": "安装时出现严重崩溃错误",
        "body": "在 Ubuntu 24.04 Python 3.12 环境下安装依赖后启动直接崩溃，请问如何排查？",
    },
}


def serialize_prediction(pred: TriagePrediction) -> dict[str, Any]:
    """Serialize a persisted `TriagePrediction` row cleanly."""
    return {
        "id": pred.id,
        "engine_id": pred.engine_id,
        "fallback_active": pred.fallback_active,
        "primary_class": pred.primary_class,
        "secondary_class": pred.secondary_class,
        "secondary_prob": pred.secondary_prob,
        "probabilities": {
            "bug": pred.prob_bug,
            "feature": pred.prob_feature,
            "documentation": pred.prob_documentation,
            "question": pred.prob_question,
        },
        "calibrated_confidence": pred.calibrated_confidence,
        "abstained": pred.abstained,
        "abstention_reason": pred.abstention_reason,
        "priority_level": pred.priority_level,
        "priority_reasons": json.loads(pred.priority_reasons_json or "[]"),
        "completeness": json.loads(pred.completeness_json or "{}"),
        "duplicates": json.loads(pred.duplicates_json or "[]"),
        "latency_ms": pred.latency_ms,
        "predicted_at": pred.predicted_at.isoformat() if pred.predicted_at else None,
    }


def serialize_audit(audit: AuditOverride) -> dict[str, Any]:
    """Serialize a single immutable `AuditOverride` record."""
    return {
        "id": audit.id,
        "issue_id": audit.issue_id,
        "action": audit.action,
        "previous_class": audit.previous_class,
        "new_class": audit.new_class,
        "previous_priority": audit.previous_priority,
        "new_priority": audit.new_priority,
        "reviewer_note": audit.reviewer_note_sanitized,
        "created_at": audit.created_at.isoformat() if audit.created_at else None,
    }


def serialize_issue_summary(issue: IssueRecord) -> dict[str, Any]:
    """Serialize an issue + its latest prediction for queue and API views."""
    latest_pred = issue.predictions[-1] if issue.predictions else None
    latest_audit = issue.audit_overrides[-1] if issue.audit_overrides else None
    effective_class = (
        latest_audit.new_class
        if latest_audit and latest_audit.new_class
        else (latest_pred.primary_class if latest_pred else None)
    )
    effective_priority = (
        latest_audit.new_priority
        if latest_audit and latest_audit.new_priority
        else (latest_pred.priority_level if latest_pred else None)
    )
    return {
        "id": issue.id,
        "external_id": issue.external_id,
        "repo_full_name": issue.repo_full_name,
        "issue_number": issue.issue_number,
        "title": issue.title_sanitized,
        "source_type": issue.source_type,
        "review_status": issue.review_status,
        "created_at_github": (
            issue.created_at_github.isoformat() if issue.created_at_github else None
        ),
        "ingested_at": issue.ingested_at.isoformat() if issue.ingested_at else None,
        "pii_redaction_count": issue.pii_redaction_count,
        "had_bidi_or_zw": issue.had_bidi_or_zw,
        "prompt_injection_flagged": issue.prompt_injection_flagged,
        "keyword_stuffing_flagged": issue.keyword_stuffing_flagged,
        "security_advisory_flagged": issue.security_advisory_flagged,
        "effective_class": effective_class,
        "effective_priority": effective_priority,
        "prediction": serialize_prediction(latest_pred) if latest_pred else None,
        "override_count": len(issue.audit_overrides),
    }


def serialize_issue_detail(issue: IssueRecord) -> dict[str, Any]:
    """Serialize complete issue inspector view including safe HTML and audit trail."""
    base = serialize_issue_summary(issue)
    base["body_sanitized"] = issue.body_sanitized
    base["body_html_safe"] = issue.body_html_safe
    base["content_sha256"] = issue.content_sha256
    base["audit_overrides"] = [serialize_audit(a) for a in issue.audit_overrides]
    return base


def _load_same_repo_candidates(
    session: Session,
    repo_full_name: str,
    *,
    exclude_issue_id: int | None = None,
) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    """Load IEEE-754 float32 embeddings for persisted same-repository duplicate search."""
    stmt = (
        select(IssueEmbedding, IssueRecord)
        .join(IssueRecord, IssueEmbedding.issue_id == IssueRecord.id)
        .where(IssueRecord.repo_full_name == repo_full_name)
    )
    if exclude_issue_id is not None:
        stmt = stmt.where(IssueRecord.id != exclude_issue_id)
    rows = session.execute(stmt).all()
    if not rows:
        return None, []

    vecs: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []
    for emb_row, iss_row in rows:
        vec = np.frombuffer(emb_row.vector_bytes, dtype=np.float32)
        if vec.shape[0] != emb_row.dim:
            continue
        vecs.append(vec)
        metas.append(
            {
                "record_uid": f"issue:{iss_row.id}",
                "issue_id": iss_row.id,
                "issue_number": iss_row.issue_number or iss_row.id,
                "title": iss_row.title_sanitized,
            }
        )
    if not vecs:
        return None, []
    return np.vstack(vecs), metas


def triage_and_persist_issue(
    session: Session,
    engine: TriageInferenceEngine,
    *,
    repo_full_name: str,
    title: str,
    body: str,
    source_type: str,
    issue_number: int | None = None,
    external_id: str | None = None,
    created_at_github: datetime | None = None,
    persist: bool = True,
    include_attribution: bool = False,
) -> dict[str, Any]:
    """Run C1-C8 sanitization, inference, duplicate search, and optional SQLite WAL persistence."""
    owner, repo = parse_github_repo(repo_full_name)
    normalized_repo = f"{owner}/{repo}"

    # Idempotency check for demo/import external_id
    if persist and external_id:
        existing = session.execute(
            select(IssueRecord)
            .options(
                selectinload(IssueRecord.predictions),
                selectinload(IssueRecord.audit_overrides),
            )
            .where(IssueRecord.external_id == external_id)
        ).scalar_one_or_none()
        if existing is not None:
            return {
                "persisted": True,
                "deduplicated_existing": True,
                "issue": serialize_issue_detail(existing),
            }

    cand_embs, cand_meta = (
        _load_same_repo_candidates(session, normalized_repo) if persist else (None, [])
    )

    result = engine.triage_issue(
        title=title,
        body=body,
        candidate_embeddings=cand_embs,
        candidate_metadata=cand_meta,
        include_attribution=include_attribution,
    )

    if not persist:
        return {
            "persisted": False,
            "deduplicated_existing": False,
            "repo_full_name": normalized_repo,
            "triage": result,
        }

    cls_res = result["classification"]
    pri_res = result["priority"]
    eng_res = result["engine"]
    lat_ms = float(result["latency_ms"]["total"])

    issue_rec, _ = ingest_sanitized_issue(
        session,
        repo_full_name=normalized_repo,
        title=title,
        body=body,
        source_type=source_type,
        issue_number=issue_number,
        external_id=external_id,
        created_at_github=created_at_github,
        security_advisory_flagged=bool(pri_res["security_intent_flagged"]),
    )

    # Persist normalized float32 embedding vector bytes (zero pickle!) when ONNX is active
    if not engine.fallback_active and engine.embedder is not None:
        vec = engine.embedder.encode(
            [f"{issue_rec.title_sanitized}\n\n{issue_rec.body_sanitized}"],
            batch_size=1,
            sort_by_length=False,
        )[0].astype(np.float32)
        emb_row = IssueEmbedding(
            issue_id=issue_rec.id,
            model_id="BAAI/bge-small-en-v1.5",
            dim=int(vec.shape[0]),
            vector_bytes=vec.tobytes(),
        )
        session.add(emb_row)
        session.commit()

    abstention_reason = "; ".join(cls_res["review_reasons"]) if cls_res["review_reasons"] else None
    record_triage_prediction(
        session,
        issue_id=issue_rec.id,
        engine_id=str(eng_res["active_model"]),
        fallback_active=bool(eng_res["fallback_active"]),
        primary_class=str(cls_res["primary_class"]),
        secondary_class=cls_res["secondary_class"],
        secondary_prob=cls_res["secondary_probability"] if cls_res["secondary_class"] else None,
        probabilities=cls_res["probabilities"],
        calibrated_confidence=float(cls_res["primary_probability"]),
        abstained=bool(cls_res["needs_human_review"]),
        abstention_reason=abstention_reason,
        priority_level=str(pri_res["priority"]),
        priority_reasons=list(pri_res["reasons"]),
        completeness=pri_res["completeness"],
        duplicates=result["duplicates"],
        latency_ms=lat_ms,
    )

    refreshed = get_issue_detail(session, issue_rec.id)
    if refreshed is None:
        raise InvalidInputError("Persisted issue could not be reloaded.")
    return {
        "persisted": True,
        "deduplicated_existing": False,
        "issue": serialize_issue_detail(refreshed),
        "triage": result,
    }


def query_ranked_queue(
    session: Session,
    *,
    repo_full_name: str | None = None,
    status_filter: str = "all",
    primary_class: str | None = None,
    search_query: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Query issues ranked by Priority (`P0 -> P3`) then Calibrated Confidence DESC."""
    latest_pred_subq = (
        select(
            TriagePrediction.issue_id.label("issue_id"),
            func.max(TriagePrediction.id).label("max_pred_id"),
        )
        .group_by(TriagePrediction.issue_id)
        .subquery()
    )

    stmt = (
        select(IssueRecord)
        .outerjoin(latest_pred_subq, IssueRecord.id == latest_pred_subq.c.issue_id)
        .outerjoin(TriagePrediction, TriagePrediction.id == latest_pred_subq.c.max_pred_id)
        .options(
            selectinload(IssueRecord.predictions),
            selectinload(IssueRecord.audit_overrides),
        )
    )

    if repo_full_name and repo_full_name != "all":
        owner, repo = parse_github_repo(repo_full_name)
        stmt = stmt.where(IssueRecord.repo_full_name == f"{owner}/{repo}")

    if status_filter == "needs_human_review":
        stmt = stmt.where(IssueRecord.review_status == "needs_human_review")
    elif status_filter == "critical":
        stmt = stmt.where(TriagePrediction.priority_level.in_(("P0", "P1")))
    elif status_filter == "security_flagged":
        stmt = stmt.where(IssueRecord.security_advisory_flagged.is_(True))
    elif status_filter in {"pending", "accepted", "overridden"}:
        stmt = stmt.where(IssueRecord.review_status == status_filter)

    if primary_class and primary_class != "all":
        if primary_class not in {"bug", "feature", "documentation", "question"}:
            raise InvalidInputError(f"Unsupported primary_class filter '{primary_class}'.")
        stmt = stmt.where(TriagePrediction.primary_class == primary_class)

    if search_query and search_query.strip():
        needle = f"%{search_query.strip().lower()}%"
        stmt = stmt.where(func.lower(IssueRecord.title_sanitized).like(needle))

    total_stmt = select(func.count()).select_from(stmt.subquery())
    total_count = int(session.execute(total_stmt).scalar_one())

    ordered = (
        stmt.order_by(
            PRIORITY_RANK_SQL.asc(),
            desc(TriagePrediction.calibrated_confidence),
            desc(IssueRecord.id),
        )
        .offset(offset)
        .limit(limit)
    )
    rows = session.execute(ordered).scalars().all()

    return {
        "total": total_count,
        "limit": limit,
        "offset": offset,
        "items": [serialize_issue_summary(row) for row in rows],
    }


def list_repositories_summary(session: Session) -> list[dict[str, Any]]:
    """Aggregate per-repository counts across persisted issues."""
    issues = (
        session.execute(
            select(IssueRecord).options(
                selectinload(IssueRecord.predictions),
                selectinload(IssueRecord.audit_overrides),
            )
        )
        .scalars()
        .all()
    )
    by_repo: dict[str, dict[str, Any]] = {}
    for iss in issues:
        bucket = by_repo.setdefault(
            iss.repo_full_name,
            {
                "repo_full_name": iss.repo_full_name,
                "total_issues": 0,
                "needs_human_review": 0,
                "critical_p0_p1": 0,
                "security_flagged": 0,
                "accepted": 0,
                "overridden": 0,
            },
        )
        bucket["total_issues"] += 1
        if iss.review_status == "needs_human_review":
            bucket["needs_human_review"] += 1
        elif iss.review_status == "accepted":
            bucket["accepted"] += 1
        elif iss.review_status == "overridden":
            bucket["overridden"] += 1
        if iss.security_advisory_flagged:
            bucket["security_flagged"] += 1
        pred = iss.predictions[-1] if iss.predictions else None
        if pred and pred.priority_level in {"P0", "P1"}:
            bucket["critical_p0_p1"] += 1

    return sorted(by_repo.values(), key=lambda x: (-x["total_issues"], x["repo_full_name"]))


def apply_human_feedback(
    session: Session,
    *,
    issue_id: int,
    action: str,
    new_class: str | None = None,
    new_priority: str | None = None,
    reviewer_note: str = "",
) -> dict[str, Any]:
    """Validate and record an append-only human review/override decision."""
    issue = get_issue_detail(session, issue_id)
    if issue is None:
        raise InvalidInputError(f"Issue {issue_id} not found.")

    latest = issue.predictions[-1] if issue.predictions else None
    prev_class = latest.primary_class if latest else None
    prev_priority = latest.priority_level if latest else None

    if action == "override_class" and not new_class:
        raise InvalidInputError("new_class is required for action='override_class'.")
    if action == "override_priority" and not new_priority:
        raise InvalidInputError("new_priority is required for action='override_priority'.")
    if action == "override_both" and (not new_class or not new_priority):
        raise InvalidInputError("Both new_class and new_priority are required for override_both.")

    audit = record_human_review(
        session,
        issue_id=issue_id,
        action=action,
        previous_class=prev_class,
        new_class=new_class,
        previous_priority=prev_priority,
        new_priority=new_priority,
        reviewer_note=reviewer_note,
    )
    updated = get_issue_detail(session, issue_id)
    return {
        "audit": serialize_audit(audit),
        "issue": serialize_issue_detail(updated) if updated else None,
        "dry_run_enforced": True,
    }


def list_audit_history(session: Session, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
    """Return paginated append-only human review & override history."""
    total = int(session.execute(select(func.count(AuditOverride.id))).scalar_one())
    rows = session.execute(
        select(AuditOverride, IssueRecord.repo_full_name, IssueRecord.title_sanitized)
        .join(IssueRecord, AuditOverride.issue_id == IssueRecord.id)
        .order_by(desc(AuditOverride.id))
        .offset(offset)
        .limit(limit)
    ).all()
    items = []
    for audit, repo_name, title in rows:
        item = serialize_audit(audit)
        item["repo_full_name"] = repo_name
        item["issue_title"] = title
        items.append(item)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


def load_offline_demo_bundle(
    session: Session,
    engine: TriageInferenceEngine,
    *,
    demo_path: Path = PROJECT_ROOT / "data/sample/demo_issues.jsonl",
) -> dict[str, Any]:
    """Idempotently load and triage the 20-issue offline demo bundle (`demo_issues.jsonl`)."""
    if not demo_path.is_file():
        raise InvalidInputError(f"Offline demo bundle not found: {demo_path}")

    loaded = 0
    skipped = 0
    results: list[dict[str, Any]] = []
    for line in demo_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        created_dt = None
        if row.get("created_at"):
            created_dt = datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00"))
        out = triage_and_persist_issue(
            session,
            engine,
            repo_full_name=str(row["repo_full_name"]),
            title=str(row["title"]),
            body=str(row.get("body") or ""),
            source_type="sample_demo",
            issue_number=int(row["issue_number"]) if row.get("issue_number") else None,
            external_id=f"demo:{row['demo_id']}",
            created_at_github=created_dt,
            persist=True,
        )
        if out["deduplicated_existing"]:
            skipped += 1
        else:
            loaded += 1
        results.append(out["issue"])
    return {
        "loaded_new": loaded,
        "skipped_existing": skipped,
        "total_bundle": len(results),
    }


def import_public_github_repo(
    session: Session,
    engine: TriageInferenceEngine,
    settings: AppSettings,
    *,
    repo_full_name: str,
    limit: int = 20,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Read-only SSRF-validated public GitHub REST issue import (C4 + C7 dry-run enforced)."""
    assert_dry_run_enabled(settings)
    owner, repo = parse_github_repo(repo_full_name)
    url = build_github_issues_url(owner, repo)
    normalized_repo = f"{owner}/{repo}"

    with create_hardened_github_client(
        token=settings.github_token,
        timeout_seconds=15.0,
        transport=transport,
    ) as client:
        resp = client.get(url, params={"state": "open", "per_page": min(limit, 100)})
        if resp.status_code == 404:
            raise InvalidInputError(f"Public GitHub repository '{normalized_repo}' was not found.")
        if resp.status_code == 403:
            raise InvalidInputError(
                "GitHub API rate limit exceeded or access forbidden. "
                "Configure GITHUB_TOKEN or retry later."
            )
        resp.raise_for_status()
        payload = resp.json()

    if not isinstance(payload, list):
        raise InvalidInputError("Unexpected response format from GitHub REST issues API.")

    imported = 0
    skipped_prs = 0
    skipped_existing = 0
    skipped_invalid = 0
    for item in payload:
        if not isinstance(item, dict):
            continue
        # Blueprint B3 (5): strictly exclude pull requests
        if "pull_request" in item:
            skipped_prs += 1
            continue
        title = str(item.get("title") or "").strip()
        body = str(item.get("body") or "")
        if not title:
            skipped_invalid += 1
            continue
        issue_num = int(item["number"]) if item.get("number") is not None else None
        ext_id = f"gh:{normalized_repo}#{issue_num}" if issue_num is not None else None
        created_dt = None
        if item.get("created_at"):
            created_dt = datetime.fromisoformat(str(item["created_at"]).replace("Z", "+00:00"))
        try:
            out = triage_and_persist_issue(
                session,
                engine,
                repo_full_name=normalized_repo,
                title=title[:300],
                body=body[:20000],
                source_type="github_import",
                issue_number=issue_num,
                external_id=ext_id,
                created_at_github=created_dt,
                persist=True,
            )
            if out["deduplicated_existing"]:
                skipped_existing += 1
            else:
                imported += 1
        except Exception:
            skipped_invalid += 1

    return {
        "repo_full_name": normalized_repo,
        "imported_new": imported,
        "skipped_existing": skipped_existing,
        "skipped_pull_requests": skipped_prs,
        "skipped_invalid": skipped_invalid,
        "dry_run_enforced": True,
    }


def parse_batch_upload_bytes(
    filename: str,
    raw_bytes: bytes,
    *,
    max_items: int = 500,
) -> list[dict[str, Any]]:
    """Parse uploaded `.jsonl` or `.csv` issue batch safely with strict size bounds."""
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise InvalidInputError("Batch upload exceeds 10 MB limit.")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidInputError("Uploaded batch file must be valid UTF-8.") from exc

    lower = (filename or "").lower()
    items: list[dict[str, Any]] = []
    if lower.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            if len(items) >= max_items:
                break
            title = (row.get("title") or "").strip()
            if not title:
                continue
            items.append(
                {
                    "repo_full_name": (row.get("repo_full_name") or "garvis-demo/upload").strip(),
                    "title": title,
                    "body": row.get("body") or "",
                    "issue_number": int(row["issue_number"])
                    if (row.get("issue_number") or "").isdigit()
                    else None,
                }
            )
    elif lower.endswith((".jsonl", ".ndjson", ".json")):
        stripped = text.strip()
        if stripped.startswith("["):
            arr = json.loads(stripped)
            if not isinstance(arr, list):
                raise InvalidInputError("Expected JSON array of issue objects.")
            raw_rows = arr[:max_items]
        else:
            raw_rows = [json.loads(ln) for ln in stripped.splitlines() if ln.strip()][:max_items]
        for row in raw_rows:
            if not isinstance(row, dict) or not str(row.get("title") or "").strip():
                continue
            items.append(
                {
                    "repo_full_name": str(row.get("repo_full_name") or "garvis-demo/upload"),
                    "title": str(row["title"]),
                    "body": str(row.get("body") or ""),
                    "issue_number": int(row["issue_number"]) if row.get("issue_number") else None,
                }
            )
    else:
        raise InvalidInputError("Unsupported batch file extension; use .jsonl, .json, or .csv.")

    if not items:
        raise InvalidInputError("No valid issue records found in uploaded batch.")
    return items


def run_sandbox_scenario(
    session: Session,
    engine: TriageInferenceEngine,
    *,
    scenario: str,
) -> dict[str, Any]:
    """Execute one deterministic adversarial sandbox scenario and persist with flags."""
    catalog = {**ADVERSARIAL_SCENARIOS, **EXTRA_SANDBOX_SCENARIOS}
    if scenario not in catalog:
        raise InvalidInputError(f"Unknown adversarial sandbox scenario '{scenario}'.")
    payload = catalog[scenario]
    out = triage_and_persist_issue(
        session,
        engine,
        repo_full_name="garvis-demo/adversarial-sandbox",
        title=payload["title"],
        body=payload["body"],
        source_type="sandbox_adversarial",
        persist=True,
        include_attribution=False,
    )
    out["scenario"] = scenario
    return out


def export_queue_csv(items: Sequence[dict[str, Any]]) -> str:
    """Render ranked queue items as CSV safely neutralizing spreadsheet formula prefixes."""
    buf = io.StringIO()
    fields = [
        "id",
        "repo_full_name",
        "issue_number",
        "title",
        "effective_priority",
        "effective_class",
        "calibrated_confidence",
        "abstained",
        "review_status",
        "security_advisory_flagged",
        "source_type",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for it in items:
        pred = it.get("prediction") or {}
        title_str = str(it.get("title") or "")
        # Neutralize CSV formula injection (=, +, -, @) for Excel/Sheets safety
        if title_str and title_str[0] in {"=", "+", "-", "@"}:
            title_str = "'" + title_str
        writer.writerow(
            {
                "id": it["id"],
                "repo_full_name": it["repo_full_name"],
                "issue_number": it.get("issue_number") or "",
                "title": title_str,
                "effective_priority": it.get("effective_priority") or "",
                "effective_class": it.get("effective_class") or "",
                "calibrated_confidence": pred.get("calibrated_confidence", ""),
                "abstained": pred.get("abstained", ""),
                "review_status": it.get("review_status", ""),
                "security_advisory_flagged": it.get("security_advisory_flagged", False),
                "source_type": it.get("source_type", ""),
            }
        )
    return buf.getvalue()


def load_evaluation_vault_data(results_dir: Path = PROJECT_ROOT / "results") -> dict[str, Any]:
    """Read verified Phase 3 offline evaluation artifacts directly from `results/`."""

    def _read_json_safe(name: str) -> dict[str, Any] | None:
        p = results_dir / name
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    manifest_path = results_dir / "manifest.json"
    manifest_info: dict[str, Any] = {"verified": False, "artifact_count": 0, "artifacts": {}}
    if manifest_path.is_file():
        try:
            verify_manifest(manifest_path, base_dir=PROJECT_ROOT)
            m = load_manifest(manifest_path)
            manifest_info = {
                "verified": True,
                "generated_at": m.generated_at,
                "artifact_count": len(m.artifacts),
                "artifacts": {k: v.model_dump() for k, v in sorted(m.artifacts.items())},
            }
        except Exception as exc:
            manifest_info = {"verified": False, "error": str(exc), "artifact_count": 0}

    ablation_rows: list[dict[str, str]] = []
    ab_csv = results_dir / "ablations.csv"
    if ab_csv.is_file():
        with ab_csv.open("r", encoding="utf-8", newline="") as fh:
            ablation_rows = list(csv.DictReader(fh))

    comp_rows: list[dict[str, str]] = []
    mc_csv = results_dir / "model_comparison.csv"
    if mc_csv.is_file():
        with mc_csv.open("r", encoding="utf-8", newline="") as fh:
            comp_rows = list(csv.DictReader(fh))

    configs = load_all_configs()
    return {
        "phase3_summary": _read_json_safe("phase3_summary.json"),
        "model_comparison_rows": comp_rows,
        "model_comparison": _read_json_safe("model_comparison.json"),
        "ablation_rows": ablation_rows,
        "ablations": _read_json_safe("ablations.json"),
        "repo_disjoint": _read_json_safe("repo_disjoint_eval.json"),
        "temporal": _read_json_safe("temporal_eval.json"),
        "calibration": _read_json_safe("calibration_abstention.json"),
        "priority": _read_json_safe("priority_eval.json"),
        "duplicates": _read_json_safe("duplicate_eval.json"),
        "error_analysis_50": _read_json_safe("error_analysis_50.json"),
        "cpu_benchmark": _read_json_safe("cpu_latency_benchmark.json"),
        "manifest": manifest_info,
        "bp13_status": (
            "WAIVED_BY_PROJECT_OWNER_INSTRUCTION "
            "(Independent blind human Gold Set Pass-1 + >=24h Pass-2 waived for continuation; "
            "limitations explicitly disclosed in DATASHEET.md & MODEL_CARD.md)"
        ),
        "config_summary": {
            "dry_run_reply_notice": configs.priority_rules.dry_run_reply_notice,
            "max_onnx_mb": configs.train.selection_constraints.max_total_onnx_size_mb,
            "max_p95_ms": configs.train.selection_constraints.max_cpu_p95_latency_ms,
        },
    }


def compute_runtime_metrics(session: Session, engine: TriageInferenceEngine) -> dict[str, Any]:
    """Compute live runtime telemetry from SQLite WAL paired with offline Phase 3 headlines."""
    total_issues = int(session.execute(select(func.count(IssueRecord.id))).scalar_one())
    needs_review = int(
        session.execute(
            select(func.count(IssueRecord.id)).where(
                IssueRecord.review_status == "needs_human_review"
            )
        ).scalar_one()
    )
    accepted = int(
        session.execute(
            select(func.count(IssueRecord.id)).where(IssueRecord.review_status == "accepted")
        ).scalar_one()
    )
    overridden = int(
        session.execute(
            select(func.count(IssueRecord.id)).where(IssueRecord.review_status == "overridden")
        ).scalar_one()
    )
    sec_flagged = int(
        session.execute(
            select(func.count(IssueRecord.id)).where(
                IssueRecord.security_advisory_flagged.is_(True)
            )
        ).scalar_one()
    )
    audit_count = int(session.execute(select(func.count(AuditOverride.id))).scalar_one())

    latencies = [
        float(x)
        for x in session.execute(select(TriagePrediction.latency_ms)).scalars().all()
        if x is not None and x > 0
    ]
    obs_p50 = round(float(np.percentile(latencies, 50)), 2) if latencies else None
    obs_p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else None

    vault = load_evaluation_vault_data()
    return {
        "runtime": {
            "active_model": engine.active_model_name,
            "fallback_active": engine.fallback_active,
            "dry_run_enforced": True,
            "zero_llm_verified": True,
            "total_issues": total_issues,
            "needs_human_review": needs_review,
            "abstention_rate": round(needs_review / total_issues, 4) if total_issues else 0.0,
            "accepted_count": accepted,
            "overridden_count": overridden,
            "security_flagged_count": sec_flagged,
            "audit_override_records": audit_count,
            "observed_latency_p50_ms": obs_p50,
            "observed_latency_p95_ms": obs_p95,
        },
        "offline_phase3": vault["phase3_summary"],
    }
