"""Repository helpers enforcing C1/C3/C4/C6 sanitization before any SQLite persistence."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from triage.db.models import AuditOverride, IssueRecord, TriagePrediction
from triage.security.adversarial import PreprocessedIssue, preprocess_untrusted_issue
from triage.security.errors import InvalidInputError
from triage.security.pii import scrub_pii_and_secrets
from triage.security.sanitizer import (
    DEFAULT_MAX_BODY_CHARS,
    DEFAULT_MAX_TITLE_CHARS,
    sanitize_text,
)
from triage.security.ssrf import parse_github_repo

VALID_SOURCE_TYPES = frozenset(
    {
        "sample_demo",
        "github_import",
        "batch_upload",
        "webhook",
        "sandbox_adversarial",
        "api_triage",
    }
)


def ingest_sanitized_issue(
    session: Session,
    *,
    repo_full_name: str,
    title: str,
    body: str,
    source_type: str,
    issue_number: int | None = None,
    external_id: str | None = None,
    created_at_github: datetime | None = None,
    security_advisory_flagged: bool = False,
    max_title_chars: int = DEFAULT_MAX_TITLE_CHARS,
    max_body_chars: int = DEFAULT_MAX_BODY_CHARS,
) -> tuple[IssueRecord, PreprocessedIssue]:
    """Sanitize, secret-scrub, and persist an untrusted issue atomically."""
    if source_type not in VALID_SOURCE_TYPES:
        raise InvalidInputError(f"Unsupported source_type '{source_type}'.")

    owner, repo = parse_github_repo(repo_full_name)
    normalized_repo = f"{owner}/{repo}"

    preprocessed = preprocess_untrusted_issue(
        title,
        body,
        max_title_chars=max_title_chars,
        max_body_chars=max_body_chars,
    )

    record = IssueRecord(
        external_id=external_id,
        repo_full_name=normalized_repo,
        issue_number=issue_number,
        title_sanitized=preprocessed.title_sanitized,
        body_sanitized=preprocessed.body_sanitized,
        body_html_safe=preprocessed.body_html_safe,
        content_sha256=preprocessed.content_sha256,
        source_type=source_type,
        created_at_github=created_at_github,
        pii_redaction_count=preprocessed.pii_redaction_count,
        had_bidi_or_zw=(
            preprocessed.had_bidi_chars
            or preprocessed.had_zero_width_chars
            or preprocessed.had_null_bytes
        ),
        prompt_injection_flagged=bool(preprocessed.prompt_injection_matches),
        keyword_stuffing_flagged=preprocessed.keyword_stuffing.flagged,
        security_advisory_flagged=security_advisory_flagged,
        review_status="pending",
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record, preprocessed


def record_triage_prediction(
    session: Session,
    *,
    issue_id: int,
    engine_id: str,
    fallback_active: bool,
    primary_class: str,
    probabilities: dict[str, float],
    calibrated_confidence: float,
    abstained: bool,
    priority_level: str,
    secondary_class: str | None = None,
    secondary_prob: float | None = None,
    abstention_reason: str | None = None,
    priority_reasons: list[str] | None = None,
    completeness: dict[str, Any] | None = None,
    duplicates: list[dict[str, Any]] | None = None,
    latency_ms: float = 0.0,
) -> TriagePrediction:
    """Persist a model prediction and mark abstained issues as needing human review."""
    issue = session.get(IssueRecord, issue_id)
    if issue is None:
        raise InvalidInputError(f"Issue {issue_id} does not exist.")

    prediction = TriagePrediction(
        issue_id=issue_id,
        engine_id=engine_id,
        fallback_active=fallback_active,
        primary_class=primary_class,
        secondary_class=secondary_class,
        secondary_prob=secondary_prob,
        prob_bug=float(probabilities["bug"]),
        prob_feature=float(probabilities["feature"]),
        prob_documentation=float(probabilities["documentation"]),
        prob_question=float(probabilities["question"]),
        calibrated_confidence=float(calibrated_confidence),
        abstained=abstained,
        abstention_reason=abstention_reason,
        priority_level=priority_level,
        priority_reasons_json=json.dumps(priority_reasons or []),
        completeness_json=json.dumps(completeness or {}),
        duplicates_json=json.dumps(duplicates or []),
        latency_ms=float(latency_ms),
    )
    session.add(prediction)

    if abstained and issue.review_status == "pending":
        issue.review_status = "needs_human_review"

    session.commit()
    session.expire(issue, ["predictions"])
    session.refresh(prediction)
    return prediction


def record_human_review(
    session: Session,
    *,
    issue_id: int,
    action: str,
    previous_class: str | None = None,
    new_class: str | None = None,
    previous_priority: str | None = None,
    new_priority: str | None = None,
    reviewer_note: str = "",
) -> AuditOverride:
    """Persist an append-only human review/override audit record and update issue status."""
    issue = session.get(IssueRecord, issue_id)
    if issue is None:
        raise InvalidInputError(f"Issue {issue_id} does not exist.")

    sanitized_note = sanitize_text(reviewer_note, max_chars=2000, field_name="reviewer_note").text
    scrubbed_note = scrub_pii_and_secrets(sanitized_note).text

    audit = AuditOverride(
        issue_id=issue_id,
        action=action,
        previous_class=previous_class,
        new_class=new_class,
        previous_priority=previous_priority,
        new_priority=new_priority,
        reviewer_note_sanitized=scrubbed_note,
    )
    session.add(audit)

    if action == "accept":
        issue.review_status = "accepted"
    elif action in {"override_class", "override_priority", "override_both"}:
        issue.review_status = "overridden"
    elif action == "mark_security":
        issue.security_advisory_flagged = True
        issue.review_status = "overridden"

    session.commit()
    session.expire(issue, ["audit_overrides"])
    session.refresh(audit)
    return audit


def get_issue_detail(session: Session, issue_id: int) -> IssueRecord | None:
    """Fetch an issue with its predictions and append-only audit log via bound parameters."""
    stmt = (
        select(IssueRecord)
        .options(
            selectinload(IssueRecord.predictions),
            selectinload(IssueRecord.audit_overrides),
        )
        .where(IssueRecord.id == issue_id)
        .execution_options(populate_existing=True)
    )
    return session.execute(stmt).scalar_one_or_none()
