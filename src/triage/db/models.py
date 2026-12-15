"""SQLAlchemy 2.0 ORM schema for issues, predictions, overrides, embeddings, and webhook replay."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    DDL,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for GARVIS persistence."""


class IssueRecord(Base):
    """Sanitized, PII-scrubbed GitHub issue stored in SQLite WAL."""

    __tablename__ = "issues"
    __table_args__ = (
        CheckConstraint(
            "source_type IN ('sample_demo', 'github_import', 'batch_upload', "
            "'webhook', 'sandbox_adversarial', 'api_triage')",
            name="ck_issues_source_type",
        ),
        CheckConstraint(
            "review_status IN ('pending', 'needs_human_review', 'accepted', 'overridden')",
            name="ck_issues_review_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_id: Mapped[str | None] = mapped_column(
        String(256), unique=True, nullable=True, index=True
    )
    repo_full_name: Mapped[str] = mapped_column(String(205), nullable=False, index=True)
    issue_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

    title_sanitized: Mapped[str] = mapped_column(String(300), nullable=False)
    body_sanitized: Mapped[str] = mapped_column(Text, nullable=False)
    body_html_safe: Mapped[str] = mapped_column(Text, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    created_at_github: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    pii_redaction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    had_bidi_or_zw: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    prompt_injection_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    keyword_stuffing_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    security_advisory_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    review_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )

    predictions: Mapped[list[TriagePrediction]] = relationship(
        back_populates="issue",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    audit_overrides: Mapped[list[AuditOverride]] = relationship(
        back_populates="issue",
        passive_deletes="all",
    )
    embedding: Mapped[IssueEmbedding | None] = relationship(
        back_populates="issue",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )


class TriagePrediction(Base):
    """Calibrated classification, priority, completeness, and duplicate output for an issue."""

    __tablename__ = "triage_predictions"
    __table_args__ = (
        CheckConstraint(
            "primary_class IN ('bug', 'feature', 'documentation', 'question')",
            name="ck_predictions_primary_class",
        ),
        CheckConstraint(
            "secondary_class IS NULL OR "
            "secondary_class IN ('bug', 'feature', 'documentation', 'question')",
            name="ck_predictions_secondary_class",
        ),
        CheckConstraint(
            "priority_level IN ('P0', 'P1', 'P2', 'P3')",
            name="ck_predictions_priority_level",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    issue_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("issues.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    engine_id: Mapped[str] = mapped_column(String(64), nullable=False)
    fallback_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    primary_class: Mapped[str] = mapped_column(String(32), nullable=False)
    secondary_class: Mapped[str | None] = mapped_column(String(32), nullable=True)
    secondary_prob: Mapped[float | None] = mapped_column(Float, nullable=True)

    prob_bug: Mapped[float] = mapped_column(Float, nullable=False)
    prob_feature: Mapped[float] = mapped_column(Float, nullable=False)
    prob_documentation: Mapped[float] = mapped_column(Float, nullable=False)
    prob_question: Mapped[float] = mapped_column(Float, nullable=False)

    calibrated_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    abstention_reason: Mapped[str | None] = mapped_column(String(256), nullable=True)

    priority_level: Mapped[str] = mapped_column(String(8), nullable=False)
    priority_reasons_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    completeness_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    duplicates_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    issue: Mapped[IssueRecord] = relationship(back_populates="predictions")


class AuditOverride(Base):
    """Append-only human review, acceptance, and manual override audit log."""

    __tablename__ = "audit_overrides"
    __table_args__ = (
        CheckConstraint(
            "action IN ('accept', 'override_class', 'override_priority', "
            "'override_both', 'mark_security')",
            name="ck_audit_action",
        ),
        CheckConstraint(
            "new_class IS NULL OR new_class IN ('bug', 'feature', 'documentation', 'question')",
            name="ck_audit_new_class",
        ),
        CheckConstraint(
            "new_priority IS NULL OR new_priority IN ('P0', 'P1', 'P2', 'P3')",
            name="ck_audit_new_priority",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    issue_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("issues.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_class: Mapped[str | None] = mapped_column(String(32), nullable=True)
    new_class: Mapped[str | None] = mapped_column(String(32), nullable=True)
    previous_priority: Mapped[str | None] = mapped_column(String(8), nullable=True)
    new_priority: Mapped[str | None] = mapped_column(String(8), nullable=True)
    reviewer_note_sanitized: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    issue: Mapped[IssueRecord] = relationship(back_populates="audit_overrides")


_AUDIT_NO_UPDATE_TRIGGER = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_overrides_no_update
    BEFORE UPDATE ON audit_overrides
    BEGIN
        SELECT RAISE(ABORT, 'audit_overrides is append-only: UPDATE is forbidden');
    END;
    """
)

_AUDIT_NO_DELETE_TRIGGER = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_overrides_no_delete
    BEFORE DELETE ON audit_overrides
    BEGIN
        SELECT RAISE(ABORT, 'audit_overrides is append-only: DELETE is forbidden');
    END;
    """
)

event.listen(
    AuditOverride.__table__,
    "after_create",
    _AUDIT_NO_UPDATE_TRIGGER.execute_if(dialect="sqlite"),
)
event.listen(
    AuditOverride.__table__,
    "after_create",
    _AUDIT_NO_DELETE_TRIGGER.execute_if(dialect="sqlite"),
)


class WebhookDelivery(Base):
    """Persisted X-GitHub-Delivery UUID store preventing webhook replay attacks (C2)."""

    __tablename__ = "webhook_deliveries"

    delivery_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    repo_full_name: Mapped[str | None] = mapped_column(String(205), nullable=True)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class IssueEmbedding(Base):
    """Normalized float32 embedding vector bytes (raw IEEE-754 bytes; zero pickle)."""

    __tablename__ = "issue_embeddings"

    issue_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("issues.id", ondelete="CASCADE"),
        primary_key=True,
    )
    model_id: Mapped[str] = mapped_column(String(128), nullable=False)
    dim: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_bytes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    issue: Mapped[IssueRecord] = relationship(back_populates="embedding")
