"""Phase 1 SQLite WAL, foreign-key, constraint, replay, and audit-log persistence tests."""

from __future__ import annotations

import ast
import json
import sqlite3
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError, IntegrityError

from triage.cli import main as cli_main
from triage.config import PROJECT_ROOT
from triage.db import (
    AuditOverride,
    IssueEmbedding,
    IssueRecord,
    TriagePrediction,
    WebhookDelivery,
    create_session_factory,
    create_sqlite_engine,
    get_issue_detail,
    ingest_sanitized_issue,
    init_db,
    purge_sqlite_database,
    record_human_review,
    record_triage_prediction,
    verify_sqlite_pragmas,
)
from triage.security import (
    WebhookReplayError,
    WebhookSignatureError,
    compute_github_signature,
    verify_and_record_webhook,
)

pytestmark = pytest.mark.unit


def test_sqlite_wal_foreign_keys_and_busy_timeout_pragmas(tmp_path: Path) -> None:
    db_file = tmp_path / "triage.db"
    engine = create_sqlite_engine(db_file, busy_timeout_ms=5000)
    try:
        init_db(engine)
        pragmas = verify_sqlite_pragmas(engine)
        assert pragmas["journal_mode"] == "wal"
        assert pragmas["foreign_keys"] == 1
        assert pragmas["recursive_triggers"] == 1
        assert pragmas["busy_timeout"] == 5000
        assert pragmas["synchronous"] == 1  # NORMAL
    finally:
        engine.dispose()


def test_foreign_key_enforcement_and_cascade_delete(tmp_path: Path) -> None:
    db_file = tmp_path / "fk.db"
    engine = create_sqlite_engine(db_file)
    try:
        init_db(engine)
        SessionLocal = create_session_factory(engine)

        # Inserting a prediction referencing a non-existent issue_id MUST fail under FK=ON
        with SessionLocal() as session:
            orphan = TriagePrediction(
                issue_id=999_999,
                engine_id="m1_tfidf_fallback",
                fallback_active=True,
                primary_class="bug",
                prob_bug=0.7,
                prob_feature=0.1,
                prob_documentation=0.1,
                prob_question=0.1,
                calibrated_confidence=0.7,
                abstained=False,
                priority_level="P1",
            )
            session.add(orphan)
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

        # Deleting parent IssueRecord without audit history cascades predictions & embeddings
        with SessionLocal() as session:
            issue, _ = ingest_sanitized_issue(
                session,
                repo_full_name="tiangolo/fastapi",
                title="Crash on startup",
                body="Traceback (most recent call last):\nValueError: bad config",
                source_type="api_triage",
            )
            record_triage_prediction(
                session,
                issue_id=issue.id,
                engine_id="m1_tfidf_fallback",
                fallback_active=True,
                primary_class="bug",
                probabilities={
                    "bug": 0.85,
                    "feature": 0.05,
                    "documentation": 0.05,
                    "question": 0.05,
                },
                calibrated_confidence=0.85,
                abstained=False,
                priority_level="P1",
            )
            session.add(
                IssueEmbedding(
                    issue_id=issue.id,
                    model_id="BAAI/bge-small-en-v1.5",
                    dim=4,
                    vector_bytes=b"\x00" * 16,
                )
            )
            session.commit()

            session.delete(issue)
            session.commit()

            assert session.query(TriagePrediction).count() == 0
            assert session.query(IssueEmbedding).count() == 0
    finally:
        engine.dispose()


def test_audit_overrides_db_level_immutability_blocks_update_delete_replace_and_parent_delete(
    tmp_path: Path,
) -> None:
    """Verify SQLite triggers + FK RESTRICT enforce true append-only immutability at DB level."""
    db_file = tmp_path / "immutable_audit.db"
    engine = create_sqlite_engine(db_file)
    try:
        init_db(engine)
        SessionLocal = create_session_factory(engine)

        with SessionLocal() as session:
            issue, _ = ingest_sanitized_issue(
                session,
                repo_full_name="tiangolo/fastapi",
                title="Audited issue",
                body="Needs override",
                source_type="api_triage",
            )
            audit = record_human_review(
                session,
                issue_id=issue.id,
                action="override_both",
                previous_class="question",
                new_class="bug",
                previous_priority="P2",
                new_priority="P1",
                reviewer_note="Original immutable note",
            )
            issue_id = issue.id
            audit_id = audit.id

        # 1. Direct raw SQLite UPDATE must fail via BEFORE UPDATE trigger
        raw_conn = sqlite3.connect(db_file)
        try:
            raw_conn.execute("PRAGMA foreign_keys=ON;")
            raw_conn.execute("PRAGMA recursive_triggers=ON;")

            with pytest.raises(sqlite3.DatabaseError, match="append-only: UPDATE is forbidden"):
                raw_conn.execute(
                    "UPDATE audit_overrides SET new_class = 'feature' WHERE id = ?",
                    (audit_id,),
                )

            # 2. Direct raw SQLite DELETE must fail via BEFORE DELETE trigger
            with pytest.raises(sqlite3.DatabaseError, match="append-only: DELETE is forbidden"):
                raw_conn.execute("DELETE FROM audit_overrides WHERE id = ?", (audit_id,))

            # 3. Direct SQLite INSERT OR REPLACE must fail via BEFORE DELETE trigger
            with pytest.raises(sqlite3.DatabaseError, match="append-only: DELETE is forbidden"):
                raw_conn.execute(
                    "INSERT OR REPLACE INTO audit_overrides "
                    "(id, issue_id, action, new_class, reviewer_note_sanitized, created_at) "
                    "VALUES (?, ?, 'accept', 'documentation', 'tampered', '2026-12-15T00:00:00Z')",
                    (audit_id, issue_id),
                )

            # 4. Direct SQLite parent DELETE must fail via ON DELETE RESTRICT (no cascade wipe)
            with pytest.raises(sqlite3.IntegrityError):
                raw_conn.execute("DELETE FROM issues WHERE id = ?", (issue_id,))
        finally:
            raw_conn.close()

        # 5. SQLAlchemy ORM UPDATE and DELETE must also be blocked at DB level
        with SessionLocal() as session:
            orm_audit = session.get(AuditOverride, audit_id)
            assert orm_audit is not None
            orm_audit.new_class = "documentation"
            with pytest.raises(DatabaseError, match="append-only: UPDATE is forbidden"):
                session.commit()
            session.rollback()

            orm_audit = session.get(AuditOverride, audit_id)
            assert orm_audit is not None
            session.delete(orm_audit)
            with pytest.raises(DatabaseError, match="append-only: DELETE is forbidden"):
                session.commit()
            session.rollback()

            # 6. Deleting parent IssueRecord via ORM must also fail under FK RESTRICT
            orm_issue = session.get(IssueRecord, issue_id)
            assert orm_issue is not None
            session.delete(orm_issue)
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

            # 7. Confirm original audit record remains intact and unmodified
            verified = session.get(AuditOverride, audit_id)
            assert verified is not None
            assert verified.new_class == "bug"
            assert verified.new_priority == "P1"
            assert verified.reviewer_note_sanitized == "Original immutable note"
    finally:
        engine.dispose()


def test_db_check_constraints_reject_invalid_enums(tmp_path: Path) -> None:
    engine = create_sqlite_engine(tmp_path / "constraints.db")
    try:
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as session:
            bad_issue = IssueRecord(
                repo_full_name="org/repo",
                title_sanitized="t",
                body_sanitized="b",
                body_html_safe="<p>b</p>",
                content_sha256="a" * 64,
                source_type="untrusted_unknown_source",
                review_status="pending",
            )
            session.add(bad_issue)
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()
    finally:
        engine.dispose()


def test_wal_supports_concurrent_reader_during_open_write_transaction(tmp_path: Path) -> None:
    db_file = tmp_path / "wal_concurrency.db"
    engine = create_sqlite_engine(db_file)
    try:
        init_db(engine)
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as seed_session:
            ingest_sanitized_issue(
                seed_session,
                repo_full_name="org/repo",
                title="Initial issue",
                body="Committed body content.",
                source_type="sample_demo",
            )

        # Hold open write transaction on raw conn 1; conn 2 still reads cleanly in WAL
        writer = sqlite3.connect(db_file)
        reader = sqlite3.connect(db_file)
        try:
            writer.execute("BEGIN IMMEDIATE;")
            writer.execute(
                "INSERT INTO webhook_deliveries "
                "(delivery_id, event_type, payload_sha256, received_at) "
                "VALUES (?, ?, ?, ?)",
                (str(uuid.uuid4()), "issues", "b" * 64, "2026-12-15T00:00:00Z"),
            )
            count = reader.execute("SELECT COUNT(*) FROM issues;").fetchone()[0]
            assert count == 1
            writer.commit()
        finally:
            writer.close()
            reader.close()
    finally:
        engine.dispose()


def test_webhook_persistent_replay_protection_across_sessions(tmp_path: Path) -> None:
    db_file = tmp_path / "webhooks.db"
    engine = create_sqlite_engine(db_file)
    secret = "super-secret-hmac-key"
    raw_body = b'{"action":"opened","repository":{"full_name":"org/repo"}}'
    valid_sig = compute_github_signature(secret, raw_body)
    delivery_uuid = str(uuid.uuid4())

    try:
        init_db(engine)
        SessionLocal = create_session_factory(engine)

        # Invalid signature MUST fail closed and MUST NOT insert a delivery record
        with SessionLocal() as s0:
            with pytest.raises(WebhookSignatureError):
                verify_and_record_webhook(
                    s0,
                    secret=secret,
                    raw_body=raw_body,
                    signature_header="sha256=" + "0" * 64,
                    delivery_header=delivery_uuid,
                    event_type="issues",
                )
            assert s0.query(WebhookDelivery).count() == 0

        # First valid delivery succeeds and persists
        with SessionLocal() as s1:
            saved = verify_and_record_webhook(
                s1,
                secret=secret,
                raw_body=raw_body,
                signature_header=valid_sig,
                delivery_header=delivery_uuid,
                event_type="issues",
                repo_full_name="org/repo",
            )
            assert saved.delivery_id == delivery_uuid

        # Replay in a completely fresh session MUST fail with HTTP 409 WebhookReplayError
        with SessionLocal() as s2:
            with pytest.raises(WebhookReplayError) as exc:
                verify_and_record_webhook(
                    s2,
                    secret=secret,
                    raw_body=raw_body,
                    signature_header=valid_sig,
                    delivery_header=delivery_uuid.upper(),
                    event_type="issues",
                    repo_full_name="org/repo",
                )
            assert exc.value.status_code == 409
            assert s2.query(WebhookDelivery).count() == 1
    finally:
        engine.dispose()


def test_human_review_audit_trail_and_sqli_parameterization(tmp_path: Path) -> None:
    engine = create_sqlite_engine(tmp_path / "audit.db")
    try:
        init_db(engine)
        SessionLocal = create_session_factory(engine)

        sqli_title = "'; DROP TABLE issues; --"
        with SessionLocal() as session:
            issue, _ = ingest_sanitized_issue(
                session,
                repo_full_name="org/repo",
                title=sqli_title,
                body="Ambiguous report",
                source_type="api_triage",
            )
            record_triage_prediction(
                session,
                issue_id=issue.id,
                engine_id="m1_tfidf_fallback",
                fallback_active=True,
                primary_class="question",
                probabilities={
                    "bug": 0.30,
                    "feature": 0.25,
                    "documentation": 0.15,
                    "question": 0.30,
                },
                calibrated_confidence=0.30,
                abstained=True,
                abstention_reason="Below confidence gate",
                priority_level="P2",
            )
            detail = get_issue_detail(session, issue.id)
            assert detail is not None
            assert detail.review_status == "needs_human_review"
            assert detail.title_sanitized == sqli_title

            audit = record_human_review(
                session,
                issue_id=issue.id,
                action="override_both",
                previous_class="question",
                new_class="bug",
                previous_priority="P2",
                new_priority="P1",
                reviewer_note="Confirmed crash; ignore ghp_1234567890abcdefghij1234567890abcd",
            )
            assert "ghp_" not in audit.reviewer_note_sanitized
            assert "[REDACTED_GH_TOKEN]" in audit.reviewer_note_sanitized

            refreshed = get_issue_detail(session, issue.id)
            assert refreshed is not None
            assert refreshed.review_status == "overridden"
            assert len(refreshed.audit_overrides) == 1
            assert refreshed.audit_overrides[0].new_class == "bug"
            assert refreshed.audit_overrides[0].new_priority == "P1"

            # Verify table survived SQLi title intact
            total = session.execute(text("SELECT COUNT(*) FROM issues;")).scalar_one()
            assert total == 1
    finally:
        engine.dispose()


def test_purge_sqlite_database_and_cli_purge_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_file = tmp_path / "runtime.db"
    engine = create_sqlite_engine(db_file)
    init_db(engine)
    engine.dispose()

    # Also test purge removes WAL/SHM siblings when present
    wal_file = Path(f"{db_file}-wal")
    shm_file = Path(f"{db_file}-shm")
    wal_file.write_bytes(b"wal")
    shm_file.write_bytes(b"shm")

    removed = purge_sqlite_database(db_file)
    assert len(removed) == 3
    assert not db_file.exists()
    assert not wal_file.exists()
    assert not shm_file.exists()

    # Re-create and test CLI purge-data command
    engine2 = create_sqlite_engine(db_file)
    init_db(engine2)
    engine2.dispose()
    monkeypatch.setenv("TRIAGE_DB_PATH", str(db_file))
    from triage.config import get_settings

    get_settings.cache_clear()
    try:
        rc = cli_main(["purge-data"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "purged"
        assert not db_file.exists()
    finally:
        get_settings.cache_clear()


def test_no_interpolated_sql_in_source_tree() -> None:
    """Static guard ensuring SQLAlchemy text() never receives f-strings or % formatting."""
    src_root = PROJECT_ROOT / "src" / "triage"
    violations: list[str] = []
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                )
                if func_name == "text" and node.args:
                    first_arg = node.args[0]
                    if isinstance(first_arg, (ast.JoinedStr, ast.BinOp)):
                        violations.append(f"{py_file}:{node.lineno}")
    assert not violations, f"Interpolated SQL passed to text(): {violations}"
