"""SQLAlchemy 2.0 SQLite WAL engine configuration and lifecycle utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from triage.db.models import Base

DEFAULT_BUSY_TIMEOUT_MS = 5000


def create_sqlite_engine(
    db_path: Path | str,
    *,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    echo: bool = False,
) -> Engine:
    """Create a SQLAlchemy 2.0 Engine configured for SQLite WAL, foreign keys, and busy timeout."""
    if str(db_path) == ":memory:":
        url = URL.create("sqlite", database=":memory:")
    else:
        resolved = Path(db_path).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        url = URL.create("sqlite", database=str(resolved))

    engine = create_engine(
        url,
        echo=echo,
        future=True,
        connect_args={"timeout": max(1.0, busy_timeout_ms / 1000.0)},
    )

    @event.listens_for(engine, "connect")
    def _configure_sqlite_connection(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA recursive_triggers=ON;")
            cursor.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
            cursor.execute("PRAGMA synchronous=NORMAL;")
        finally:
            cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create all ORM tables, constraints, and append-only audit triggers idempotently."""
    Base.metadata.create_all(bind=engine)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a SQLAlchemy 2.0 sessionmaker bound to `engine`."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def verify_sqlite_pragmas(engine: Engine) -> dict[str, str | int]:
    """Inspect active SQLite PRAGMA settings on a live connection."""
    with engine.connect() as conn:
        journal_mode = str(conn.execute(text("PRAGMA journal_mode;")).scalar_one()).lower()
        foreign_keys = int(conn.execute(text("PRAGMA foreign_keys;")).scalar_one())
        recursive_triggers = int(conn.execute(text("PRAGMA recursive_triggers;")).scalar_one())
        busy_timeout = int(conn.execute(text("PRAGMA busy_timeout;")).scalar_one())
        synchronous = int(conn.execute(text("PRAGMA synchronous;")).scalar_one())
    return {
        "journal_mode": journal_mode,
        "foreign_keys": foreign_keys,
        "recursive_triggers": recursive_triggers,
        "busy_timeout": busy_timeout,
        "synchronous": synchronous,
    }


def purge_sqlite_database(db_path: Path) -> list[Path]:
    """Delete local SQLite database and associated WAL/SHM files (Blueprint C6 `purge-data`)."""
    resolved = db_path.resolve()
    candidates = [
        resolved,
        Path(f"{resolved}-wal"),
        Path(f"{resolved}-shm"),
    ]
    removed: list[Path] = []
    for candidate in candidates:
        if candidate.exists():
            candidate.unlink()
            removed.append(candidate)
    return removed
