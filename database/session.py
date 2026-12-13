"""Quản lý kết nối CSDL (SQLAlchemy 2.0) hỗ trợ SQLite WAL & PostgreSQL/TimescaleDB.

Tự động kích hoạt bộ PRAGMA chuẩn sản xuất trên mỗi kết nối SQLite:
- `journal_mode=WAL`: cho phép đọc/ghi đồng thời giữa Worker và FastAPI.
- `busy_timeout=10000`: chờ tối đa 10s khi có lock ngắn hạn thay vì văng lỗi ngay.
- `foreign_keys=ON`: cưỡng chế toàn vẹn khóa ngoại.
- `synchronous=NORMAL`: tối ưu tốc độ ghi an toàn trong chế độ WAL.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

from fastapi import Request
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from vn_traffic.config import get_project_root


def get_database_url(database_url: str | None = None, project_root: Path | None = None) -> str:
    """Xác định chuỗi kết nối DB từ tham số, biến môi trường `DATABASE_URL` hoặc SQLite mặc định."""
    url = database_url or os.environ.get("DATABASE_URL")
    if not url:
        root = Path(project_root).resolve() if project_root is not None else get_project_root()
        db_path = (root / "data" / "vn_traffic.db").resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"

    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        raw_path = url[len("sqlite:///") :]
        if raw_path and not raw_path.startswith(":"):
            Path(raw_path).resolve().parent.mkdir(parents=True, exist_ok=True)
    return url


def _attach_sqlite_pragmas(engine: Engine) -> None:
    """Gắn event listener bật WAL mode, busy_timeout và foreign_keys cho mọi kết nối SQLite."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA busy_timeout=10000;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
        finally:
            cursor.close()


def create_db_engine(database_url: str | None = None, echo: bool = False) -> Engine:
    """Tạo SQLAlchemy Engine với cấu hình tối ưu cho SQLite WAL hoặc PostgreSQL/TimescaleDB."""
    resolved_url = get_database_url(database_url)
    if resolved_url.startswith("sqlite"):
        engine = create_engine(
            resolved_url,
            echo=echo,
            future=True,
            connect_args={"check_same_thread": False, "timeout": 30},
        )
        _attach_sqlite_pragmas(engine)
        return engine

    return create_engine(
        resolved_url,
        echo=echo,
        future=True,
        pool_pre_ping=True,
    )


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Tạo factory sinh Session chuẩn SQLAlchemy 2.0."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


_SQLITE_PHASE4_COLUMN_MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("crossing_events", "snapshot_path", "VARCHAR(512)"),
    ("crossing_events", "ocr_tag", "VARCHAR(32)"),
    ("model_runs", "inference_backend", "VARCHAR(32) NOT NULL DEFAULT 'auto'"),
)


def _auto_migrate_sqlite_columns(engine: Engine) -> None:
    """Bổ sung an toàn & idempotent các cột Phase 4 cho file SQLite cũ trên đĩa."""
    if engine.dialect.name != "sqlite":
        return

    with engine.begin() as conn:
        for table_name, column_name, col_ddl in _SQLITE_PHASE4_COLUMN_MIGRATIONS:
            rows = conn.execute(text(f"PRAGMA table_info({table_name});")).fetchall()
            if not rows:
                continue
            existing_cols = {str(row[1]) for row in rows}
            if column_name not in existing_cols:
                conn.execute(
                    text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {col_ddl};")
                )


def init_db(engine: Engine) -> None:
    """Khởi tạo schema toàn bộ bảng từ ORM Metadata (idempotent `CREATE TABLE IF NOT EXISTS`)."""
    from database.models import Base

    Base.metadata.create_all(bind=engine)
    _auto_migrate_sqlite_columns(engine)


def get_db(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency cung cấp SQLAlchemy Session theo vòng đời request."""
    session_factory: sessionmaker[Session] = request.app.state.session_factory
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
