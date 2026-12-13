"""Định nghĩa 8 bảng ORM SQLAlchemy 2.0 cho hệ thống đếm xe & giám sát trạm thu phí VN-6.

Thiết kế khóa chính tổng hợp (Composite Primary Key) tương thích 100% giữa:
- SQLite WAL (chạy local/dev với `id` UUID string)
- PostgreSQL + TimescaleDB (nâng cấp hypertable theo cột thời gian UTC mà không gãy migration):
  1. `stations`
  2. `cameras`
  3. `counting_lines`
  4. `model_runs`
  5. `crossing_events` — PK `(id, crossed_at)` & Unique `(camera_id, run_id, line_id, track_id, crossed_at)`
  6. `count_aggregates_5m` — PK `(bucket_start_utc, camera_id, line_id, direction, vehicle_class, run_id)`
  7. `system_health_logs` — PK `(id, logged_at)`
  8. `alert_rules` — cấu hình cảnh báo Pop-up/Audio/Telegram/Webhook & lưu trữ ảnh bằng chứng
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from backend.security import decrypt_stream_uri, encrypt_stream_uri


def utc_now() -> datetime:
    """Trả về mốc thời gian UTC hiện tại (timezone-aware)."""
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """Kiểu DateTime(timezone=True) chuẩn hóa UTC khi đọc/ghi trên cả SQLite và PostgreSQL."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class EncryptedStreamURI(TypeDecorator[str]):
    """Tự động mã hóa/giải mã Fernet cho cột `cameras.stream_uri` khi có khóa hoạt động."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: str | None, dialect: Any) -> str | None:
        if value is None:
            return None
        return encrypt_stream_uri(value)

    def process_result_value(self, value: str | None, dialect: Any) -> str | None:
        if value is None:
            return None
        return decrypt_stream_uri(value)


class Base(DeclarativeBase):
    """Lớp cơ sở ORM cho toàn bộ schema `vn_toll_vehicle_counting`."""


class Station(Base):
    """Thông tin trạm thu phí / nút giao thông."""

    __tablename__ = "stations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    station_code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    location: Mapped[str | None] = mapped_column(String(256), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, nullable=False)

    cameras: Mapped[list[Camera]] = relationship(
        back_populates="station",
        cascade="all, delete-orphan",
    )


class Camera(Base):
    """Thông tin luồng camera/video thuộc trạm."""

    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    station_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("stations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    camera_code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    stream_uri: Mapped[str] = mapped_column(EncryptedStreamURI(), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="video_file", nullable=False)
    fps_nominal: Mapped[float] = mapped_column(Float, default=25.0, nullable=False)
    frame_width: Mapped[int] = mapped_column(Integer, default=1280, nullable=False)
    frame_height: Mapped[int] = mapped_column(Integer, default=720, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, nullable=False)

    station: Mapped[Station] = relationship(back_populates="cameras")
    counting_lines: Mapped[list[CountingLine]] = relationship(
        back_populates="camera",
        cascade="all, delete-orphan",
    )
    model_runs: Mapped[list[ModelRun]] = relationship(
        back_populates="camera",
        cascade="all, delete-orphan",
    )


class CountingLine(Base):
    """Cấu hình Two-Gate Virtual Loop (Entry Gate & Exit Gate) gắn với từng camera."""

    __tablename__ = "counting_lines"
    __table_args__ = (
        UniqueConstraint("camera_id", "line_code", name="uq_counting_lines_camera_line"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    camera_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    line_code: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    direction_name: Mapped[str] = mapped_column(
        String(64),
        default="inbound_north_to_south",
        nullable=False,
    )
    outbound_direction_name: Mapped[str] = mapped_column(
        String(64),
        default="outbound_south_to_north",
        nullable=False,
    )
    bidirectional: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    entry_line_json: Mapped[list[list[int]]] = mapped_column(JSON, nullable=False)
    exit_line_json: Mapped[list[list[int]]] = mapped_column(JSON, nullable=False)
    ref_width: Mapped[int] = mapped_column(Integer, default=1280, nullable=False)
    ref_height: Mapped[int] = mapped_column(Integer, default=720, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    camera: Mapped[Camera] = relationship(back_populates="counting_lines")


class ModelRun(Base):
    """Lần chạy suy luận độc lập trong Worker process cho 1 trong 4 mô hình benchmark."""

    __tablename__ = "model_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    camera_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    line_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("counting_lines.id", ondelete="SET NULL"),
        nullable=True,
    )
    model_key: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    variant: Mapped[str] = mapped_column(String(32), default="nano", nullable=False)
    inference_backend: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    weights_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    coco_to_vn6: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    conf_threshold: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    video_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    max_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)
    pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    processed_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    avg_detector_fps: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_e2e_fps: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, nullable=False)

    camera: Mapped[Camera] = relationship(back_populates="model_runs")


class CrossingEvent(Base):
    """Sự kiện xe qua Two-Gate Virtual Loop (khóa chính tổng hợp sẵn sàng TimescaleDB)."""

    __tablename__ = "crossing_events"
    __table_args__ = (
        UniqueConstraint(
            "camera_id",
            "run_id",
            "line_id",
            "track_id",
            "crossed_at",
            name="uq_crossing_events_idempotency",
        ),
        Index("ix_crossing_events_camera_crossed_at", "camera_id", "crossed_at"),
        Index("ix_crossing_events_run_crossed_at", "run_id", "crossed_at"),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    crossed_at: Mapped[datetime] = mapped_column(UTCDateTime, primary_key=True, nullable=False)
    camera_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("model_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    line_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    vehicle_class: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    direction: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    frame_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    pts_ms: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_x: Mapped[float] = mapped_column(Float, nullable=False)
    anchor_y: Mapped[float] = mapped_column(Float, nullable=False)
    dwell_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    snapshot_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    ocr_tag: Mapped[str | None] = mapped_column(String(32), nullable=True)


class CountAggregate5m(Base):
    """Bảng tổng hợp lưu lượng theo cửa sổ 5 phút chuẩn Stream PTS / UTC."""

    __tablename__ = "count_aggregates_5m"
    __table_args__ = (
        Index("ix_count_aggregates_5m_cam_bucket", "camera_id", "bucket_start_utc"),
    )

    bucket_start_utc: Mapped[datetime] = mapped_column(UTCDateTime, primary_key=True, nullable=False)
    camera_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        primary_key=True,
        nullable=False,
    )
    line_id: Mapped[str] = mapped_column(String(64), primary_key=True, nullable=False)
    direction: Mapped[str] = mapped_column(String(64), primary_key=True, nullable=False)
    vehicle_class: Mapped[str] = mapped_column(String(32), primary_key=True, nullable=False)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("model_runs.id", ondelete="CASCADE"),
        primary_key=True,
        nullable=False,
    )
    vehicle_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    avg_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )


class SystemHealthLog(Base):
    """Nhật ký telemetry hiệu năng Worker (FPS, GPU VRAM, dropped_frames)."""

    __tablename__ = "system_health_logs"
    __table_args__ = (
        Index("ix_system_health_logs_cam_logged", "camera_id", "logged_at"),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    logged_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        primary_key=True,
        default=utc_now,
        nullable=False,
    )
    camera_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("cameras.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("model_runs.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    fps_detector: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    fps_e2e: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    gpu_mem_mb: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    dropped_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="healthy", nullable=False)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)


class AlertRule(Base):
    """Cấu hình cảnh báo realtime (Pop-up, âm thanh, Telegram Bot, Webhook) theo camera hoặc toàn cục."""

    __tablename__ = "alert_rules"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    camera_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("cameras.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=True,
    )
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    popup_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    sound_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    filter_classes_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    filter_directions_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    telegram_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    telegram_bot_token: Mapped[str | None] = mapped_column(EncryptedStreamURI(), nullable=True)
    telegram_chat_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    webhook_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    webhook_url: Mapped[str | None] = mapped_column(EncryptedStreamURI(), nullable=True)
    snapshot_retention_days: Mapped[int] = mapped_column(Integer, default=7, nullable=False)
    cooldown_s: Mapped[float] = mapped_column(Float, default=2.0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )
