"""Schema Pydantic v2 cho toàn bộ REST & WebSocket API (Step 7)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.security_hygiene import (
    mask_secret_token,
    mask_stream_uri,
    sanitize_text_credentials,
)

ModelKeyLiteral = Literal["rf_detr", "d_fine", "rt_detr_v2", "yolo26"]
InferenceBackendLiteral = Literal["auto", "pytorch", "onnxruntime", "openvino"]
Point2DInt = Annotated[list[int], Field(min_length=2, max_length=2)]
SAFE_CODE_PATTERN = r"^[A-Za-z0-9_-]+$"


def _validate_non_degenerate_line(pts: list[list[int]], label: str) -> list[list[int]]:
    if len(pts) != 2 or len(pts[0]) != 2 or len(pts[1]) != 2:
        raise ValueError(f"{label} phải là đúng 2 điểm tọa độ [[x1, y1], [x2, y2]].")
    if pts[0] == pts[1]:
        raise ValueError(f"{label} không được trùng 2 đầu mút ({pts[0]}).")
    return pts


# ---------------------------------------------------------------------------
# 1. Stations & Cameras
# ---------------------------------------------------------------------------
class StationCreate(BaseModel):
    station_code: str = Field(min_length=2, max_length=64, pattern=SAFE_CODE_PATTERN)
    name: str = Field(min_length=2, max_length=128)
    location: str | None = Field(default=None, max_length=256)
    description: str | None = None


class StationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    station_code: str
    name: str
    location: str | None = None
    description: str | None = None
    created_at: datetime


class CameraCreate(BaseModel):
    station_id: str
    camera_code: str = Field(min_length=2, max_length=64, pattern=SAFE_CODE_PATTERN)
    name: str = Field(min_length=2, max_length=128)
    stream_uri: str = Field(min_length=1, max_length=1024)
    source_type: str = Field(default="video_file", max_length=32)
    fps_nominal: float = Field(default=25.0, gt=0.0, le=240.0)
    frame_width: int = Field(default=1280, gt=0, le=7680)
    frame_height: int = Field(default=720, gt=0, le=4320)
    is_active: bool = True


class CameraUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=128)
    stream_uri: str | None = Field(default=None, min_length=1, max_length=1024)
    source_type: str | None = Field(default=None, max_length=32)
    fps_nominal: float | None = Field(default=None, gt=0.0, le=240.0)
    frame_width: int | None = Field(default=None, gt=0, le=7680)
    frame_height: int | None = Field(default=None, gt=0, le=4320)
    is_active: bool | None = None


class CameraRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    station_id: str
    camera_code: str
    name: str
    stream_uri: str
    source_type: str
    fps_nominal: float
    frame_width: int
    frame_height: int
    is_active: bool
    created_at: datetime

    @field_validator("stream_uri", mode="before")
    @classmethod
    def redact_credentials(cls, value: str) -> str:
        """Luôn che mật khẩu RTSP/HTTP trước khi serialize ra API response."""
        return mask_stream_uri(value)


# ---------------------------------------------------------------------------
# 2. Counting Lines (Two-Gate Virtual Loop)
# ---------------------------------------------------------------------------
class CountingLineCreate(BaseModel):
    line_code: str = Field(
        default="virtual_loop_01",
        min_length=2,
        max_length=64,
        pattern=SAFE_CODE_PATTERN,
    )
    name: str = Field(default="Vòng Từ Ảo 2 Cổng", min_length=2, max_length=128)
    direction_name: str = Field(default="inbound_north_to_south", min_length=2, max_length=64)
    outbound_direction_name: str = Field(
        default="outbound_south_to_north",
        min_length=2,
        max_length=64,
    )
    bidirectional: bool = True
    entry_line: list[Point2DInt] = Field(min_length=2, max_length=2)
    exit_line: list[Point2DInt] = Field(min_length=2, max_length=2)
    ref_width: int = Field(default=1280, gt=0, le=7680)
    ref_height: int = Field(default=720, gt=0, le=4320)
    is_active: bool = True

    @model_validator(mode="after")
    def validate_geometry(self) -> CountingLineCreate:
        _validate_non_degenerate_line(self.entry_line, "entry_line")
        _validate_non_degenerate_line(self.exit_line, "exit_line")
        return self


class CountingLineUpdate(BaseModel):
    line_code: str = Field(
        default="virtual_loop_01",
        min_length=2,
        max_length=64,
        pattern=SAFE_CODE_PATTERN,
    )
    name: str | None = Field(default=None, min_length=2, max_length=128)
    direction_name: str | None = Field(default=None, min_length=2, max_length=64)
    outbound_direction_name: str | None = Field(default=None, min_length=2, max_length=64)
    bidirectional: bool | None = None
    entry_line: list[Point2DInt] = Field(min_length=2, max_length=2)
    exit_line: list[Point2DInt] = Field(min_length=2, max_length=2)
    ref_width: int = Field(default=1280, gt=0, le=7680)
    ref_height: int = Field(default=720, gt=0, le=4320)
    is_active: bool = True

    @model_validator(mode="after")
    def validate_geometry(self) -> CountingLineUpdate:
        _validate_non_degenerate_line(self.entry_line, "entry_line")
        _validate_non_degenerate_line(self.exit_line, "exit_line")
        return self


class CountingLineRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: str
    camera_id: str
    line_code: str
    name: str
    direction_name: str
    outbound_direction_name: str
    bidirectional: bool
    entry_line: list[list[int]] = Field(validation_alias="entry_line_json")
    exit_line: list[list[int]] = Field(validation_alias="exit_line_json")
    ref_width: int
    ref_height: int
    is_active: bool
    updated_at: datetime


# ---------------------------------------------------------------------------
# 3. Inference Jobs & Video Uploads
# ---------------------------------------------------------------------------
class UploadVideoResponse(BaseModel):
    filename: str
    saved_path: str
    size_bytes: int
    content_type: str


class JobStartRequest(BaseModel):
    camera_id: str
    model_key: ModelKeyLiteral
    variant: str = Field(default="nano", max_length=32)
    inference_backend: InferenceBackendLiteral = "auto"
    weights_path: str | None = Field(default=None, max_length=512)
    coco_to_vn6: bool = True
    conf_threshold: float = Field(default=0.25, gt=0.0, lt=1.0)
    video_path: str | None = Field(default=None, max_length=512)
    max_frames: int | None = Field(default=None, ge=1)
    line_id: str | None = None


class ModelRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    camera_id: str
    line_id: str | None = None
    model_key: str
    variant: str
    inference_backend: InferenceBackendLiteral = "auto"
    weights_path: str | None = None
    coco_to_vn6: bool
    conf_threshold: float
    video_path: str | None = None
    max_frames: int | None = None
    status: str
    pid: int | None = None
    total_frames: int
    processed_frames: int
    avg_detector_fps: float
    avg_e2e_fps: float
    error_message: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime

    @field_validator("video_path", mode="before")
    @classmethod
    def redact_video_path_credentials(cls, value: str | None) -> str | None:
        """Che credentials nếu `video_path` là đường dẫn stream RTSP/HTTP."""
        if value is None:
            return None
        return mask_stream_uri(value)

    @field_validator("error_message", mode="before")
    @classmethod
    def redact_error_credentials(cls, value: str | None) -> str | None:
        """Che credentials nhúng trong thông báo lỗi trước khi trả về API."""
        if value is None:
            return None
        return sanitize_text_credentials(value)


class RegisteredWeightRead(BaseModel):
    model_key: ModelKeyLiteral
    display_name: str
    license: str
    commercial_safe: bool
    recipe_id: str
    epochs: int
    val_f1: float
    val_precision: float | None = None
    val_recall: float | None = None
    golden_map50: float | None = None
    cpu_best_fps: float | None = None
    gpu_fps: float | None = None
    best_conf: float
    weights_path: str
    coco_to_vn6: bool = False
    available: bool = True


# ---------------------------------------------------------------------------
# 4. Analytics, Events & Health Telemetry
# ---------------------------------------------------------------------------
class AnalyticsSummaryResponse(BaseModel):
    camera_id: str | None = None
    run_id: str | None = None
    total_count: int
    counts_by_direction: dict[str, int]
    counts_by_class: dict[str, int]
    counts_by_direction_and_class: dict[str, dict[str, int]]
    avg_confidence: float


class Timeseries5mRow(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    bucket_start_utc: datetime
    camera_id: str
    line_id: str
    direction: str
    vehicle_class: str
    run_id: str
    vehicle_count: int
    avg_confidence: float


class CrossingEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    crossed_at: datetime
    camera_id: str
    run_id: str
    line_id: str
    track_id: int
    class_id: int
    vehicle_class: str
    direction: str
    confidence: float
    frame_idx: int
    pts_ms: float
    anchor_x: float
    anchor_y: float
    dwell_ms: float
    snapshot_path: str | None = None
    snapshot_url: str | None = None
    ocr_tag: str | None = None

    @model_validator(mode="after")
    def populate_snapshot_url(self) -> CrossingEventRead:
        if self.snapshot_path and not self.snapshot_url:
            self.snapshot_url = f"/api/v1/analytics/events/{self.id}/snapshot"
        return self


class PaginatedEventsResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[CrossingEventRead]


class SystemHealthLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    logged_at: datetime
    camera_id: str | None = None
    run_id: str | None = None
    fps_detector: float
    fps_e2e: float
    gpu_mem_mb: float
    dropped_frames: int
    status: str
    message: str | None = None

    @field_validator("message", mode="before")
    @classmethod
    def redact_message_credentials(cls, value: str | None) -> str | None:
        """Che credentials nếu log chứa URI stream."""
        if value is None:
            return None
        return sanitize_text_credentials(value)


class HealthCheckResponse(BaseModel):
    status: str
    db_dialect: str
    sqlite_journal_mode: str | None = None
    cuda_available: bool
    gpu_name: str | None = None
    gpu_total_vram_mb: float | None = None
    auth_enabled: bool = False
    privacy_blur_enabled: bool = False
    model_catalog: list[dict[str, Any]]
    active_workers: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# 5. Authentication & Security Audit Status (Step 9)
# ---------------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class AuthUserRead(BaseModel):
    username: str
    role: str
    auth_enabled: bool
    auth_method: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: AuthUserRead


class SecurityStatusResponse(BaseModel):
    auth_enabled: bool
    fernet_encryption_active: bool
    privacy_blur_enabled: bool
    allow_private_lan_rtsp: bool
    rate_limit_rpm: int
    auth_rate_limit_rpm: int
    env_mode: str


# ---------------------------------------------------------------------------
# 6. Phase 4 Surveillance Alerts & Evidence Retention
# ---------------------------------------------------------------------------
class AlertRuleUpdate(BaseModel):
    enabled: bool | None = None
    popup_enabled: bool | None = None
    sound_enabled: bool | None = None
    filter_classes: list[str] | None = None
    filter_directions: list[str] | None = None
    telegram_enabled: bool | None = None
    telegram_bot_token: str | None = Field(default=None, max_length=512)
    clear_telegram_token: bool = False
    telegram_chat_id: str | None = Field(default=None, max_length=128)
    webhook_enabled: bool | None = None
    webhook_url: str | None = Field(default=None, max_length=1024)
    snapshot_retention_days: int | None = Field(default=None, ge=0, le=3650)
    cooldown_s: float | None = Field(default=None, ge=0.0, le=3600.0)


class AlertRuleRead(BaseModel):
    id: str | None = None
    camera_id: str | None = None
    enabled: bool = True
    popup_enabled: bool = True
    sound_enabled: bool = True
    filter_classes: list[str] = Field(default_factory=list)
    filter_directions: list[str] = Field(default_factory=list)
    telegram_enabled: bool = False
    telegram_token_masked: str | None = None
    telegram_token_configured: bool = False
    telegram_chat_id: str | None = None
    webhook_enabled: bool = False
    webhook_url: str | None = None
    snapshot_retention_days: int = 7
    cooldown_s: float = 2.0
    updated_at: datetime | None = None

    @classmethod
    def from_orm_rule(cls, rule: Any, *, camera_id: str | None = None) -> AlertRuleRead:
        if rule is None:
            return cls(camera_id=camera_id)
        masked_token = mask_secret_token(rule.telegram_bot_token)
        webhook_masked = mask_stream_uri(rule.webhook_url) if rule.webhook_url else None
        return cls(
            id=rule.id,
            camera_id=rule.camera_id,
            enabled=bool(rule.enabled),
            popup_enabled=bool(rule.popup_enabled),
            sound_enabled=bool(rule.sound_enabled),
            filter_classes=list(rule.filter_classes_json or []),
            filter_directions=list(rule.filter_directions_json or []),
            telegram_enabled=bool(rule.telegram_enabled),
            telegram_token_masked=masked_token,
            telegram_token_configured=bool(masked_token),
            telegram_chat_id=rule.telegram_chat_id,
            webhook_enabled=bool(rule.webhook_enabled),
            webhook_url=webhook_masked,
            snapshot_retention_days=int(rule.snapshot_retention_days),
            cooldown_s=float(rule.cooldown_s),
            updated_at=rule.updated_at,
        )


class AlertChannelTestResult(BaseModel):
    sent: bool
    detail: str


class AlertTestRequest(BaseModel):
    camera_id: str | None = None


class AlertTestResponse(BaseModel):
    camera_id: str | None = None
    telegram: AlertChannelTestResult
    webhook: AlertChannelTestResult


class PruneSnapshotsResponse(BaseModel):
    retention_days: int
    deleted_files: int
    freed_bytes: int
