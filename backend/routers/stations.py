"""Router quản lý Trạm thu phí, Camera (mask credentials), Vạch đếm Two-Gate & Snapshot."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import cv2
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.schemas import (
    CameraCreate,
    CameraRead,
    CameraUpdate,
    CountingLineCreate,
    CountingLineRead,
    CountingLineUpdate,
    StationCreate,
    StationRead,
)
from backend.security import require_role
from backend.security_hygiene import (
    ALLOWED_NETWORK_SCHEMES,
    sanitize_text_credentials,
    validate_stream_or_video_source,
)
from database.models import Camera, CountingLine, Station
from database.session import get_db
from vn_traffic.privacy import anonymize_vehicle_regions, is_privacy_blur_enabled

router = APIRouter(prefix="/api/v1", tags=["Stations & Cameras"])


def _resolve_local_path(raw_uri: str, project_root: Path) -> Path | None:
    if "://" in raw_uri:
        scheme = raw_uri.split("://", 1)[0].strip().lower()
        if scheme in ALLOWED_NETWORK_SCHEMES or scheme == "webcam":
            return None
    p = Path(raw_uri)
    if not p.is_absolute():
        p = (project_root / p).resolve()
    return p


@router.get(
    "/stations",
    response_model=list[StationRead],
    dependencies=[Depends(require_role("auditor"))],
)
def list_stations(db: Annotated[Session, Depends(get_db)]) -> list[Station]:
    """Liệt kê toàn bộ trạm thu phí / điểm giám sát."""
    return list(db.scalars(select(Station).order_by(Station.created_at.asc())).all())


@router.post(
    "/stations",
    response_model=StationRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("admin"))],
)
def create_station(
    payload: StationCreate,
    db: Annotated[Session, Depends(get_db)],
) -> Station:
    """Tạo trạm giám sát mới."""
    existing = db.scalar(select(Station).where(Station.station_code == payload.station_code))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"station_code '{payload.station_code}' đã tồn tại.",
        )
    station = Station(
        station_code=payload.station_code,
        name=payload.name,
        location=payload.location,
        description=payload.description,
    )
    db.add(station)
    db.commit()
    db.refresh(station)
    return station


@router.get(
    "/cameras",
    response_model=list[CameraRead],
    dependencies=[Depends(require_role("auditor"))],
)
def list_cameras(
    db: Annotated[Session, Depends(get_db)],
    station_id: str | None = None,
) -> list[Camera]:
    """Liệt kê camera (luôn che mật khẩu RTSP/HTTP qua `CameraRead`)."""
    stmt = select(Camera).order_by(Camera.created_at.asc())
    if station_id:
        stmt = stmt.where(Camera.station_id == station_id)
    return list(db.scalars(stmt).all())


@router.post(
    "/cameras",
    response_model=CameraRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("admin"))],
)
def create_camera(
    payload: CameraCreate,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> Camera:
    """Đăng ký camera mới thuộc một trạm (kiểm tra allowlist URI/path)."""
    station = db.get(Station, payload.station_id)
    if station is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy station_id='{payload.station_id}'.",
        )
    existing = db.scalar(select(Camera).where(Camera.camera_code == payload.camera_code))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"camera_code '{payload.camera_code}' đã tồn tại.",
        )

    project_root: Path = request.app.state.project_root
    try:
        validated_uri = validate_stream_or_video_source(
            payload.stream_uri,
            allowed_local_dirs=[project_root / "data" / "raw"],
            base_dir=project_root,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sanitize_text_credentials(str(exc)),
        ) from exc

    camera = Camera(
        station_id=payload.station_id,
        camera_code=payload.camera_code,
        name=payload.name,
        stream_uri=validated_uri,
        source_type=payload.source_type,
        fps_nominal=payload.fps_nominal,
        frame_width=payload.frame_width,
        frame_height=payload.frame_height,
        is_active=payload.is_active,
    )
    db.add(camera)
    db.commit()
    db.refresh(camera)
    return camera


@router.patch(
    "/cameras/{camera_id}",
    response_model=CameraRead,
    dependencies=[Depends(require_role("admin"))],
)
def update_camera(
    camera_id: str,
    payload: CameraUpdate,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> Camera:
    """Cập nhật thông số camera (kiểm tra allowlist nếu đổi `stream_uri`)."""
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy camera_id='{camera_id}'.",
        )
    update_data = payload.model_dump(exclude_unset=True)
    null_fields = [k for k, v in update_data.items() if v is None]
    if null_fields:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Các trường cập nhật camera không được mang giá trị null: {null_fields}",
        )
    if "stream_uri" in update_data and update_data["stream_uri"] is not None:
        project_root: Path = request.app.state.project_root
        try:
            update_data["stream_uri"] = validate_stream_or_video_source(
                update_data["stream_uri"],
                allowed_local_dirs=[project_root / "data" / "raw"],
                base_dir=project_root,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=sanitize_text_credentials(str(exc)),
            ) from exc

    for field_name, val in update_data.items():
        setattr(camera, field_name, val)
    db.commit()
    db.refresh(camera)
    return camera


@router.get(
    "/cameras/{camera_id}/lines",
    response_model=list[CountingLineRead],
    dependencies=[Depends(require_role("auditor"))],
)
def list_counting_lines(
    camera_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> list[CountingLine]:
    """Liệt kê cấu hình vòng từ ảo Two-Gate của camera."""
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy camera_id='{camera_id}'.",
        )
    stmt = (
        select(CountingLine)
        .where(CountingLine.camera_id == camera_id)
        .order_by(CountingLine.updated_at.desc())
    )
    return list(db.scalars(stmt).all())


@router.post(
    "/cameras/{camera_id}/lines",
    response_model=CountingLineRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("operator"))],
)
def create_counting_line(
    camera_id: str,
    payload: CountingLineCreate,
    db: Annotated[Session, Depends(get_db)],
) -> CountingLine:
    """Tạo mới cấu hình Two-Gate Virtual Loop cho camera."""
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy camera_id='{camera_id}'.",
        )
    existing = db.scalar(
        select(CountingLine).where(
            CountingLine.camera_id == camera_id,
            CountingLine.line_code == payload.line_code,
        )
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"line_code '{payload.line_code}' đã tồn tại trên camera này.",
        )
    line = CountingLine(
        camera_id=camera_id,
        line_code=payload.line_code,
        name=payload.name,
        direction_name=payload.direction_name,
        outbound_direction_name=payload.outbound_direction_name,
        bidirectional=payload.bidirectional,
        entry_line_json=payload.entry_line,
        exit_line_json=payload.exit_line,
        ref_width=payload.ref_width,
        ref_height=payload.ref_height,
        is_active=payload.is_active,
        updated_at=datetime.now(UTC),
    )
    db.add(line)
    db.commit()
    db.refresh(line)
    return line


@router.put(
    "/cameras/{camera_id}/lines",
    response_model=CountingLineRead,
    dependencies=[Depends(require_role("operator"))],
)
def upsert_counting_line(
    camera_id: str,
    payload: CountingLineUpdate,
    db: Annotated[Session, Depends(get_db)],
) -> CountingLine:
    """Cập nhật (hoặc tạo mới nếu chưa có) tọa độ Two-Gate Entry/Exit Line cho camera."""
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy camera_id='{camera_id}'.",
        )
    line = db.scalar(
        select(CountingLine).where(
            CountingLine.camera_id == camera_id,
            CountingLine.line_code == payload.line_code,
        )
    )
    if line is None:
        line = CountingLine(
            camera_id=camera_id,
            line_code=payload.line_code,
            name=payload.name or "Vòng Từ Ảo 2 Cổng",
            direction_name=payload.direction_name or "inbound_north_to_south",
            outbound_direction_name=payload.outbound_direction_name or "outbound_south_to_north",
            bidirectional=True if payload.bidirectional is None else payload.bidirectional,
            entry_line_json=payload.entry_line,
            exit_line_json=payload.exit_line,
            ref_width=payload.ref_width,
            ref_height=payload.ref_height,
            is_active=payload.is_active,
            updated_at=datetime.now(UTC),
        )
        db.add(line)
    else:
        if payload.name is not None:
            line.name = payload.name
        if payload.direction_name is not None:
            line.direction_name = payload.direction_name
        if payload.outbound_direction_name is not None:
            line.outbound_direction_name = payload.outbound_direction_name
        if payload.bidirectional is not None:
            line.bidirectional = payload.bidirectional
        line.entry_line_json = payload.entry_line
        line.exit_line_json = payload.exit_line
        line.ref_width = payload.ref_width
        line.ref_height = payload.ref_height
        line.is_active = payload.is_active
        line.updated_at = datetime.now(UTC)

    db.commit()
    db.refresh(line)
    return line


@router.get(
    "/cameras/{camera_id}/snapshot",
    dependencies=[Depends(require_role("auditor"))],
)
def get_camera_snapshot(
    camera_id: str,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    """Trả về ảnh JPEG mới nhất từ worker preview hoặc khung hình đầu của video nguồn."""
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy camera_id='{camera_id}'.",
        )

    project_root: Path = request.app.state.project_root
    exports_dir = (project_root / "reports" / "exports").resolve()
    preview_path = (exports_dir / f"live_preview_{camera.camera_code}.jpg").resolve()
    if not preview_path.is_relative_to(exports_dir):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mã camera_code không hợp lệ cho đường dẫn snapshot.",
        )
    if preview_path.is_file():
        return Response(content=preview_path.read_bytes(), media_type="image/jpeg")

    try:
        validated_uri = validate_stream_or_video_source(
            camera.stream_uri,
            allowed_local_dirs=[project_root / "data" / "raw"],
            base_dir=project_root,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sanitize_text_credentials(str(exc)),
        ) from exc

    local_src = _resolve_local_path(validated_uri, project_root)
    if local_src is not None and local_src.is_file():
        cap = cv2.VideoCapture(str(local_src))
        try:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
        finally:
            cap.release()
        if ok and frame is not None:
            if is_privacy_blur_enabled(getattr(request.app.state, "privacy_blur", None)):
                frame = anonymize_vehicle_regions(frame, blur_upper_band_ratio=0.18)
            encoded_ok, buf = cv2.imencode(".jpg", frame)
            if encoded_ok:
                return Response(content=buf.tobytes(), media_type="image/jpeg")

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Không có ảnh snapshot hoặc nguồn video hợp lệ cho camera '{camera.camera_code}'.",
    )
