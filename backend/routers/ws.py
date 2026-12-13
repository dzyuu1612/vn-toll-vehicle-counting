"""Router WebSocket đẩy telemetry live (counts, recent events, FPS/VRAM) cho từng camera."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.routers.analytics import VN6_CLASSES
from backend.security import authenticate_websocket
from database.models import Camera, CrossingEvent, ModelRun, SystemHealthLog

router = APIRouter(tags=["WebSocket Live Telemetry"])


def _build_live_payload_sync(
    session_factory: sessionmaker[Session],
    camera_id: str,
) -> dict[str, Any] | None:
    """Truy vấn đồng bộ telemetry bằng SQL GROUP BY + LIMIT 10 (chạy trong worker thread)."""
    with session_factory() as db:
        camera = db.get(Camera, camera_id)
        if camera is None:
            return None

        latest_run = db.scalar(
            select(ModelRun)
            .where(ModelRun.camera_id == camera_id)
            .order_by(ModelRun.created_at.desc())
        )
        active_run_payload: dict[str, Any] | None = None
        target_run_id: str | None = None
        if latest_run is not None:
            target_run_id = latest_run.id
            active_run_payload = {
                "run_id": latest_run.id,
                "model_key": latest_run.model_key,
                "variant": latest_run.variant,
                "inference_backend": latest_run.inference_backend,
                "status": latest_run.status,
                "processed_frames": latest_run.processed_frames,
                "total_frames": latest_run.total_frames,
                "avg_detector_fps": latest_run.avg_detector_fps,
                "avg_e2e_fps": latest_run.avg_e2e_fps,
            }

        # Đếm tổng hợp trực tiếp trong SQL (O(1) số dòng trả về thay vì tải toàn bộ bảng)
        agg_stmt = select(
            CrossingEvent.direction,
            CrossingEvent.vehicle_class,
            func.count(CrossingEvent.id),
        ).where(CrossingEvent.camera_id == camera_id)
        if target_run_id is not None:
            agg_stmt = agg_stmt.where(CrossingEvent.run_id == target_run_id)
        agg_stmt = agg_stmt.group_by(CrossingEvent.direction, CrossingEvent.vehicle_class)

        counts_by_direction: dict[str, int] = {}
        counts_by_class: dict[str, int] = {cls_name: 0 for cls_name in VN6_CLASSES}
        total_count = 0
        for direction, vehicle_class, cnt in db.execute(agg_stmt).all():
            c_int = int(cnt)
            total_count += c_int
            counts_by_direction[direction] = counts_by_direction.get(direction, 0) + c_int
            counts_by_class[vehicle_class] = counts_by_class.get(vehicle_class, 0) + c_int

        recent_stmt = select(CrossingEvent).where(CrossingEvent.camera_id == camera_id)
        if target_run_id is not None:
            recent_stmt = recent_stmt.where(CrossingEvent.run_id == target_run_id)
        recent_rows = list(
            db.scalars(recent_stmt.order_by(CrossingEvent.crossed_at.desc()).limit(10)).all()
        )
        recent_events = [
            {
                "id": ev.id,
                "crossed_at": ev.crossed_at.isoformat(),
                "track_id": ev.track_id,
                "vehicle_class": ev.vehicle_class,
                "direction": ev.direction,
                "confidence": round(float(ev.confidence), 4),
                "frame_idx": ev.frame_idx,
                "snapshot_path": ev.snapshot_path,
                "snapshot_url": (
                    f"/api/v1/analytics/events/{ev.id}/snapshot" if ev.snapshot_path else None
                ),
                "ocr_tag": ev.ocr_tag,
            }
            for ev in recent_rows
        ]

        latest_health = db.scalar(
            select(SystemHealthLog)
            .where(SystemHealthLog.camera_id == camera_id)
            .order_by(SystemHealthLog.logged_at.desc())
        )
        health_payload = (
            {
                "logged_at": latest_health.logged_at.isoformat(),
                "fps_detector": latest_health.fps_detector,
                "fps_e2e": latest_health.fps_e2e,
                "gpu_mem_mb": latest_health.gpu_mem_mb,
                "dropped_frames": latest_health.dropped_frames,
                "status": latest_health.status,
                "message": latest_health.message,
            }
            if latest_health is not None
            else None
        )

        return {
            "camera_id": camera.id,
            "camera_code": camera.camera_code,
            "camera_active": camera.is_active,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "active_run": active_run_payload,
            "total_count": total_count,
            "counts_by_direction": counts_by_direction,
            "counts_by_class": counts_by_class,
            "recent_events": recent_events,
            "latest_health": health_payload,
        }


@router.websocket("/ws/v1/cameras/{camera_id}/live")
async def camera_live_ws(
    websocket: WebSocket,
    camera_id: str,
    interval_ms: Annotated[int, Query(ge=50, le=10000)] = 500,
) -> None:
    """Đẩy dữ liệu đếm xe & telemetry worker theo thời gian thực qua WebSocket (non-blocking)."""
    principal = authenticate_websocket(websocket)
    if principal is None:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    session_factory: sessionmaker[Session] = websocket.app.state.session_factory
    try:
        while True:
            payload = await asyncio.to_thread(_build_live_payload_sync, session_factory, camera_id)
            if payload is None:
                await websocket.send_json({"error": f"Không tìm thấy camera_id='{camera_id}'."})
                await websocket.close(code=1008)
                return
            await websocket.send_json(payload)
            await asyncio.sleep(interval_ms / 1000.0)
    except WebSocketDisconnect:
        return
