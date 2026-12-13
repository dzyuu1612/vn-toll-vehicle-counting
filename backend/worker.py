"""Tiến trình Worker suy luận độc lập (`python -m backend.worker`).

Tách biệt hoàn toàn khỏi event loop của FastAPI để không bao giờ block API khi
decode OpenCV hoặc chạy PyTorch GPU/CPU. Dùng trực tiếp `StationCountingPipeline`
từ `src/vn_traffic/tracking/pipeline.py` (Zero Training-Serving Skew).
"""

from __future__ import annotations

import argparse
import gc
import os
import signal
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import torch
from sqlalchemy import Engine, delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.notifications import AlertDispatcher, rule_to_config_dict  # noqa: E402
from backend.security_hygiene import (  # noqa: E402
    sanitize_text_credentials,
    validate_stream_or_video_source,
    validate_weights_path,
)
from database.models import (  # noqa: E402
    AlertRule,
    Camera,
    CountAggregate5m,
    CountingLine,
    ModelRun,
    Station,
    SystemHealthLog,
)
from database.models import (  # noqa: E402
    CrossingEvent as CrossingEventORM,
)
from database.session import create_db_engine, get_session_factory  # noqa: E402
from vn_traffic.camera_stream import (  # noqa: E402
    LatestFrameCameraReader,
    is_live_stream_source,
    resize_for_preview,
)
from vn_traffic.config import (  # noqa: E402
    StationConfig,
    VirtualLoopConfig,
    get_project_root,
    load_all_configs,
)
from vn_traffic.detectors import BaseDetector, create_detector  # noqa: E402
from vn_traffic.evidence import (  # noqa: E402
    prune_expired_evidence,
    recognize_plate_hook,
    save_crossing_evidence_snapshot,
)
from vn_traffic.privacy import (  # noqa: E402
    assert_event_payload_privacy_safe,
    is_privacy_blur_enabled,
)
from vn_traffic.tracking.pipeline import StationCountingPipeline  # noqa: E402
from vn_traffic.tracking.two_gate_counter import CrossingEvent as PipelineCrossingEvent  # noqa: E402


def _load_local_dotenv(env_path: Path) -> None:
    """Load simple ``KEY=VALUE`` pairs from a local ``.env`` file without overriding OS env vars."""
    if "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules:
        return
    if os.environ.get("VN_TOLL_SKIP_DOTENV", "").strip().lower() in {"1", "true", "yes", "on"}:
        return
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            os.environ.setdefault(key, val)
    except OSError:
        return


def _current_gpu_mem_mb() -> float:
    if torch.cuda.is_available():
        try:
            return round(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 2)
        except Exception:
            return 0.0
    return 0.0


def _resolve_video_source(raw_uri: str, project_root: Path) -> str:
    if is_live_stream_source(raw_uri):
        return raw_uri
    candidate = Path(raw_uri)
    if candidate.is_absolute():
        return str(candidate.resolve())
    return str((project_root / candidate).resolve())


def _write_live_preview_atomic(
    frame_bgr: Any,
    preview_path: Path,
    *,
    max_width: int = 1280,
    jpeg_quality: int = 82,
) -> None:
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    resized = resize_for_preview(frame_bgr, max_width=max_width)
    tmp_path = preview_path.with_suffix(".tmp.jpg")
    ok = cv2.imwrite(
        str(tmp_path),
        resized,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        return
    for attempt in range(3):
        try:
            os.replace(tmp_path, preview_path)
            return
        except PermissionError:
            if attempt < 2:
                time.sleep(0.015)
    tmp_path.unlink(missing_ok=True)


def _find_bbox_for_track(detections: Any, track_id: int) -> list[float] | None:
    if detections is None or len(detections) == 0:
        return None
    tracker_ids = getattr(detections, "tracker_id", None)
    xyxy = getattr(detections, "xyxy", None)
    if tracker_ids is None or xyxy is None:
        return None
    for idx, tid in enumerate(tracker_ids):
        if tid is not None and int(tid) == int(track_id):
            box = xyxy[idx]
            return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
    return None


def _extract_vehicle_crop(frame_bgr: Any, bbox_xyxy: list[float] | None) -> Any | None:
    if frame_bgr is None or bbox_xyxy is None or len(bbox_xyxy) < 4:
        return None
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(h - 1, int(round(bbox_xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox_xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox_xyxy[3]))))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def _load_active_alert_rule_cfg(session: Session, camera_id: str) -> dict[str, Any]:
    rule = session.scalar(select(AlertRule).where(AlertRule.camera_id == camera_id))
    if rule is None:
        rule = session.scalar(select(AlertRule).where(AlertRule.camera_id.is_(None)))
    return rule_to_config_dict(rule)


def _persist_crossing_event_and_bucket(
    session: Session,
    ev: PipelineCrossingEvent,
    camera_id: str,
    run_id: str,
    *,
    snapshot_path: str | None = None,
    ocr_tag: str | None = None,
) -> bool:
    """Ghi 1 `CrossingEvent` idempotent và cộng dồn vào `CountAggregate5m` theo Stream PTS/UTC."""
    crossed_at = datetime.fromisoformat(ev.crossed_at_utc).astimezone(UTC)

    # Dùng savepoint bên ngoài try/except để IntegrityError tự động rollback savepoint sạch sẽ
    event_payload: dict[str, Any] = {
        "id": ev.event_id,
        "crossed_at": crossed_at,
        "camera_id": camera_id,
        "run_id": run_id,
        "line_id": ev.line_id,
        "track_id": ev.track_id,
        "class_id": ev.class_id,
        "vehicle_class": ev.class_name,
        "direction": ev.direction,
        "confidence": ev.confidence,
        "frame_idx": ev.frame_idx,
        "pts_ms": ev.pts_ms,
        "anchor_x": ev.anchor_x,
        "anchor_y": ev.anchor_y,
        "dwell_ms": ev.dwell_ms,
        "snapshot_path": snapshot_path,
        "ocr_tag": ocr_tag,
    }
    assert_event_payload_privacy_safe(event_payload)
    try:
        with session.begin_nested():
            event_row = CrossingEventORM(**event_payload)
            session.add(event_row)
            session.flush()
    except IntegrityError:
        return False

    floored_minute = (crossed_at.minute // 5) * 5
    bucket_start_utc = crossed_at.replace(minute=floored_minute, second=0, microsecond=0)
    pk = (bucket_start_utc, camera_id, ev.line_id, ev.direction, ev.class_name, run_id)
    agg = session.get(CountAggregate5m, pk)
    if agg is None:
        agg = CountAggregate5m(
            bucket_start_utc=bucket_start_utc,
            camera_id=camera_id,
            line_id=ev.line_id,
            direction=ev.direction,
            vehicle_class=ev.class_name,
            run_id=run_id,
            vehicle_count=1,
            avg_confidence=round(float(ev.confidence), 4),
            updated_at=datetime.now(UTC),
        )
        session.add(agg)
    else:
        prev_n = agg.vehicle_count
        new_n = prev_n + 1
        agg.avg_confidence = round(
            ((agg.avg_confidence * prev_n) + float(ev.confidence)) / new_n,
            4,
        )
        agg.vehicle_count = new_n
        agg.updated_at = datetime.now(UTC)

    session.flush()
    return True


def _build_station_config_from_db(
    base_station_cfg: StationConfig,
    station: Station,
    camera: Camera,
    line: CountingLine,
) -> StationConfig:
    """Tạo `StationConfig` từ DB `Camera` + `CountingLine` (Zero Training-Serving Skew)."""
    cfg_copy = base_station_cfg.model_copy(deep=True)
    cfg_copy.station_id = station.station_code
    cfg_copy.camera_id = camera.camera_code
    cfg_copy.fps_nominal = camera.fps_nominal
    cfg_copy.frame_width = line.ref_width
    cfg_copy.frame_height = line.ref_height
    cfg_copy.virtual_loop = VirtualLoopConfig(
        direction_name=line.direction_name,
        entry_line=line.entry_line_json,
        exit_line=line.exit_line_json,
    )
    cfg_copy.counting.bidirectional = line.bidirectional
    cfg_copy.counting.outbound_direction_name = line.outbound_direction_name
    cfg_copy.tracker.frame_rate = camera.fps_nominal
    return cfg_copy


def execute_inference_run(
    run_id: str,
    engine: Engine,
    detector_override: BaseDetector | None = None,
    project_root: Path | None = None,
    preview_every_n_frames: int = 10,
    health_every_n_frames: int = 25,
) -> dict[str, Any]:
    """Thực thi trọn vẹn 1 `ModelRun` và ghi Events + 5m Aggregates + Health Logs vào DB."""
    root = Path(project_root).resolve() if project_root is not None else get_project_root()
    session_factory = get_session_factory(engine)
    stop_flag = {"requested": False}

    if threading.current_thread() is threading.main_thread():

        def _handle_signal(_signum: int, _frame: Any) -> None:
            stop_flag["requested"] = True

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

    reader: LatestFrameCameraReader | None = None
    alert_dispatcher: AlertDispatcher | None = None
    detector: BaseDetector | None = detector_override
    pipeline: StationCountingPipeline | None = None
    camera_id: str | None = None
    camera_code = ""
    inference_backend = "auto"
    processed_frames = 0
    total_video_frames = 0
    total_detector_s = 0.0
    local_dropped_frames = 0
    dropped_frames = 0
    events_inserted = 0
    avg_detector_fps = 0.0
    avg_e2e_fps = 0.0
    error_message: str | None = None
    final_status = "failed"

    try:
        with session_factory() as session:
            model_run = session.get(ModelRun, run_id)
            if model_run is None:
                raise ValueError(f"Không tìm thấy ModelRun id='{run_id}'.")

            camera = session.get(Camera, model_run.camera_id)
            if camera is None:
                raise ValueError(f"Không tìm thấy Camera id='{model_run.camera_id}'.")

            station = session.get(Station, camera.station_id)
            if station is None:
                raise ValueError(f"Không tìm thấy Station id='{camera.station_id}'.")

            line: CountingLine | None = None
            if model_run.line_id:
                line = session.get(CountingLine, model_run.line_id)
            if line is None:
                line = session.scalar(
                    select(CountingLine)
                    .where(CountingLine.camera_id == camera.id, CountingLine.is_active.is_(True))
                    .order_by(CountingLine.updated_at.desc())
                )
            if line is None:
                raise ValueError(
                    f"Camera '{camera.camera_code}' chưa có CountingLine đang hoạt động."
                )

            # Đảm bảo idempotent nếu chạy lại cùng 1 run_id: xóa events/buckets cũ của run_id
            session.execute(delete(CrossingEventORM).where(CrossingEventORM.run_id == run_id))
            session.execute(delete(CountAggregate5m).where(CountAggregate5m.run_id == run_id))

            run_started_at = model_run.started_at or datetime.now(UTC)
            model_run.status = "running"
            model_run.pid = os.getpid()
            model_run.started_at = run_started_at
            model_run.finished_at = None
            model_run.error_message = None
            model_run.processed_frames = 0
            model_run.line_id = line.id
            session.commit()

            raw_source = model_run.video_path or camera.stream_uri
            camera_code = camera.camera_code
            camera_id = camera.id
            model_key = model_run.model_key
            variant = model_run.variant
            inference_backend = model_run.inference_backend or "auto"
            weights_path = model_run.weights_path
            coco_to_vn6 = model_run.coco_to_vn6
            conf_threshold = model_run.conf_threshold
            max_frames = model_run.max_frames
            alert_rule_cfg = _load_active_alert_rule_cfg(session, camera.id)

        # Kiểm tra Allowlist nguồn video & trọng số TRƯỚC khi mở VideoCapture / tải model
        validated_source = validate_stream_or_video_source(
            raw_source,
            allowed_local_dirs=[root / "data" / "raw"],
            base_dir=root,
        )
        validated_weights = validate_weights_path(
            weights_path,
            allowed_dirs=[root / "weights", root / "runs"],
            base_dir=root,
        )
        resolved_weights: str | None = None
        if validated_weights is not None:
            weight_candidate = Path(validated_weights)
            resolved_weights = (
                str(weight_candidate.resolve())
                if weight_candidate.is_absolute()
                else str((root / weight_candidate).resolve())
            )
        resolved_source = _resolve_video_source(validated_source, root)
        safe_source_desc = sanitize_text_credentials(resolved_source)

        # Dọn ảnh bằng chứng quá hạn theo cấu hình AlertRule & khởi động AlertDispatcher bất đồng bộ
        try:
            prune_expired_evidence(
                root / "data" / "evidence",
                retention_days=int(alert_rule_cfg.get("snapshot_retention_days", 7)),
            )
        except Exception:
            pass
        alert_dispatcher = AlertDispatcher(rule_cfg=alert_rule_cfg)

        configs = load_all_configs(root)
        station_cfg = _build_station_config_from_db(configs.station, station, camera, line)
        exports_dir = (root / "reports" / "exports").resolve()
        preview_path = (exports_dir / f"live_preview_{camera_code}.jpg").resolve()
        if not preview_path.is_relative_to(exports_dir):
            raise ValueError(
                f"camera_code '{camera_code}' tạo đường dẫn preview vượt ngoài thư mục exports."
            )

        reader = LatestFrameCameraReader(resolved_source)
        try:
            reader.open()
        except Exception as exc:
            raise RuntimeError(
                f"Không thể mở nguồn video/camera: {safe_source_desc}"
            ) from exc

        width = int(reader.width)
        height = int(reader.height)
        raw_fps = float(reader.fps)
        fps = raw_fps if raw_fps > 0.0 else float(station_cfg.fps_nominal)
        total_video_frames = max(0, int(reader.total_frames))

        if detector is None:
            detector = create_detector(
                model_key=model_key,
                variant=variant,
                weights=resolved_weights,
                coco_to_vn6=coco_to_vn6,
                taxonomy=configs.taxonomy,
                models_cfg=configs.models,
                inference_backend=inference_backend,
            )

        privacy_blur_enabled = is_privacy_blur_enabled()
        pipeline = StationCountingPipeline(
            detector=detector,
            station_cfg=station_cfg,
            taxonomy=configs.taxonomy,
            frame_wh=(width, height) if width > 0 and height > 0 else None,
            stream_start_utc=run_started_at,
            line_id=line.line_code,
            privacy_blur=privacy_blur_enabled,
        )

        t_start = time.perf_counter()
        prev_pts_ms = -1.0
        frame_idx = 0
        was_stopped = False

        with session_factory() as session:
            db_run = session.get(ModelRun, run_id)
            if db_run is not None and total_video_frames > 0:
                db_run.total_frames = (
                    min(total_video_frames, max_frames)
                    if max_frames is not None
                    else total_video_frames
                )
                session.commit()

            while True:
                if stop_flag["requested"]:
                    was_stopped = True
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                # Kiểm tra cờ stop từ API mỗi 15 frame (hỗ trợ dừng êm trên Windows)
                if frame_idx > 0 and frame_idx % 15 == 0:
                    session.expire_all()
                    latest_run = session.get(ModelRun, run_id)
                    if latest_run is not None and latest_run.status in ("stopping", "stopped"):
                        was_stopped = True
                        break

                ok, frame_bgr = reader.read(timeout_s=2.0)
                if not ok or frame_bgr is None:
                    if reader.is_live:
                        session.expire_all()
                        latest_run = session.get(ModelRun, run_id)
                        if latest_run is not None and latest_run.status in ("stopping", "stopped"):
                            was_stopped = True
                            break
                        dropped_frames = local_dropped_frames + reader.dropped_frames
                        session.add(
                            SystemHealthLog(
                                logged_at=datetime.now(UTC),
                                camera_id=camera_id,
                                run_id=run_id,
                                fps_detector=avg_detector_fps,
                                fps_e2e=avg_e2e_fps,
                                gpu_mem_mb=_current_gpu_mem_mb(),
                                dropped_frames=dropped_frames,
                                status="reconnecting",
                                message=f"frame={frame_idx}, reconnects={reader.reconnect_count}",
                            )
                        )
                        session.commit()
                        continue

                    if total_video_frames > 0 and frame_idx < total_video_frames and (
                        max_frames is None or frame_idx < max_frames
                    ):
                        local_dropped_frames += 1
                    break

                if reader.is_live:
                    live_ms = (time.perf_counter() - t_start) * 1000.0
                    pts_ms = max(prev_pts_ms + 1.0, live_ms) if prev_pts_ms >= 0.0 else max(0.0, live_ms)
                else:
                    pts_ms = frame_idx * (1000.0 / fps)
                prev_pts_ms = pts_ms

                elapsed = max(time.perf_counter() - t_start, 1e-6)
                live_fps = (processed_frames + 1) / elapsed
                should_preview = (frame_idx == 0) or (
                    preview_every_n_frames > 0 and frame_idx % preview_every_n_frames == 0
                )

                res = pipeline.process_frame(
                    frame_bgr=frame_bgr,
                    frame_idx=frame_idx,
                    pts_ms=pts_ms,
                    conf_threshold=conf_threshold,
                    annotate=should_preview,
                    live_fps=live_fps,
                )
                total_detector_s += res.detector_ms / 1000.0
                processed_frames += 1

                if res.annotated_frame is not None:
                    _write_live_preview_atomic(
                        res.annotated_frame,
                        preview_path,
                        max_width=1280,
                        jpeg_quality=82,
                    )

                if res.events:
                    for ev in res.events:
                        bbox = _find_bbox_for_track(res.detections, ev.track_id)
                        saved_snap_path: Path | None = None
                        snapshot_rel_path: str | None = None
                        ocr_tag: str | None = None

                        try:
                            crossed_dt = datetime.fromisoformat(ev.crossed_at_utc).astimezone(UTC)
                            saved_snap_path = save_crossing_evidence_snapshot(
                                frame_bgr,
                                event_id=ev.event_id,
                                camera_code=camera_code,
                                base_dir=root,
                                bbox_xyxy=bbox,
                                anchor_xy=(ev.anchor_x, ev.anchor_y),
                                label_text=f"{ev.class_name} #{ev.track_id} ({ev.confidence:.2f})",
                                privacy_blur=privacy_blur_enabled,
                                timestamp_utc=crossed_dt,
                            )
                            snapshot_rel_path = (
                                saved_snap_path.resolve().relative_to(root).as_posix()
                            )
                        except Exception:
                            saved_snap_path = None
                            snapshot_rel_path = None

                        try:
                            crop = _extract_vehicle_crop(frame_bgr, bbox)
                            if crop is not None:
                                raw_ocr = recognize_plate_hook(
                                    crop,
                                    privacy_blur=pipeline.privacy_blur,
                                )
                                if raw_ocr:
                                    ocr_tag = str(raw_ocr).strip()[:32] or None
                        except Exception:
                            ocr_tag = None

                        if _persist_crossing_event_and_bucket(
                            session,
                            ev,
                            camera_id,
                            run_id,
                            snapshot_path=snapshot_rel_path,
                            ocr_tag=ocr_tag,
                        ):
                            events_inserted += 1
                            if alert_dispatcher is not None:
                                alert_dispatcher.enqueue_crossing(
                                    camera_id=camera_id,
                                    camera_code=camera_code,
                                    event_id=ev.event_id,
                                    vehicle_class=ev.class_name,
                                    direction=ev.direction,
                                    confidence=ev.confidence,
                                    crossed_at_utc=ev.crossed_at_utc,
                                    track_id=ev.track_id,
                                    snapshot_path=saved_snap_path,
                                    ocr_tag=ocr_tag,
                                )
                    session.commit()

                dropped_frames = local_dropped_frames + reader.dropped_frames
                if (
                    frame_idx == 0
                    or (health_every_n_frames > 0 and frame_idx % health_every_n_frames == 0)
                ):
                    total_elapsed = max(time.perf_counter() - t_start, 1e-6)
                    avg_e2e_fps = round(processed_frames / total_elapsed, 2)
                    avg_detector_fps = (
                        round(processed_frames / total_detector_s, 2)
                        if total_detector_s > 0.0
                        else 0.0
                    )
                    session.add(
                        SystemHealthLog(
                            logged_at=datetime.now(UTC),
                            camera_id=camera_id,
                            run_id=run_id,
                            fps_detector=avg_detector_fps,
                            fps_e2e=avg_e2e_fps,
                            gpu_mem_mb=_current_gpu_mem_mb(),
                            dropped_frames=dropped_frames,
                            status="healthy",
                            message=f"frame={frame_idx}, reconnects={reader.reconnect_count}",
                        )
                    )
                    if db_run is not None:
                        db_run.processed_frames = processed_frames
                        db_run.avg_detector_fps = avg_detector_fps
                        db_run.avg_e2e_fps = avg_e2e_fps
                    session.commit()

                frame_idx += 1

            dropped_frames = local_dropped_frames + reader.dropped_frames
            final_status = "stopped" if was_stopped else "completed"
            total_elapsed = max(time.perf_counter() - t_start, 1e-6)
            avg_e2e_fps = round(processed_frames / total_elapsed, 2)
            avg_detector_fps = (
                round(processed_frames / total_detector_s, 2)
                if total_detector_s > 0.0
                else 0.0
            )
            session.add(
                SystemHealthLog(
                    logged_at=datetime.now(UTC),
                    camera_id=camera_id,
                    run_id=run_id,
                    fps_detector=avg_detector_fps,
                    fps_e2e=avg_e2e_fps,
                    gpu_mem_mb=_current_gpu_mem_mb(),
                    dropped_frames=dropped_frames,
                    status=final_status,
                    message=sanitize_text_credentials(
                        f"completed frames={processed_frames}, events={events_inserted}, "
                        f"reconnects={reader.reconnect_count}"
                    ),
                )
            )
            session.commit()

    except Exception as exc:
        final_status = "failed"
        error_message = sanitize_text_credentials(f"{type(exc).__name__}: {exc}")
        with session_factory() as err_session:
            err_session.add(
                SystemHealthLog(
                    logged_at=datetime.now(UTC),
                    camera_id=camera_id,
                    run_id=run_id,
                    fps_detector=avg_detector_fps,
                    fps_e2e=avg_e2e_fps,
                    gpu_mem_mb=_current_gpu_mem_mb(),
                    dropped_frames=dropped_frames,
                    status="failed",
                    message=error_message,
                )
            )
            err_session.commit()
    finally:
        if reader is not None:
            reader.release()
        if alert_dispatcher is not None:
            alert_dispatcher.close(timeout_s=2.0)

        with session_factory() as fin_session:
            fin_run = fin_session.get(ModelRun, run_id)
            if fin_run is not None:
                fin_run.status = final_status
                fin_run.processed_frames = processed_frames
                fin_run.total_frames = max(fin_run.total_frames, processed_frames)
                fin_run.avg_detector_fps = avg_detector_fps
                fin_run.avg_e2e_fps = avg_e2e_fps
                fin_run.error_message = error_message
                fin_run.finished_at = datetime.now(UTC)
                fin_session.commit()

        pipeline = None
        if detector_override is None:
            detector = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "run_id": run_id,
        "status": final_status,
        "processed_frames": processed_frames,
        "events_inserted": events_inserted,
        "avg_detector_fps": avg_detector_fps,
        "avg_e2e_fps": avg_e2e_fps,
        "error_message": error_message,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated VN-6 Vehicle Counting Inference Worker")
    parser.add_argument("--run-id", required=True, help="UUID của ModelRun trong DB")
    parser.add_argument(
        "--database-url",
        default=None,
        help="Chuỗi kết nối SQLAlchemy DB (tùy chọn, ưu tiên biến môi trường DATABASE_URL)",
    )
    args = parser.parse_args(argv)
    _load_local_dotenv(PROJECT_ROOT / ".env")

    engine = create_db_engine(args.database_url)
    try:
        result = execute_inference_run(run_id=args.run_id, engine=engine)
        return 0 if result["status"] in ("completed", "stopped") else 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
