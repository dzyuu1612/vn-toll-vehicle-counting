"""Router điều phối Video Upload & Inference Worker Jobs (tách biệt hoàn toàn khỏi FastAPI)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.schemas import (
    JobStartRequest,
    ModelRunRead,
    RegisteredWeightRead,
    UploadVideoResponse,
)
from backend.security import require_role
from backend.security_hygiene import (
    DEFAULT_MAX_UPLOAD_BYTES,
    sanitize_text_credentials,
    validate_and_save_upload,
    validate_stream_or_video_source,
    validate_weights_path,
)
from backend.worker_manager import WorkerManager, is_pid_alive
from database.models import Camera, CountingLine, ModelRun
from database.session import get_db
from vn_traffic.detectors.weights_registry import load_registered_weights

router = APIRouter(prefix="/api/v1/jobs", tags=["Inference Jobs"])


@router.post(
    "/upload-video",
    response_model=UploadVideoResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("operator"))],
)
async def upload_video(
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> UploadVideoResponse:
    """Upload video kiểm thử an toàn (kiểm tra ext, MIME, path traversal, max 250 MB)."""
    project_root: Path = request.app.state.project_root
    upload_dir = project_root / "data" / "raw" / "uploads"
    max_bytes = int(getattr(request.app.state, "max_upload_bytes", DEFAULT_MAX_UPLOAD_BYTES))

    saved_path, size_bytes = await validate_and_save_upload(
        upload_file=file,
        dest_dir=upload_dir,
        max_bytes=max_bytes,
    )
    rel_path = saved_path.relative_to(project_root.resolve()).as_posix()
    return UploadVideoResponse(
        filename=saved_path.name,
        saved_path=rel_path,
        size_bytes=size_bytes,
        content_type=file.content_type or "video/mp4",
    )


def _reconcile_camera_active_runs(
    db: Session,
    camera_id: str,
    worker_manager: WorkerManager,
) -> ModelRun | None:
    """Đối soát các `ModelRun` đang pending/running; dọn job chết PID để tránh khóa camera vĩnh viễn."""
    active_worker_run_id = worker_manager.has_active_camera_worker(camera_id)
    db_runs = list(
        db.scalars(
            select(ModelRun).where(
                ModelRun.camera_id == camera_id,
                ModelRun.status.in_(("pending", "running", "stopping")),
            )
        ).all()
    )
    changed = False
    alive_run: ModelRun | None = None
    for row in db_runs:
        is_managed_alive = active_worker_run_id == row.id
        is_os_alive = is_pid_alive(row.pid)
        if is_managed_alive or is_os_alive:
            alive_run = row
        else:
            row.status = "failed"
            row.error_message = "Worker process exited unexpectedly"
            row.finished_at = datetime.now(UTC)
            changed = True

    if changed:
        db.commit()
    return alive_run


@router.post(
    "/start",
    response_model=ModelRunRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_role("operator"))],
)
def start_inference_job(
    payload: JobStartRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> ModelRun:
    """Tạo `ModelRun` và khởi chạy tiến trình con `backend.worker` độc lập."""
    camera = db.get(Camera, payload.camera_id)
    if camera is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy camera_id='{payload.camera_id}'.",
        )

    worker_manager: WorkerManager = request.app.state.worker_manager
    active_run = _reconcile_camera_active_runs(db, camera.id, worker_manager)
    if active_run is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Camera đang có job ở trạng thái '{active_run.status}' (run_id='{active_run.id}').",
        )

    active_worker_id = worker_manager.has_active_camera_worker(camera.id)
    if active_worker_id is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Camera đang có worker chạy (run_id='{active_worker_id}').",
        )

    line_id: str | None = payload.line_id
    if line_id is not None:
        line = db.get(CountingLine, line_id)
        if line is None or line.camera_id != camera.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"line_id='{line_id}' không tồn tại trên camera này.",
            )
    else:
        default_line = db.scalar(
            select(CountingLine)
            .where(CountingLine.camera_id == camera.id, CountingLine.is_active.is_(True))
            .order_by(CountingLine.updated_at.desc())
        )
        if default_line is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Camera chưa có CountingLine đang hoạt động để đếm xe.",
            )
        line_id = default_line.id

    project_root: Path = request.app.state.project_root
    allowed_data_dirs = [project_root / "data" / "raw"]
    allowed_weight_dirs = [project_root / "weights", project_root / "runs"]

    try:
        effective_source = payload.video_path if payload.video_path else camera.stream_uri
        validated_source = validate_stream_or_video_source(
            effective_source,
            allowed_local_dirs=allowed_data_dirs,
            base_dir=project_root,
        )
        validated_weights = validate_weights_path(
            payload.weights_path,
            allowed_dirs=allowed_weight_dirs,
            base_dir=project_root,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sanitize_text_credentials(str(exc)),
        ) from exc

    run = ModelRun(
        camera_id=camera.id,
        line_id=line_id,
        model_key=payload.model_key,
        variant=payload.variant,
        inference_backend=payload.inference_backend,
        weights_path=validated_weights,
        coco_to_vn6=payload.coco_to_vn6,
        conf_threshold=payload.conf_threshold,
        video_path=validated_source if payload.video_path else None,
        max_frames=payload.max_frames,
        status="pending",
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    try:
        pid = worker_manager.start_worker(
            run_id=run.id,
            camera_id=camera.id,
            database_url=request.app.state.database_url,
        )
        run.pid = pid
        db.commit()
        db.refresh(run)
    except Exception as exc:
        run.status = "failed"
        run.error_message = sanitize_text_credentials(f"Không thể khởi động worker: {exc}")
        run.finished_at = datetime.now(UTC)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=run.error_message,
        ) from exc

    return run


@router.get(
    "",
    response_model=list[ModelRunRead],
    dependencies=[Depends(require_role("auditor"))],
)
def list_jobs(
    db: Annotated[Session, Depends(get_db)],
    camera_id: str | None = None,
    status_filter: str | None = None,
    limit: int = 50,
) -> list[ModelRun]:
    """Liệt kê lịch sử các lần chạy suy luận (mới nhất trước)."""
    stmt = select(ModelRun).order_by(ModelRun.created_at.desc()).limit(min(max(limit, 1), 200))
    if camera_id:
        stmt = stmt.where(ModelRun.camera_id == camera_id)
    if status_filter:
        stmt = stmt.where(ModelRun.status == status_filter)
    return list(db.scalars(stmt).all())


@router.get(
    "/weights",
    response_model=list[RegisteredWeightRead],
    dependencies=[Depends(require_role("auditor"))],
)
def list_registered_weights(request: Request) -> list[RegisteredWeightRead]:
    """Tự động phát hiện các checkpoint VN-6 đã fine-tune hợp lệ trên đĩa."""
    items = load_registered_weights(request.app.state.project_root)
    return [RegisteredWeightRead.model_validate(item) for item in items]


@router.get(
    "/{run_id}",
    response_model=ModelRunRead,
    dependencies=[Depends(require_role("auditor"))],
)
def get_job(run_id: str, db: Annotated[Session, Depends(get_db)]) -> ModelRun:
    """Xem trạng thái và chỉ số FPS của 1 lần chạy suy luận."""
    run = db.get(ModelRun, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy run_id='{run_id}'.",
        )
    return run


@router.post(
    "/{run_id}/stop",
    response_model=ModelRunRead,
    dependencies=[Depends(require_role("operator"))],
)
def stop_job(
    run_id: str,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> ModelRun:
    """Đánh dấu `stopping` và chờ ngắn cho worker thoát êm trước khi `terminate`."""
    run = db.get(ModelRun, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy run_id='{run_id}'.",
        )

    if run.status in ("pending", "running"):
        run.status = "stopping"
        db.commit()

    worker_manager: WorkerManager = request.app.state.worker_manager
    exited_gracefully = worker_manager.wait_for_exit(run_id, timeout_s=1.5)
    if not exited_gracefully:
        worker_manager.stop_worker(run_id)

    db.refresh(run)
    if run.status in ("pending", "running", "stopping"):
        run.status = "stopped"
        run.finished_at = datetime.now(UTC)
        db.commit()
        db.refresh(run)
    return run
