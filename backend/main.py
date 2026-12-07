"""FastAPI Application Factory (`create_app`) cho VN Toll Vehicle Counting (Step 7)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from backend.routers import analytics_router, jobs_router, stations_router, ws_router
from backend.schemas import HealthCheckResponse
from backend.security_hygiene import DEFAULT_MAX_UPLOAD_BYTES
from backend.worker_manager import WorkerManager
from database.seed import seed_default_station
from database.session import (
    create_db_engine,
    get_database_url,
    get_session_factory,
    init_db,
)
from vn_traffic.config import get_project_root, load_all_configs


def create_app(
    database_url: str | None = None,
    auto_seed: bool = True,
    project_root: Path | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI kèm DB SQLite WAL/PostgreSQL, Seed và WorkerManager."""
    root = Path(project_root).resolve() if project_root is not None else get_project_root()
    resolved_db_url = get_database_url(database_url, project_root=root)
    engine = create_db_engine(resolved_db_url)
    session_factory = get_session_factory(engine)
    worker_manager = WorkerManager(project_root=root)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        init_db(app_instance.state.engine)
        if auto_seed:
            with app_instance.state.session_factory() as session:
                seed_default_station(session, root_dir=app_instance.state.project_root)
        try:
            yield
        finally:
            app_instance.state.worker_manager.stop_all()
            app_instance.state.engine.dispose()

    app = FastAPI(
        title="VN Toll Vehicle Counting API",
        description=(
            "Backend REST + WebSocket (Step 7) tách biệt Isolated Inference Worker cho "
            "4 mô hình benchmark VN-6: RF-DETR, D-FINE, RT-DETRv2, YOLO26."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    app.state.project_root = root
    app.state.database_url = resolved_db_url
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.worker_manager = worker_manager
    app.state.max_upload_bytes = max_upload_bytes

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(stations_router)
    app.include_router(jobs_router)
    app.include_router(analytics_router)
    app.include_router(ws_router)

    @app.get("/api/v1/health", response_model=HealthCheckResponse, tags=["System Health"])
    def health_check(request: Request) -> HealthCheckResponse:
        """Kiểm tra trạng thái DB dialect, SQLite WAL mode, GPU CUDA, 4-model catalog và Worker."""
        eng = request.app.state.engine
        dialect = eng.dialect.name
        journal_mode: str | None = None
        if dialect == "sqlite":
            with eng.connect() as conn:
                journal_mode = str(conn.execute(text("PRAGMA journal_mode;")).scalar() or "")

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name: str | None = None
        gpu_vram_mb: float | None = None
        if cuda_ok:
            try:
                props = torch.cuda.get_device_properties(0)
                gpu_name = props.name
                gpu_vram_mb = round(props.total_memory / (1024.0 * 1024.0), 1)
            except Exception:
                pass

        cfgs = load_all_configs(request.app.state.project_root)
        catalog: list[dict[str, Any]] = [
            {
                "key": spec.key,
                "display_name": spec.display_name,
                "family": spec.family,
                "license": spec.license,
                "commercial_safe": spec.commercial_safe,
                "variants": list(spec.variants.keys()),
            }
            for spec in cfgs.models.models.values()
        ]

        return HealthCheckResponse(
            status="ok",
            db_dialect=dialect,
            sqlite_journal_mode=journal_mode,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            gpu_total_vram_mb=gpu_vram_mb,
            model_catalog=catalog,
            active_workers=request.app.state.worker_manager.active_workers(),
        )

    return app


app = create_app()
