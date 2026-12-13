"""FastAPI Application Factory (`create_app`) cho VN Toll Vehicle Counting (Step 7)."""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from backend.routers import (
    alerts_router,
    analytics_router,
    auth_router,
    jobs_router,
    stations_router,
    ws_router,
)
from backend.schemas import HealthCheckResponse, RegisteredWeightRead
from backend.security import (
    RoleLiteral,
    SecurityHeadersAndRateLimitMiddleware,
    configure_fernet_key,
    load_auth_config,
    require_role,
)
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
from vn_traffic.detectors.weights_registry import load_registered_weights
from vn_traffic.privacy import is_privacy_blur_enabled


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


def create_app(
    database_url: str | None = None,
    auto_seed: bool = True,
    project_root: Path | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    auth_enabled: bool | None = None,
    jwt_secret: str | None = None,
    fernet_key: str | None = None,
    users_override: dict[str, tuple[str, RoleLiteral]] | None = None,
    api_keys_override: dict[str, tuple[str, RoleLiteral]] | None = None,
    rate_limit_rpm: int | None = None,
    auth_rate_limit_rpm: int | None = None,
    privacy_blur: bool | None = None,
    auto_init_db: bool | None = None,
) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI kèm DB SQLite WAL/PostgreSQL, Seed, RBAC/Security và WorkerManager."""
    root = Path(project_root).resolve() if project_root is not None else get_project_root()
    _load_local_dotenv(root / ".env")

    if fernet_key is not None:
        configure_fernet_key(fernet_key)

    resolved_db_url = get_database_url(database_url, project_root=root)
    engine = create_db_engine(resolved_db_url)
    session_factory = get_session_factory(engine)
    resolved_privacy_blur = is_privacy_blur_enabled(privacy_blur)
    worker_manager = WorkerManager(project_root=root, privacy_blur=resolved_privacy_blur)
    auth_config = load_auth_config(
        auth_enabled=auth_enabled,
        jwt_secret=jwt_secret,
        users_override=users_override,
        api_keys_override=api_keys_override,
    )
    resolved_auto_init_db = (
        auto_init_db
        if auto_init_db is not None
        else (
            os.environ.get("VN_TOLL_AUTO_INIT_DB", "true").strip().lower()
            not in {"0", "false", "no", "off"}
        )
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if resolved_auto_init_db:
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
            "Backend REST + WebSocket (Step 7-9) tách biệt Isolated Inference Worker cho "
            "4 mô hình benchmark VN-6: RF-DETR, D-FINE, RT-DETRv2, YOLO26."
        ),
        version="1.4.0",
        lifespan=lifespan,
    )

    resolved_rpm = (
        max(1, int(rate_limit_rpm))
        if rate_limit_rpm is not None
        else max(1, int(os.environ.get("VN_TOLL_RATE_LIMIT_RPM", "300") or "300"))
    )
    resolved_auth_rpm = (
        max(1, int(auth_rate_limit_rpm))
        if auth_rate_limit_rpm is not None
        else max(1, int(os.environ.get("VN_TOLL_AUTH_RATE_LIMIT_RPM", "20") or "20"))
    )

    app.state.project_root = root
    app.state.database_url = resolved_db_url
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.worker_manager = worker_manager
    app.state.max_upload_bytes = max_upload_bytes
    app.state.auth_config = auth_config
    app.state.privacy_blur = resolved_privacy_blur
    app.state.rate_limit_rpm = resolved_rpm
    app.state.auth_rate_limit_rpm = resolved_auth_rpm

    app.add_middleware(
        SecurityHeadersAndRateLimitMiddleware,
        rate_limit_rpm=resolved_rpm,
        auth_rate_limit_rpm=resolved_auth_rpm,
    )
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

    app.include_router(auth_router)
    app.include_router(stations_router)
    app.include_router(jobs_router)
    app.include_router(analytics_router)
    app.include_router(alerts_router)
    app.include_router(ws_router)

    @app.get(
        "/api/v1/models/weights",
        response_model=list[RegisteredWeightRead],
        tags=["Inference Jobs"],
        dependencies=[Depends(require_role("auditor"))],
    )
    def list_models_registered_weights(request: Request) -> list[RegisteredWeightRead]:
        """Alias tự động phát hiện trọng số VN-6 đã fine-tune trên đĩa."""
        items = load_registered_weights(request.app.state.project_root)
        return [RegisteredWeightRead.model_validate(item) for item in items]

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
            auth_enabled=request.app.state.auth_config.auth_enabled,
            privacy_blur_enabled=request.app.state.privacy_blur,
            model_catalog=catalog,
            active_workers=request.app.state.worker_manager.active_workers(),
        )

    return app


app = create_app()
