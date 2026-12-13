"""Các router REST & WebSocket cho FastAPI Backend (Step 7)."""

from backend.routers.alerts import router as alerts_router
from backend.routers.analytics import router as analytics_router
from backend.routers.auth import router as auth_router
from backend.routers.jobs import router as jobs_router
from backend.routers.stations import router as stations_router
from backend.routers.ws import router as ws_router

__all__ = [
    "alerts_router",
    "analytics_router",
    "auth_router",
    "jobs_router",
    "stations_router",
    "ws_router",
]
