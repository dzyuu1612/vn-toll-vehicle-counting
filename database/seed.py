"""Seed dữ liệu mặc định idempotent từ `configs/station_default.yaml` (Zero Training-Serving Skew)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Camera, CountingLine, Station
from vn_traffic.config import get_project_root, load_all_configs


def seed_default_station(session: Session, root_dir: Path | None = None) -> dict[str, Any]:
    """Khởi tạo idempotent trạm mặc định `VN_TOLL_STATION_01`, camera và `virtual_loop_01`."""
    project_root = Path(root_dir).resolve() if root_dir is not None else get_project_root()
    configs = load_all_configs(project_root)
    station_cfg = configs.station

    # 1. Station
    station = session.scalar(
        select(Station).where(Station.station_code == station_cfg.station_id)
    )
    if station is None:
        station = Station(
            station_code=station_cfg.station_id,
            name="Trạm Thu Phí Quốc Lộ 1A (Demo)",
            location="TP. Hồ Chí Minh - Đồng Nai",
            description="Trạm mặc định khởi tạo đồng bộ từ configs/station_default.yaml",
        )
        session.add(station)
        session.flush()

    # 2. Camera
    sample_video_rel = "data/raw/sample_videos/vehicles.mp4"
    camera = session.scalar(
        select(Camera).where(Camera.camera_code == station_cfg.camera_id)
    )
    if camera is None:
        camera = Camera(
            station_id=station.id,
            camera_code=station_cfg.camera_id,
            name="Làn 01 - Góc Nghiêng (Sample Vehicles)",
            stream_uri=sample_video_rel,
            source_type="video_file",
            fps_nominal=station_cfg.fps_nominal,
            frame_width=station_cfg.frame_width,
            frame_height=station_cfg.frame_height,
            is_active=True,
        )
        session.add(camera)
        session.flush()

    # 3. CountingLine (virtual_loop_01)
    line = session.scalar(
        select(CountingLine).where(
            CountingLine.camera_id == camera.id,
            CountingLine.line_code == "virtual_loop_01",
        )
    )
    if line is None:
        line = CountingLine(
            camera_id=camera.id,
            line_code="virtual_loop_01",
            name="Vòng Từ Ảo 2 Cổng (Two-Gate Loop 01)",
            direction_name=station_cfg.virtual_loop.direction_name,
            outbound_direction_name=station_cfg.counting.outbound_direction_name,
            bidirectional=station_cfg.counting.bidirectional,
            entry_line_json=station_cfg.virtual_loop.entry_line,
            exit_line_json=station_cfg.virtual_loop.exit_line,
            ref_width=station_cfg.frame_width,
            ref_height=station_cfg.frame_height,
            is_active=True,
        )
        session.add(line)
        session.flush()

    session.commit()
    return {
        "station_id": station.id,
        "station_code": station.station_code,
        "camera_id": camera.id,
        "camera_code": camera.camera_code,
        "line_id": line.id,
        "line_code": line.line_code,
    }
