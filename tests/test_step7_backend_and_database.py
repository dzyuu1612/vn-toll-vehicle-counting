"""Bộ kiểm thử toàn diện Step 7: Database (Alembic + SQLite WAL), Security Hygiene, Worker & FastAPI."""

from __future__ import annotations

import csv
import io
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import openpyxl
import supervision as sv
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text

from backend.main import create_app
from backend.security_hygiene import (
    mask_stream_uri,
    sanitize_text_credentials,
    validate_stream_or_video_source,
    validate_weights_path,
)
from backend.worker import execute_inference_run
from database.models import (
    Camera,
    CountAggregate5m,
    CountingLine,
    CrossingEvent,
    ModelRun,
    Station,
    SystemHealthLog,
)
from database.seed import seed_default_station
from database.session import create_db_engine, get_session_factory, init_db
from vn_traffic.config import get_project_root
from vn_traffic.detectors.base import BaseDetector


class DeterministicCrossingDetector(BaseDetector):
    """Detector giả lập có tính tất định, sinh xe chạy từ trên xuống dưới qua 2 cổng Entry->Exit."""

    model_key = "rf_detr"
    class_names = {
        0: "motorbike",
        1: "bicycle",
        2: "car",
        3: "bus",
        4: "truck",
        5: "container_trailer",
    }

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.width = width
        self.height = height
        self._call_idx = 0

    def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
        idx = self._call_idx
        self._call_idx += 1

        # Hai xe chạy song song từ y=80 xuống y=310 (vượt Entry y=150 -> Exit y=240)
        y_center = 80.0 + idx * 14.0
        if y_center > 330.0:
            return sv.Detections.empty()

        boxes = np.array(
            [
                [160.0, y_center - 40.0, 240.0, y_center],  # car (class_id=2)
                [400.0, y_center - 30.0, 440.0, y_center],  # motorbike (class_id=0)
            ],
            dtype=np.float32,
        )
        confs = np.array([0.92, 0.88], dtype=np.float32)
        cls_ids = np.array([2, 0], dtype=np.int64)
        return sv.Detections(xyxy=boxes, confidence=confs, class_id=cls_ids)


def _create_synthetic_video(
    path: Path,
    num_frames: int = 22,
    width: int = 640,
    height: int = 360,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 20.0, (width, height))
    assert writer.isOpened(), f"Không thể tạo video giả lập tại {path}"
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 30, dtype=np.uint8)
            cv2.putText(
                frame,
                f"frame={i}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (200, 220, 240),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


def _make_isolated_workspace(tmp_path: Path, include_reports: bool = False) -> Path:
    """Tạo workspace cô lập cho test với đầy đủ `configs/` (và `reports/` nếu cần)."""
    real_root = get_project_root()
    fake_root = tmp_path / "workspace"
    (fake_root / "configs").mkdir(parents=True, exist_ok=True)
    (fake_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    for yaml_file in (real_root / "configs").glob("*.yaml"):
        shutil.copy2(yaml_file, fake_root / "configs" / yaml_file.name)
    if include_reports:
        (fake_root / "reports").mkdir(parents=True, exist_ok=True)
        for report_name in ("step5_training_summary.json", "step6_benchmark_results.json"):
            src_rep = real_root / "reports" / report_name
            if src_rep.is_file():
                shutil.copy2(src_rep, fake_root / "reports" / report_name)
    return fake_root


# ---------------------------------------------------------------------------
# 1. Alembic Migration, 7 Tables, SQLite WAL & Composite PK Parity
# ---------------------------------------------------------------------------
def test_alembic_upgrade_creates_7_tables_wal_and_composite_pks(tmp_path: Path) -> None:
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_ini = get_project_root() / "database" / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    engine = create_db_engine(db_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        expected_tables = {
            "stations",
            "cameras",
            "counting_lines",
            "model_runs",
            "crossing_events",
            "count_aggregates_5m",
            "system_health_logs",
        }
        assert expected_tables.issubset(tables)

        with engine.connect() as conn:
            journal_mode = str(conn.execute(text("PRAGMA journal_mode;")).scalar()).lower()
            fk_enabled = int(conn.execute(text("PRAGMA foreign_keys;")).scalar())
        assert journal_mode == "wal"
        assert fk_enabled == 1

        ce_pk = inspector.get_pk_constraint("crossing_events")["constrained_columns"]
        assert set(ce_pk) == {"id", "crossed_at"}

        sh_pk = inspector.get_pk_constraint("system_health_logs")["constrained_columns"]
        assert set(sh_pk) == {"id", "logged_at"}

        agg_pk = inspector.get_pk_constraint("count_aggregates_5m")["constrained_columns"]
        assert set(agg_pk) == {
            "bucket_start_utc",
            "camera_id",
            "line_id",
            "direction",
            "vehicle_class",
            "run_id",
        }
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Hardened Credential Masking Hygiene (including @, #, ?, / in password)
# ---------------------------------------------------------------------------
def test_mask_stream_uri_hardened_and_api_never_leaks_credentials(tmp_path: Path) -> None:
    tricky_secret = "p@ss#1?2/3"
    secret_uri = f"rtsp://admin:{tricky_secret}@10.0.0.5:554/ch1"
    masked = mask_stream_uri(secret_uri)
    assert tricky_secret not in masked
    assert "admin:" not in masked
    assert masked == "rtsp://***:***@10.0.0.5:554/ch1"

    # Kiểm tra các ký tự đặc biệt riêng lẻ trong password & sanitize_text_credentials
    for pwd in ("MySecretPass", "pa#ss", "pa?ss", "pa/ss", "p@ss#1?2/3"):
        uri = f"rtmp://operator:{pwd}@stream.local:1935/live/lane1"
        assert pwd not in mask_stream_uri(uri)
        assert mask_stream_uri(uri) == "rtmp://***:***@stream.local:1935/live/lane1"
        err_str = f"Failed to open {uri} after 5000ms"
        sanitized = sanitize_text_credentials(err_str)
        assert pwd not in sanitized
        assert "rtmp://***:***@stream.local:1935/live/lane1" in sanitized

    db_url = f"sqlite:///{(tmp_path / 'mask_test.db').as_posix()}"
    app = create_app(database_url=db_url, auto_seed=True)
    with TestClient(app) as client:
        stations = client.get("/api/v1/stations").json()
        station_id = stations[0]["id"]

        create_resp = client.post(
            "/api/v1/cameras",
            json={
                "station_id": station_id,
                "camera_code": "cam_rtsp_secret_01",
                "name": "RTSP Secret Cam",
                "stream_uri": secret_uri,
                "source_type": "rtsp",
            },
        )
        assert create_resp.status_code == 201
        assert tricky_secret not in create_resp.text
        assert create_resp.json()["stream_uri"] == "rtsp://***:***@10.0.0.5:554/ch1"

        list_resp = client.get("/api/v1/cameras")
        assert list_resp.status_code == 200
        assert tricky_secret not in list_resp.text
        found = [c for c in list_resp.json() if c["camera_code"] == "cam_rtsp_secret_01"]
        assert len(found) == 1
        assert found[0]["stream_uri"] == "rtsp://***:***@10.0.0.5:554/ch1"


# ---------------------------------------------------------------------------
# 3. Allowlist URI & Path Security + Upload Validation
# ---------------------------------------------------------------------------
def test_stream_uri_and_path_allowlist_blocks_arbitrary_paths(tmp_path: Path) -> None:
    fake_root = _make_isolated_workspace(tmp_path)
    allowed_data = [fake_root / "data" / "raw"]
    allowed_weights = [fake_root / "weights", fake_root / "runs"]

    # Cho phép RTMP/RTSP/HTTP(S) và file trong data/raw/
    assert (
        validate_stream_or_video_source("rtmp://live.vn/toll/ch1", allowed_data, base_dir=fake_root)
        == "rtmp://live.vn/toll/ch1"
    )
    assert (
        validate_stream_or_video_source(
            "data/raw/sample_videos/vehicles.mp4",
            allowed_data,
            base_dir=fake_root,
        )
        == "data/raw/sample_videos/vehicles.mp4"
    )

    # Chặn đường dẫn nhạy cảm / traversal / file://
    for bad_uri in (
        "../../.env",
        "C:\\Windows\\win.ini",
        "/etc/passwd",
        "database/vn_toll.db",
        "file:///etc/passwd",
    ):
        try:
            validate_stream_or_video_source(bad_uri, allowed_data, base_dir=fake_root)
            raise AssertionError(f"Đáng lẽ phải chặn bad_uri='{bad_uri}'")
        except ValueError:
            pass

    # Kiểm tra weights_path allowlist
    assert (
        validate_weights_path("weights/yolo26n.pt", allowed_weights, base_dir=fake_root)
        == "weights/yolo26n.pt"
    )
    try:
        validate_weights_path("../../secret.pt", allowed_weights, base_dir=fake_root)
        raise AssertionError("Đáng lẽ phải chặn traversal trong weights_path")
    except ValueError:
        pass

    # Kiểm tra qua HTTP API (create_camera, snapshot, start_inference_job)
    db_url = f"sqlite:///{(tmp_path / 'allowlist_api.db').as_posix()}"
    app = create_app(database_url=db_url, auto_seed=True, project_root=fake_root)
    with TestClient(app) as client:
        st_id = client.get("/api/v1/stations").json()[0]["id"]
        cam_id = client.get("/api/v1/cameras").json()[0]["id"]

        # Chặn ../../.env và C:\Windows\win.ini khi tạo camera
        for evil_path in ("../../.env", "C:\\Windows\\win.ini"):
            r_cam = client.post(
                "/api/v1/cameras",
                json={
                    "station_id": st_id,
                    "camera_code": f"cam_evil_{abs(hash(evil_path)) % 10000}",
                    "name": "Evil Cam",
                    "stream_uri": evil_path,
                },
            )
            assert r_cam.status_code == 400

        # Cho phép rtmp:// khi tạo camera
        r_rtmp = client.post(
            "/api/v1/cameras",
            json={
                "station_id": st_id,
                "camera_code": "cam_rtmp_ok",
                "name": "RTMP Toll Cam",
                "stream_uri": "rtmp://user:secret@10.0.0.9:1935/live/cam1",
                "source_type": "rtmp",
            },
        )
        assert r_rtmp.status_code == 201
        assert "secret" not in r_rtmp.text

        # Chặn video_path & weights_path trái phép trong /jobs/start
        r_job_bad = client.post(
            "/api/v1/jobs/start",
            json={
                "camera_id": cam_id,
                "model_key": "rf_detr",
                "video_path": "C:\\Windows\\win.ini",
            },
        )
        assert r_job_bad.status_code == 400

        r_wt_bad = client.post(
            "/api/v1/jobs/start",
            json={
                "camera_id": cam_id,
                "model_key": "rf_detr",
                "weights_path": "../../etc/passwd",
            },
        )
        assert r_wt_bad.status_code == 400

        # Chặn snapshot nếu DB camera bị ghi path ngoài data/raw
        with app.state.session_factory() as s:
            cam_obj = s.get(Camera, cam_id)
            assert cam_obj is not None
            cam_obj.stream_uri = "C:\\Windows\\win.ini"
            s.commit()
        r_snap = client.get(f"/api/v1/cameras/{cam_id}/snapshot")
        assert r_snap.status_code == 400


def test_upload_validation_blocks_unsafe_and_accepts_mp4(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'upload_test.db').as_posix()}"
    fake_root = _make_isolated_workspace(tmp_path)

    app = create_app(
        database_url=db_url,
        auto_seed=True,
        project_root=fake_root,
        max_upload_bytes=1024,
    )
    with TestClient(app) as client:
        r_exe = client.post(
            "/api/v1/jobs/upload-video",
            files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        assert r_exe.status_code == 400

        r_trav = client.post(
            "/api/v1/jobs/upload-video",
            files={"file": ("../../evil.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
        assert r_trav.status_code == 400

        r_big = client.post(
            "/api/v1/jobs/upload-video",
            files={"file": ("big_clip.mp4", b"x" * 2048, "video/mp4")},
        )
        assert r_big.status_code == 413

        r_ok = client.post(
            "/api/v1/jobs/upload-video",
            files={"file": ("valid_toll.mp4", b"ftypisom12345678", "video/mp4")},
        )
        assert r_ok.status_code == 201, r_ok.text
        body = r_ok.json()
        assert body["saved_path"].startswith("data/raw/uploads/")
        assert body["saved_path"].endswith(".mp4")
        assert body["size_bytes"] == 16
        assert (fake_root / body["saved_path"]).is_file()


# ---------------------------------------------------------------------------
# 4. CRUD + Seed Idempotency + Dead-PID Reconciliation + 409 Conflict Guard
# ---------------------------------------------------------------------------
def test_crud_seed_idempotency_dead_pid_reconcile_and_job_conflict(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'crud_test.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = get_session_factory(engine)
    with session_factory() as session:
        first_seed = seed_default_station(session)
        second_seed = seed_default_station(session)
        assert first_seed == second_seed
        assert session.query(Station).count() == 1
        assert session.query(Camera).count() == 1
        assert session.query(CountingLine).count() == 1
    engine.dispose()

    app = create_app(database_url=db_url, auto_seed=True)
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["sqlite_journal_mode"].lower() == "wal"
        assert len(h_json["model_catalog"]) == 4

        st = client.post(
            "/api/v1/stations",
            json={"station_code": "VN_TOLL_02", "name": "Trạm Cầu Rẽ", "location": "Hà Nội"},
        )
        assert st.status_code == 201
        st_id = st.json()["id"]

        cam = client.post(
            "/api/v1/cameras",
            json={
                "station_id": st_id,
                "camera_code": "cam_02_test",
                "name": "Lane 02",
                "stream_uri": "data/raw/sample_videos/vehicles.mp4",
            },
        )
        assert cam.status_code == 201
        cam_id = cam.json()["id"]

        patch_cam = client.patch(f"/api/v1/cameras/{cam_id}", json={"name": "Lane 02 Updated"})
        assert patch_cam.status_code == 200
        assert patch_cam.json()["name"] == "Lane 02 Updated"

        put_line = client.put(
            f"/api/v1/cameras/{cam_id}/lines",
            json={
                "line_code": "virtual_loop_01",
                "name": "Two-Gate Custom",
                "entry_line": [[40, 150], [600, 150]],
                "exit_line": [[30, 240], [610, 240]],
                "ref_width": 640,
                "ref_height": 360,
                "bidirectional": True,
            },
        )
        assert put_line.status_code == 200
        line_id = put_line.json()["id"]
        assert put_line.json()["entry_line"] == [[40, 150], [600, 150]]

        snap = client.get(f"/api/v1/cameras/{cam_id}/snapshot")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"
        assert len(snap.content) > 1000

        # Giả lập 1 job cũ bị crash giữa chừng (status="running", PID không còn tồn tại)
        with app.state.session_factory() as session:
            crashed_run = ModelRun(
                camera_id=cam_id,
                line_id=line_id,
                model_key="yolo26",
                variant="nano",
                status="running",
                pid=9999999,
            )
            session.add(crashed_run)
            session.commit()
            crashed_id = crashed_run.id

        # Khi start job mới, job chết phải được tự động đối soát thành "failed" (KHÔNG kẹt 409!)
        # Dùng os.getpid() làm PID giả đang sống để test 409 Conflict cho job thực sự đang chạy
        with patch.object(app.state.worker_manager, "start_worker", return_value=os.getpid()):
            j1 = client.post(
                "/api/v1/jobs/start",
                json={"camera_id": cam_id, "model_key": "rf_detr", "variant": "nano"},
            )
            assert j1.status_code == 201, j1.text
            run_id = j1.json()["id"]

            crashed_after = client.get(f"/api/v1/jobs/{crashed_id}").json()
            assert crashed_after["status"] == "failed"
            assert "exited unexpectedly" in (crashed_after["error_message"] or "")

            j2 = client.post(
                "/api/v1/jobs/start",
                json={"camera_id": cam_id, "model_key": "d_fine", "variant": "nano"},
            )
            assert j2.status_code == 409

            stop_resp = client.post(f"/api/v1/jobs/{run_id}/stop")
            assert stop_resp.status_code == 200
            assert stop_resp.json()["status"] == "stopped"


# ---------------------------------------------------------------------------
# 5. End-to-End Worker-to-DB-to-API Parity + Idempotent Re-run + Formula Escape
# ---------------------------------------------------------------------------
def test_worker_to_db_to_api_and_websocket_parity_and_formula_escape(tmp_path: Path) -> None:
    fake_root = _make_isolated_workspace(tmp_path, include_reports=True)
    video_rel = "data/raw/synthetic_cars.mp4"
    video_path = _create_synthetic_video(fake_root / video_rel, num_frames=22)

    db_url = f"sqlite:///{(tmp_path / 'e2e_parity.db').as_posix()}"
    app = create_app(database_url=db_url, auto_seed=True, project_root=fake_root)

    with TestClient(app) as client:
        station_id = client.get("/api/v1/stations").json()[0]["id"]
        cam_resp = client.post(
            "/api/v1/cameras",
            json={
                "station_id": station_id,
                "camera_code": "cam_e2e_test",
                "name": "E2E Test Camera",
                "stream_uri": video_rel,
                "frame_width": 640,
                "frame_height": 360,
            },
        )
        assert cam_resp.status_code == 201
        cam_id = cam_resp.json()["id"]

        put_line = client.put(
            f"/api/v1/cameras/{cam_id}/lines",
            json={
                "line_code": "virtual_loop_01",
                "entry_line": [[40, 150], [600, 150]],
                "exit_line": [[40, 240], [600, 240]],
                "ref_width": 640,
                "ref_height": 360,
                "bidirectional": True,
            },
        )
        assert put_line.status_code == 200
        line_id = put_line.json()["id"]

        with app.state.session_factory() as session:
            run = ModelRun(
                camera_id=cam_id,
                line_id=line_id,
                model_key="rf_detr",
                variant="nano",
                video_path=video_rel,
                status="pending",
            )
            session.add(run)
            session.commit()
            run_id = run.id

        # Chạy 2 lần cùng run_id để kiểm chứng tính idempotent (không bao giờ nhân đôi dữ liệu)
        r1 = execute_inference_run(
            run_id=run_id,
            engine=app.state.engine,
            detector_override=DeterministicCrossingDetector(),
            project_root=fake_root,
            preview_every_n_frames=5,
            health_every_n_frames=5,
        )
        assert r1["status"] == "completed"
        assert r1["processed_frames"] == 22
        assert r1["events_inserted"] == 2

        r2 = execute_inference_run(
            run_id=run_id,
            engine=app.state.engine,
            detector_override=DeterministicCrossingDetector(),
            project_root=fake_root,
            preview_every_n_frames=5,
            health_every_n_frames=5,
        )
        assert r2["status"] == "completed"
        assert r2["events_inserted"] == 2

        with app.state.session_factory() as session:
            db_events = session.query(CrossingEvent).filter_by(run_id=run_id).all()
            db_aggs = session.query(CountAggregate5m).filter_by(run_id=run_id).all()
            db_health = session.query(SystemHealthLog).filter_by(run_id=run_id).all()
            assert len(db_events) == 2
            assert {e.vehicle_class for e in db_events} == {"car", "motorbike"}
            assert sum(a.vehicle_count for a in db_aggs) == 2
            assert len(db_health) >= 2

        summary = client.get("/api/v1/analytics/summary", params={"run_id": run_id})
        assert summary.status_code == 200
        s_json = summary.json()
        assert s_json["total_count"] == 2
        assert s_json["counts_by_class"]["car"] == 1
        assert s_json["counts_by_class"]["motorbike"] == 1
        assert s_json["counts_by_direction"]["inbound_north_to_south"] == 2

        ts = client.get("/api/v1/analytics/timeseries-5m", params={"run_id": run_id})
        assert ts.status_code == 200
        ts_rows = ts.json()
        assert len(ts_rows) == 2
        assert sum(r["vehicle_count"] for r in ts_rows) == 2

        ev_resp = client.get(
            "/api/v1/analytics/events",
            params={"run_id": run_id, "limit": 1, "offset": 0},
        )
        assert ev_resp.status_code == 200
        assert ev_resp.json()["total"] == 2
        assert len(ev_resp.json()["items"]) == 1

        # Chèn 1 sự kiện chứa payload Formula Injection để kiểm chứng CSV & XLSX escaping
        with app.state.session_factory() as session:
            session.add(
                CrossingEvent(
                    crossed_at=datetime.now(UTC),
                    camera_id=cam_id,
                    run_id=run_id,
                    line_id="=CMD|' /C calc'!A0",
                    track_id=999,
                    class_id=2,
                    vehicle_class="car",
                    direction="+SUM(1,1)",
                    confidence=0.95,
                    frame_idx=99,
                    pts_ms=9999.0,
                    anchor_x=100.0,
                    anchor_y=200.0,
                    dwell_ms=10.0,
                )
            )
            session.commit()

        csv_resp = client.get("/api/v1/analytics/export", params={"format": "csv", "run_id": run_id})
        assert csv_resp.status_code == 200
        csv_text = csv_resp.content.decode("utf-8-sig")
        parsed_rows = list(csv.reader(io.StringIO(csv_text)))
        assert len(parsed_rows) == 4  # header + 3 events
        line_ids_in_csv = [row[3] for row in parsed_rows[1:]]
        dirs_in_csv = [row[8] for row in parsed_rows[1:]]
        assert "'=CMD|' /C calc'!A0" in line_ids_in_csv
        assert "'+SUM(1,1)" in dirs_in_csv

        xlsx_resp = client.get(
            "/api/v1/analytics/export",
            params={"format": "xlsx", "run_id": run_id},
        )
        assert xlsx_resp.status_code == 200
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_resp.content))
        assert "Tong_Quan_Summary" in wb.sheetnames
        assert "Chi_Tiet_Su_Kien_Events" in wb.sheetnames
        ws_ev = wb["Chi_Tiet_Su_Kien_Events"]
        assert ws_ev.max_row == 4  # header + 3 events
        xlsx_line_ids = [ws_ev.cell(row=r, column=4).value for r in range(2, 5)]
        assert "'=CMD|' /C calc'!A0" in xlsx_line_ids

        b5 = client.get("/api/v1/benchmarks/step5")
        assert b5.status_code == 200
        assert "models_covered" in b5.json()

        b6 = client.get("/api/v1/benchmarks/step6")
        assert b6.status_code == 200
        assert len(b6.json()["models"]) == 4

        snap = client.get(f"/api/v1/cameras/{cam_id}/snapshot")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"

        hlogs = client.get("/api/v1/health/logs", params={"run_id": run_id})
        assert hlogs.status_code == 200
        assert len(hlogs.json()) >= 2

        with client.websocket_connect(f"/ws/v1/cameras/{cam_id}/live?interval_ms=100") as ws:
            live_msg = ws.receive_json()
            assert live_msg["camera_id"] == cam_id
            assert live_msg["total_count"] == 3
            assert live_msg["counts_by_class"]["car"] == 2
            assert live_msg["counts_by_class"]["motorbike"] == 1
            assert len(live_msg["recent_events"]) == 3
            assert live_msg["active_run"]["run_id"] == run_id
            assert live_msg["latest_health"] is not None
        assert video_path.is_file()
