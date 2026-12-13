"""Phase 4 Live Surveillance, Edge ONNX/OpenVINO, Evidence Snapshot & Alerting Test Suite.

Fast, deterministic, 100% offline pytest suite (zero external network calls).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import onnx
import pytest
import supervision as sv
from fastapi import HTTPException
from fastapi.testclient import TestClient
from onnx import TensorProto, helper, numpy_helper
from sqlalchemy import select

import vn_traffic.detectors.adapters as detector_adapters
from backend.main import create_app
from backend.notifications import (
    AlertDispatcher,
    send_telegram_alert,
    send_webhook_alert,
    should_trigger_alert,
)
from backend.routers.ws import _build_live_payload_sync
from backend.security import configure_fernet_key, generate_fernet_key
from backend.security_hygiene import validate_stream_or_video_source
from backend.worker import execute_inference_run
from database.models import AlertRule, Camera, CountingLine, CrossingEvent, ModelRun, Station
from vn_traffic.camera_stream import (
    LatestFrameCameraReader,
    is_live_stream_source,
    parse_webcam_index,
    resize_for_preview,
)
from vn_traffic.config import get_project_root
from vn_traffic.detectors.base import BaseDetector
from vn_traffic.detectors.onnx_runtime import ONNXEdgeDetector
from vn_traffic.evidence import (
    prune_expired_evidence,
    recognize_plate_hook,
    save_crossing_evidence_snapshot,
)
from vn_traffic.plate_ocr import VNPlateOCR, is_plate_ocr_enabled, normalize_vn_plate_text


def _make_isolated_workspace(tmp_path: Path) -> Path:
    """Create an isolated workspace directory with `configs/` and `data/raw/`."""
    real_root = get_project_root()
    fake_root = tmp_path / "workspace"
    (fake_root / "configs").mkdir(parents=True, exist_ok=True)
    (fake_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    for yaml_file in (real_root / "configs").glob("*.yaml"):
        shutil.copy2(yaml_file, fake_root / "configs" / yaml_file.name)
    return fake_root


def _build_synthetic_yolo_onnx(onnx_path: Path, input_size: int = 64) -> Path:
    """Build a minimal valid YOLO26-style [1, 2, 6] ONNX graph for ORT + OpenVINO tests.

    Computes a tiny input-dependent zero term (`ReduceMean(images) * 0`) added to two fixed
    pixel-space detections so both ONNX Runtime and OpenVINO bind the input tensor cleanly.
    """
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, input_size, input_size])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 2, 6])

    # Detection 0: car (class 2) at [10, 12, 42, 44] in 64x64 space, conf=0.92
    # Detection 1: truck (class 4) at [20, 8, 56, 48] in 64x64 space, conf=0.81
    det_arr = np.array(
        [
            [
                [10.0, 12.0, 42.0, 44.0, 0.92, 2.0],
                [20.0, 8.0, 56.0, 48.0, 0.81, 4.0],
            ]
        ],
        dtype=np.float32,
    )
    det_init = numpy_helper.from_array(det_arr, name="det_const")
    zero_init = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="zero_scale")

    reduce_node = helper.make_node(
        "ReduceMean",
        inputs=["images"],
        outputs=["img_mean"],
        keepdims=0,
    )
    mul_node = helper.make_node(
        "Mul",
        inputs=["img_mean", "zero_scale"],
        outputs=["zero_term"],
    )
    add_node = helper.make_node(
        "Add",
        inputs=["det_const", "zero_term"],
        outputs=["output0"],
    )

    graph = helper.make_graph(
        nodes=[reduce_node, mul_node, add_node],
        name="synthetic_yolo26_vn6",
        inputs=[inp],
        outputs=[out],
        initializer=[det_init, zero_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))
    return onnx_path


# ---------------------------------------------------------------------------
# 1. Webcam URI Validation & Parsing + Preserved SSRF / Traversal Guards
# ---------------------------------------------------------------------------
def test_webcam_uri_validation_and_parsing(tmp_path: Path) -> None:
    allowed_dirs = [tmp_path / "data" / "raw"]
    allowed_dirs[0].mkdir(parents=True, exist_ok=True)

    # Valid webcam://0 .. webcam://8
    for idx in range(9):
        uri = f"webcam://{idx}"
        assert parse_webcam_index(uri) == idx
        assert is_live_stream_source(uri) is True
        validated = validate_stream_or_video_source(uri, allowed_local_dirs=allowed_dirs, base_dir=tmp_path)
        assert validated == f"webcam://{idx}"

    # Case-insensitive webcam prefix
    assert parse_webcam_index("WEBCAM://3") == 3
    assert parse_webcam_index("rtsp://camera.example.com/live") is None

    # Invalid webcam indices must raise ValueError
    for bad_uri in ("webcam://9", "webcam://-1", "webcam://abc", "webcam://"):
        with pytest.raises(ValueError):
            parse_webcam_index(bad_uri)
        with pytest.raises(ValueError):
            validate_stream_or_video_source(bad_uri, allowed_local_dirs=allowed_dirs, base_dir=tmp_path)

    # Preserved SSRF & path-traversal guards
    for ssrf_uri in (
        "http://127.0.0.1/stream.mjpg",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.50/live",
    ):
        with pytest.raises(HTTPException) as exc_info:
            validate_stream_or_video_source(ssrf_uri, allowed_local_dirs=allowed_dirs, base_dir=tmp_path)
        assert exc_info.value.status_code == 400

    for bad_local in ("../secret.mp4", "data/raw/../../.env", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            validate_stream_or_video_source(bad_local, allowed_local_dirs=allowed_dirs, base_dir=tmp_path)


# ---------------------------------------------------------------------------
# 2. LatestFrameCameraReader: Stale Frame Drop, Auto-Reconnect & 4K Preview Cap
# ---------------------------------------------------------------------------
def test_latest_frame_camera_reader_drop_and_auto_reconnect() -> None:
    # (a) Latest-frame overwrite drops stale frames without queue lag
    produced = {"seq": 0}

    class _FastProducerCap:
        def __init__(self) -> None:
            self._open = True

        def isOpened(self) -> bool:
            return self._open

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return 64.0
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return 48.0
            if prop_id == cv2.CAP_PROP_FPS:
                return 30.0
            return 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self._open:
                return False, None
            produced["seq"] += 1
            seq = produced["seq"]
            frame = np.full((48, 64, 3), min(255, seq), dtype=np.uint8)
            time.sleep(0.002)
            return True, frame

        def release(self) -> None:
            self._open = False

    with LatestFrameCameraReader(
        "webcam://0",
        capture_factory=lambda _target: _FastProducerCap(),
        backoff_initial_s=0.02,
        backoff_max_s=0.08,
    ) as reader:
        # Let background daemon produce many frames while consumer is idle
        deadline = time.monotonic() + 2.0
        while reader.dropped_frames < 5 and time.monotonic() < deadline:
            time.sleep(0.01)

        assert reader.connected is True
        assert reader.dropped_frames > 0

        ok, frame = reader.read(timeout_s=1.0)
        assert ok is True and frame is not None
        # Freshest frame pixel value should be near the latest produced sequence, not frame #1
        assert int(frame[0, 0, 0]) > 5

    # (b) Simulated disconnect triggers exponential-backoff auto-reconnect
    attempt = {"count": 0}
    reconnected_frame_ready = threading.Event()

    class _FlakyCap:
        def __init__(self, generation: int) -> None:
            self._gen = generation
            self._reads = 0
            self._open = True

        def isOpened(self) -> bool:
            return self._open

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return 64.0
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return 48.0
            return 25.0 if prop_id == cv2.CAP_PROP_FPS else 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self._open:
                return False, None
            self._reads += 1
            if self._gen == 1 and self._reads >= 2:
                # Simulate stream drop on first connection
                self._open = False
                return False, None
            if self._gen >= 2:
                reconnected_frame_ready.set()
            val = 77 if self._gen == 1 else 200
            time.sleep(0.005)
            return True, np.full((48, 64, 3), val, dtype=np.uint8)

        def release(self) -> None:
            self._open = False

    def _flaky_factory(_target: Any) -> _FlakyCap:
        attempt["count"] += 1
        return _FlakyCap(attempt["count"])

    with LatestFrameCameraReader(
        "rtsp://cam.example.com:554/stream1",
        capture_factory=_flaky_factory,
        backoff_initial_s=0.02,
        backoff_max_s=0.08,
    ) as flaky_reader:
        assert reconnected_frame_ready.wait(timeout=3.0), "Reader did not auto-reconnect in time"
        deadline = time.monotonic() + 2.0
        while not flaky_reader.connected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert flaky_reader.reconnect_count >= 1
        assert flaky_reader.connected is True

        ok, recovered = flaky_reader.read(timeout_s=1.0)
        assert ok is True and recovered is not None
        assert int(recovered[0, 0, 0]) == 200

    # (c) resize_for_preview caps 4K (3840x2160) to 1280x720 and preserves smaller frames
    uhd_frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    preview_uhd = resize_for_preview(uhd_frame, max_width=1280)
    assert preview_uhd.shape == (720, 1280, 3)

    small_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    preview_small = resize_for_preview(small_frame, max_width=1280)
    assert preview_small.shape == (360, 640, 3)


# ---------------------------------------------------------------------------
# 3. Evidence Snapshot Save, Privacy Blur, Path-Traversal Guard & Retention Prune
# ---------------------------------------------------------------------------
def test_evidence_snapshot_save_privacy_and_retention_prune(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    frame = rng.integers(30, 220, size=(720, 1280, 3), dtype=np.uint8)
    # High-contrast pattern inside vehicle bbox so privacy blur produces a clear difference
    frame[220:420, 420:700] = 240
    frame[260:380, 460:660:10] = 15

    now_utc = datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC)
    old_utc = now_utc - timedelta(days=10)

    snap_plain = save_crossing_evidence_snapshot(
        frame,
        event_id="ev_recent_01",
        camera_code="CAM_01",
        base_dir=tmp_path,
        bbox_xyxy=(420.0, 220.0, 700.0, 420.0),
        label_text="car #1 (0.94)",
        privacy_blur=False,
        timestamp_utc=now_utc,
    )
    assert snap_plain == (tmp_path / "data" / "evidence" / "CAM_01" / "2026-12-13" / "ev_recent_01.jpg").resolve()
    assert snap_plain.is_file()
    plain_bytes = snap_plain.read_bytes()
    assert 0 < len(plain_bytes) < 150_000

    snap_blur = save_crossing_evidence_snapshot(
        frame,
        event_id="ev_recent_blur",
        camera_code="CAM_01",
        base_dir=tmp_path,
        bbox_xyxy=(420.0, 220.0, 700.0, 420.0),
        label_text="car #1 (0.94)",
        privacy_blur=True,
        timestamp_utc=now_utc,
    )
    assert snap_blur.is_file()
    blur_bytes = snap_blur.read_bytes()
    assert 0 < len(blur_bytes) < 150_000
    assert blur_bytes != plain_bytes

    # Path traversal rejection
    for bad_cam, bad_ev in (("../evil", "ev1"), ("CAM_01", "../evil"), ("CAM/01", "ev1")):
        with pytest.raises(ValueError):
            save_crossing_evidence_snapshot(
                frame,
                event_id=bad_ev,
                camera_code=bad_cam,
                base_dir=tmp_path,
                timestamp_utc=now_utc,
            )

    # Save an expired snapshot (10 days old) and set its mtime back 10 days
    snap_old = save_crossing_evidence_snapshot(
        frame,
        event_id="ev_expired_01",
        camera_code="CAM_OLD",
        base_dir=tmp_path,
        bbox_xyxy=(420.0, 220.0, 700.0, 420.0),
        timestamp_utc=old_utc,
    )
    old_ts = old_utc.timestamp()
    os.utime(snap_old, (old_ts, old_ts))
    assert snap_old.is_file()

    prune_stats = prune_expired_evidence(
        tmp_path / "data" / "evidence",
        retention_days=7,
        now_utc=now_utc,
    )
    assert prune_stats["deleted_files"] == 1
    assert prune_stats["freed_bytes"] > 0
    assert not snap_old.exists()
    assert not (tmp_path / "data" / "evidence" / "CAM_OLD").exists()
    assert snap_plain.is_file()
    assert snap_blur.is_file()


# ---------------------------------------------------------------------------
# 4. ONNXEdgeDetector (ONNX Runtime & OpenVINO) + Graceful PyTorch Fallback
# ---------------------------------------------------------------------------
def test_onnx_edge_detector_onnxruntime_and_openvino(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    onnx_file = _build_synthetic_yolo_onnx(tmp_path / "yolo26_nano_64.onnx", input_size=64)
    frame_bgr = np.full((360, 640, 3), 120, dtype=np.uint8)

    for backend_name in ("onnxruntime", "openvino"):
        det = ONNXEdgeDetector(
            onnx_path=onnx_file,
            model_key="yolo26",
            backend=backend_name,
            device="cpu",
            imgsz=64,
            coco_to_vn6=False,
        )
        res = det.predict(frame_bgr, conf_threshold=0.50)
        assert isinstance(res, sv.Detections)
        assert len(res) == 2
        assert res.confidence is not None
        assert res.class_id is not None

        # Verify pixel-space scaling from 64x64 -> 640x360 (scale_x=10, scale_y=5.625)
        assert np.all(res.xyxy[:, 0] >= 0.0) and np.all(res.xyxy[:, 2] <= 640.0)
        assert np.all(res.xyxy[:, 1] >= 0.0) and np.all(res.xyxy[:, 3] <= 360.0)
        assert set(res.class_id.tolist()) == {2, 4}
        # First box x1=10 -> 100.0, x2=42 -> 420.0
        car_idx = int(np.where(res.class_id == 2)[0][0])
        assert res.xyxy[car_idx, 0] == pytest.approx(100.0, abs=1.0)
        assert res.xyxy[car_idx, 2] == pytest.approx(420.0, abs=1.0)

    # Graceful fallback in create_detector(..., inference_backend="openvino") when .onnx is missing
    fallback_called: dict[str, Any] = {}

    class _DummyPyTorchYOLO(BaseDetector):
        def __init__(self, **kwargs: Any) -> None:
            fallback_called.update(kwargs)

        def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
            return sv.Detections.empty()

    monkeypatch.setattr(detector_adapters, "discover_onnx_weight", lambda *a, **kw: None)
    monkeypatch.setattr(detector_adapters, "YOLO26Detector", _DummyPyTorchYOLO)

    det_fallback = detector_adapters.create_detector(
        model_key="yolo26",
        variant="nano",
        device="cpu",
        inference_backend="openvino",
    )
    assert isinstance(det_fallback, _DummyPyTorchYOLO)
    assert fallback_called["device"] == "cpu"


# ---------------------------------------------------------------------------
# 5. AlertDispatcher Filtering, Cooldown, Telegram, Webhook & SSRF Blocking
# ---------------------------------------------------------------------------
def test_alert_dispatcher_filtering_cooldown_telegram_webhook_and_ssrf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (a) should_trigger_alert filtering
    rule_cfg = {
        "enabled": True,
        "filter_classes": ["truck", "container_trailer"],
        "filter_directions": ["inbound"],
    }
    assert should_trigger_alert(rule_cfg, "truck", "inbound_north_to_south") is True
    assert should_trigger_alert(rule_cfg, "car", "inbound_north_to_south") is False
    assert should_trigger_alert(rule_cfg, "truck", "outbound_south_to_north") is False
    assert should_trigger_alert({**rule_cfg, "enabled": False}, "truck", "inbound_north_to_south") is False

    # Mock DNS for public webhook domain so zero external DNS/network calls happen
    def _fake_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        if host == "hooks.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        raise socket.gaierror(f"Blocked unmocked DNS lookup for {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)

    # (b) Mocked Telegram sendPhoto, sendMessage & token scrubbing on error
    secret_token = "999888777:AAH_SUPER_SECRET_BOT_TOKEN"
    recorded_requests: list[tuple[str, str]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append((request.method, str(request.url)))
        if "fail_case" in str(request.url):
            raise httpx.ConnectError(f"Failed connecting to https://api.telegram.org/bot{secret_token}/sendMessage")
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    mock_client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    try:
        # sendPhoto when snapshot exists
        snap_file = tmp_path / "snap.jpg"
        snap_file.write_bytes(b"\xff\xd8\xff\xd9")
        ok_photo, detail_photo = send_telegram_alert(
            bot_token=secret_token,
            chat_id="-10012345",
            caption="Truck crossed",
            snapshot_path=snap_file,
            client=mock_client,
        )
        assert ok_photo is True
        assert "sendPhoto" in detail_photo
        assert recorded_requests[-1][1].endswith("/sendPhoto")

        # sendMessage when no snapshot
        ok_msg, detail_msg = send_telegram_alert(
            bot_token=secret_token,
            chat_id="-10012345",
            caption="Truck crossed",
            snapshot_path=None,
            client=mock_client,
        )
        assert ok_msg is True
        assert "sendMessage" in detail_msg
        assert recorded_requests[-1][1].endswith("/sendMessage")

        # Token scrubbing on error
        def _err_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(f"Connection refused for bot{secret_token}")

        with httpx.Client(transport=httpx.MockTransport(_err_handler)) as err_client:
            ok_err, detail_err = send_telegram_alert(
                bot_token=secret_token,
                chat_id="-10012345",
                caption="test",
                client=err_client,
            )
        assert ok_err is False
        assert secret_token not in detail_err
        assert "***" in detail_err

        # (c) Mocked HTTPS webhook delivery
        ok_wh, detail_wh = send_webhook_alert(
            webhook_url="https://hooks.example.com/vn-toll",
            payload={"event_type": "vehicle_crossing", "vehicle_class": "truck"},
            client=mock_client,
        )
        assert ok_wh is True
        assert "200" in detail_wh

        # (d) Strict SSRF rejection
        for ssrf_url in (
            "http://127.0.0.1/hook",
            "http://169.254.169.254/latest",
            "http://192.168.1.10/hook",
        ):
            ok_ssrf, detail_ssrf = send_webhook_alert(
                webhook_url=ssrf_url,
                payload={"event_type": "test"},
                client=mock_client,
            )
            assert ok_ssrf is False
            assert "SSRF" in detail_ssrf

        # (e) AlertDispatcher per-key cooldown suppression
        dispatcher = AlertDispatcher(
            rule_cfg={
                "enabled": True,
                "filter_classes": ["truck"],
                "filter_directions": ["inbound"],
                "telegram_enabled": True,
                "telegram_bot_token": secret_token,
                "telegram_chat_id": "-10012345",
                "webhook_enabled": True,
                "webhook_url": "https://hooks.example.com/vn-toll",
                "cooldown_s": 5.0,
            },
            client=mock_client,
        )
        try:
            enq1 = dispatcher.enqueue_crossing(
                camera_id="cam-1",
                camera_code="CAM_01",
                event_id="ev-1",
                vehicle_class="truck",
                direction="inbound_north_to_south",
                confidence=0.91,
                crossed_at_utc="2026-12-13T07:00:00+00:00",
                snapshot_path=snap_file,
            )
            # Immediate duplicate within 5.0s cooldown must be suppressed
            enq2 = dispatcher.enqueue_crossing(
                camera_id="cam-1",
                camera_code="CAM_01",
                event_id="ev-2",
                vehicle_class="truck",
                direction="inbound_north_to_south",
                confidence=0.93,
                crossed_at_utc="2026-12-13T07:00:01+00:00",
                snapshot_path=snap_file,
            )
            # Filtered-out class must not enqueue
            enq3 = dispatcher.enqueue_crossing(
                camera_id="cam-1",
                camera_code="CAM_01",
                event_id="ev-3",
                vehicle_class="car",
                direction="inbound_north_to_south",
                confidence=0.95,
                crossed_at_utc="2026-12-13T07:00:01+00:00",
            )
            assert enq1 is True
            assert enq2 is False
            assert enq3 is False
        finally:
            dispatcher.close(timeout_s=2.0)

        # 1 Telegram + 1 Webhook sent for ev-1
        assert dispatcher.sent_count == 2
        assert dispatcher.failed_count == 0
    finally:
        mock_client.close()


# ---------------------------------------------------------------------------
# 6. Alerts API: Fernet Encryption at Rest, Token Masking Preservation & Prune
# ---------------------------------------------------------------------------
def test_alerts_api_fernet_encryption_masking_and_prune(tmp_path: Path) -> None:
    workspace = _make_isolated_workspace(tmp_path)
    db_file = tmp_path / "alerts_api.db"
    fernet_key = generate_fernet_key()
    configure_fernet_key(fernet_key)

    app = create_app(
        database_url=f"sqlite:///{db_file.as_posix()}",
        project_root=workspace,
        auth_enabled=False,
    )
    plain_secret = "123456789:AAH_PHASE4_TOKEN_WXYZ"

    try:
        with TestClient(app) as client:
            put_resp = client.put(
                "/api/v1/alerts/config",
                json={
                    "enabled": True,
                    "popup_enabled": True,
                    "sound_enabled": False,
                    "filter_classes": ["truck", "bus"],
                    "filter_directions": ["inbound"],
                    "telegram_enabled": True,
                    "telegram_bot_token": plain_secret,
                    "telegram_chat_id": "-100998877",
                    "webhook_enabled": False,
                    "snapshot_retention_days": 7,
                    "cooldown_s": 3.0,
                },
            )
            assert put_resp.status_code == 200
            put_data = put_resp.json()
            assert put_data["telegram_token_configured"] is True
            assert put_data["telegram_token_masked"] == "***WXYZ"
            assert plain_secret not in json.dumps(put_data)

            # Verify raw SQLite column holds Fernet ciphertext ("enc:...")
            with sqlite3.connect(db_file) as raw_conn:
                raw_token = raw_conn.execute(
                    "SELECT telegram_bot_token FROM alert_rules LIMIT 1"
                ).fetchone()[0]
            assert isinstance(raw_token, str)
            assert raw_token.startswith("enc:")
            assert plain_secret not in raw_token

            # GET returns masked token, never plaintext
            get_resp = client.get("/api/v1/alerts/config")
            assert get_resp.status_code == 200
            get_data = get_resp.json()
            assert get_data["telegram_token_masked"] == "***WXYZ"
            assert plain_secret not in json.dumps(get_data)

            # Re-saving with masked token preserves original encrypted token
            resave_resp = client.put(
                "/api/v1/alerts/config",
                json={
                    "telegram_bot_token": "***WXYZ",
                    "cooldown_s": 4.5,
                },
            )
            assert resave_resp.status_code == 200
            assert resave_resp.json()["cooldown_s"] == pytest.approx(4.5)
            assert resave_resp.json()["telegram_token_masked"] == "***WXYZ"

            with app.state.session_factory() as session:
                rule_row = session.scalar(select(AlertRule).where(AlertRule.camera_id.is_(None)))
                assert rule_row is not None
                assert rule_row.telegram_bot_token == plain_secret

            # Seed expired + fresh snapshots and invoke POST /api/v1/alerts/prune-snapshots
            now_utc = datetime.now(UTC)
            old_utc = now_utc - timedelta(days=15)
            dummy_frame = np.full((120, 160, 3), 80, dtype=np.uint8)
            old_snap = save_crossing_evidence_snapshot(
                dummy_frame,
                event_id="ev_old_api",
                camera_code="CAM_PRUNE",
                base_dir=workspace,
                timestamp_utc=old_utc,
            )
            os.utime(old_snap, (old_utc.timestamp(), old_utc.timestamp()))

            fresh_snap = save_crossing_evidence_snapshot(
                dummy_frame,
                event_id="ev_fresh_api",
                camera_code="CAM_PRUNE",
                base_dir=workspace,
                timestamp_utc=now_utc,
            )

            prune_resp = client.post("/api/v1/alerts/prune-snapshots", params={"retention_days": 7})
            assert prune_resp.status_code == 200
            prune_body = prune_resp.json()
            assert prune_body["deleted_files"] == 1
            assert prune_body["freed_bytes"] > 0
            assert not old_snap.exists()
            assert fresh_snap.is_file()
    finally:
        configure_fernet_key(None)


# ---------------------------------------------------------------------------
# 7. E2E Worker -> Evidence Snapshot Persistence -> Snapshot API -> WS Payload
# ---------------------------------------------------------------------------
def test_worker_e2e_evidence_snapshot_api_and_ws_payload(tmp_path: Path) -> None:
    workspace = _make_isolated_workspace(tmp_path)
    db_file = tmp_path / "worker_e2e_phase4.db"

    # Generate short deterministic MP4 (640x360, 20 FPS, 36 frames) inside workspace/data/raw
    width, height, fps, n_frames = 640, 360, 20.0, 36
    video_path = workspace / "data" / "raw" / "phase4_e2e.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened(), "OpenCV VideoWriter failed to open synthetic MP4"
    try:
        for idx in range(n_frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            cv2.putText(
                frame,
                f"f={idx}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (220, 220, 220),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()

    # Deterministic mock detector moving 2 vehicles (car + truck) from y=60 -> y=310
    class _TwoCrossingMockDetector(BaseDetector):
        def __init__(self) -> None:
            self._call_idx = 0

        def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
            f = self._call_idx
            self._call_idx += 1
            # Move two well-separated vehicles smoothly across y=126 (entry) and y=216 (exit)
            y_center = 60.0 + f * 7.5
            boxes = np.array(
                [
                    [150.0, y_center - 25.0, 230.0, y_center + 25.0],
                    [390.0, y_center - 30.0, 490.0, y_center + 30.0],
                ],
                dtype=np.float32,
            )
            return sv.Detections(
                xyxy=boxes,
                confidence=np.array([0.92, 0.88], dtype=np.float32),
                class_id=np.array([2, 4], dtype=np.int64),  # car, truck
            )

    app = create_app(
        database_url=f"sqlite:///{db_file.as_posix()}",
        project_root=workspace,
        auth_enabled=False,
    )

    with TestClient(app) as client:
        with app.state.session_factory() as session:
            station = session.scalar(select(Station))
            assert station is not None
            camera = session.scalar(select(Camera).where(Camera.station_id == station.id))
            assert camera is not None
            line = session.scalar(select(CountingLine).where(CountingLine.camera_id == camera.id))
            assert line is not None

            # Align counting line cleanly to 640x360 horizontal gates (entry y=126, exit y=216)
            line.ref_width = width
            line.ref_height = height
            line.entry_line_json = [[60, 126], [580, 126]]
            line.exit_line_json = [[60, 216], [580, 216]]
            line.bidirectional = True

            run_id = str(uuid.uuid4())
            run_row = ModelRun(
                id=run_id,
                camera_id=camera.id,
                line_id=line.id,
                model_key="yolo26",
                variant="nano",
                inference_backend="openvino",
                video_path="data/raw/phase4_e2e.mp4",
                coco_to_vn6=False,
                conf_threshold=0.25,
                status="queued",
            )
            session.add(run_row)
            session.commit()
            camera_id = camera.id

        result = execute_inference_run(
            run_id=run_id,
            engine=app.state.engine,
            detector_override=_TwoCrossingMockDetector(),
            project_root=workspace,
            preview_every_n_frames=10,
            health_every_n_frames=15,
        )
        assert result["status"] == "completed"
        assert result["events_inserted"] == 2

        with app.state.session_factory() as session:
            events = list(
                session.scalars(
                    select(CrossingEvent)
                    .where(CrossingEvent.run_id == run_id)
                    .order_by(CrossingEvent.crossed_at.asc())
                ).all()
            )
            assert len(events) == 2
            for ev in events:
                assert ev.snapshot_path is not None
                assert ev.snapshot_path.startswith("data/evidence/")
                assert (workspace / ev.snapshot_path).is_file()
            first_ev_id = events[0].id
            second_ev_id = events[1].id

        # GET /api/v1/analytics/events/{id}/snapshot -> HTTP 200 image/jpeg
        snap_resp = client.get(f"/api/v1/analytics/events/{first_ev_id}/snapshot")
        assert snap_resp.status_code == 200
        assert snap_resp.headers["content-type"].startswith("image/jpeg")
        assert snap_resp.content[:2] == b"\xff\xd8"

        # Missing event ID -> 404
        missing_resp = client.get("/api/v1/analytics/events/nonexistent-event-id/snapshot")
        assert missing_resp.status_code == 404

        # Path traversal in DB snapshot_path -> 404
        with app.state.session_factory() as session:
            tampered = session.scalar(
                select(CrossingEvent).where(CrossingEvent.id == second_ev_id)
            )
            assert tampered is not None
            tampered.snapshot_path = "../configs/taxonomy.yaml"
            session.commit()
        trav_resp = client.get(f"/api/v1/analytics/events/{second_ev_id}/snapshot")
        assert trav_resp.status_code == 404

        # WebSocket _build_live_payload_sync includes snapshot_url and inference_backend
        ws_payload = _build_live_payload_sync(app.state.session_factory, camera_id)
        assert ws_payload is not None
        assert ws_payload["active_run"] is not None
        assert ws_payload["active_run"]["inference_backend"] == "openvino"
        assert ws_payload["total_count"] == 2
        ev_by_id = {row["id"]: row for row in ws_payload["recent_events"]}
        assert ev_by_id[first_ev_id]["snapshot_url"] == f"/api/v1/analytics/events/{first_ev_id}/snapshot"


# ---------------------------------------------------------------------------
# 8. Vietnamese License Plate OCR Normalization, Privacy Suppression & Alerts
# ---------------------------------------------------------------------------
def test_vn_plate_ocr_normalization_privacy_and_alert_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (a) Canonical VN plate formats (1-line, 2-line, 4-digit, 5-digit, motorbike, trailer, OCR fixes)
    assert normalize_vn_plate_text("51H-123.45") == "51H-123.45"
    assert normalize_vn_plate_text("59P1-999.99") == "59P1-999.99"
    assert normalize_vn_plate_text("30A-1234") == "30A-1234"
    assert normalize_vn_plate_text("61R-012.34") == "61R-012.34"
    assert normalize_vn_plate_text("51H\n123.45") == "51H-123.45"
    assert normalize_vn_plate_text("51H 12345") == "51H-123.45"
    assert normalize_vn_plate_text("51LD-123.45") == "51LD-123.45"
    assert normalize_vn_plate_text("5IH-I23.4S") == "51H-123.45"
    assert normalize_vn_plate_text("51H-O12.3B") == "51H-012.38"

    # Invalid / garbage text -> None
    for bad_text in ("", "   ", "05A-123.45", "00H-123.45", "HELLO WORLD", "ABC-123", "51H-123456"):
        assert normalize_vn_plate_text(bad_text) is None

    # (b) VNPlateOCR 2-line extraction, privacy_blur suppression & env toggle
    engine_calls = {"count": 0}

    def _mock_rapidocr(_img: np.ndarray) -> tuple[list[Any], Any]:
        engine_calls["count"] += 1
        return (
            [
                [[[10, 5], [70, 5], [70, 25], [10, 25]], "51H", 0.96],
                [[[10, 30], [80, 30], [80, 52], [10, 52]], "123.45", 0.94],
            ],
            None,
        )

    ocr = VNPlateOCR(engine=_mock_rapidocr)
    crop = np.full((80, 140, 3), 180, dtype=np.uint8)

    # privacy_blur=True must suppress OCR without calling engine
    assert ocr.extract_plate(crop, privacy_blur=True) is None
    assert engine_calls["count"] == 0
    assert recognize_plate_hook(crop, callback=lambda _c: "51H-123.45", privacy_blur=True) is None

    # VN_TOLL_PLATE_OCR_ENABLED=false disables OCR cleanly
    monkeypatch.setenv("VN_TOLL_PLATE_OCR_ENABLED", "false")
    assert is_plate_ocr_enabled() is False
    assert ocr.extract_plate(crop, privacy_blur=False) is None
    assert engine_calls["count"] == 0

    # Re-enable OCR and verify 2-line plate extraction
    monkeypatch.setenv("VN_TOLL_PLATE_OCR_ENABLED", "true")
    assert is_plate_ocr_enabled() is True
    assert ocr.extract_plate(crop, privacy_blur=False) == "51H-123.45"
    assert engine_calls["count"] == 1

    # (c) Telegram caption & Webhook JSON include Biển số / ocr_tag
    def _fake_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        if host == "hooks.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        raise socket.gaierror(f"Blocked unmocked DNS lookup for {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)

    captured_tg_bodies: list[dict[str, Any]] = []
    captured_wh_bodies: list[dict[str, Any]] = []

    def _capture_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "api.telegram.org" in str(request.url):
            captured_tg_bodies.append(body)
        else:
            captured_wh_bodies.append(body)
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(_capture_handler)) as mock_client:
        dispatcher = AlertDispatcher(
            rule_cfg={
                "enabled": True,
                "filter_classes": ["car"],
                "filter_directions": ["inbound"],
                "telegram_enabled": True,
                "telegram_bot_token": "111222:TEST_TOKEN",
                "telegram_chat_id": "-100555",
                "webhook_enabled": True,
                "webhook_url": "https://hooks.example.com/vn-toll-ocr",
                "cooldown_s": 0.0,
            },
            client=mock_client,
        )
        try:
            enqueued = dispatcher.enqueue_crossing(
                camera_id="cam-ocr",
                camera_code="CAM_OCR",
                event_id="ev-ocr-1",
                vehicle_class="car",
                direction="inbound_north_to_south",
                confidence=0.95,
                crossed_at_utc="2026-12-13T08:00:00+00:00",
                ocr_tag="51H-123.45",
            )
            assert enqueued is True
        finally:
            dispatcher.close(timeout_s=2.0)

        assert dispatcher.sent_count == 2
        assert len(captured_tg_bodies) == 1
        assert "Biển số: 51H-123.45" in captured_tg_bodies[0]["text"]
        assert len(captured_wh_bodies) == 1
        assert captured_wh_bodies[0]["ocr_tag"] == "51H-123.45"
