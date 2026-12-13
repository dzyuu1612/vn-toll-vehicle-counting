"""Step 9 Comprehensive Security, QA Regression, Alembic Migration & Concurrency/Load Test Suite."""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError
from starlette.websockets import WebSocketDisconnect

from backend.main import create_app
from backend.security import (
    configure_fernet_key,
    decrypt_stream_uri,
    generate_fernet_key,
    load_auth_config,
)
from backend.security_hygiene import validate_stream_or_video_source
from database.models import (
    Camera,
    CountAggregate5m,
    CountingLine,
    CrossingEvent,
    ModelRun,
    Station,
)
from database.session import create_db_engine
from vn_traffic.config import get_project_root
from vn_traffic.privacy import (
    anonymize_vehicle_regions,
    assert_event_payload_privacy_safe,
)

_JWT_TEST_SECRET = "s" * 48
_TEST_USERS = {
    "adm": ("AdmPass!123", "admin"),
    "ops": ("OpsPass!123", "operator"),
    "aud": ("AudPass!123", "auditor"),
}
_TEST_API_KEYS = {
    "edge-key-secret-01": ("edge-gw", "operator"),
}


def _make_isolated_workspace(tmp_path: Path) -> Path:
    """Create an isolated workspace directory with `configs/` and `data/raw/`."""
    real_root = get_project_root()
    fake_root = tmp_path / "workspace"
    (fake_root / "configs").mkdir(parents=True, exist_ok=True)
    (fake_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    for yaml_file in (real_root / "configs").glob("*.yaml"):
        shutil.copy2(yaml_file, fake_root / "configs" / yaml_file.name)
    return fake_root


def _assert_owasp_headers(headers: Any) -> None:
    """Verify mandatory OWASP security headers on HTTP responses."""
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("x-frame-options") == "DENY"
    assert headers.get("referrer-policy")
    assert headers.get("permissions-policy")
    assert headers.get("cross-origin-opener-policy")
    assert headers.get("content-security-policy")


def _percentile_ms(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(sorted_values[lo], 2)
    frac = rank - lo
    val = sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])
    return round(val, 2)


# ---------------------------------------------------------------------------
# 1. 3-Role RBAC + JWT + HttpOnly Cookie + X-API-Key + WebSocket Auth Matrix
# ---------------------------------------------------------------------------
def test_rbac_jwt_cookie_apikey_websocket_and_prod_secret_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _make_isolated_workspace(tmp_path)
    db_file = tmp_path / "rbac_matrix.db"
    app = create_app(
        database_url=f"sqlite:///{db_file.as_posix()}",
        project_root=workspace,
        auth_enabled=True,
        jwt_secret=_JWT_TEST_SECRET,
        users_override=_TEST_USERS,
        api_keys_override=_TEST_API_KEYS,
    )

    with TestClient(app) as client:
        # Unauthenticated probes -> 401 with WWW-Authenticate: Bearer; /health -> 200
        for protected_path in (
            "/api/v1/stations",
            "/api/v1/analytics/summary",
            "/api/v1/security/status",
        ):
            unauth = client.get(protected_path)
            assert unauth.status_code == 401
            assert unauth.headers.get("www-authenticate") == "Bearer"

        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["auth_enabled"] is True

        # Invalid login -> 401
        bad_login = client.post(
            "/api/v1/auth/login",
            json={"username": "aud", "password": "WrongPassword!"},
        )
        assert bad_login.status_code == 401

        # Auditor login -> HttpOnly cookie + Bearer JWT
        aud_login = client.post(
            "/api/v1/auth/login",
            json={"username": "aud", "password": _TEST_USERS["aud"][0]},
        )
        assert aud_login.status_code == 200
        set_cookie_hdr = aud_login.headers.get("set-cookie", "")
        assert "httponly" in set_cookie_hdr.lower()
        assert "vn_toll_access_token=" in set_cookie_hdr
        aud_token = aud_login.json()["access_token"]
        aud_headers = {"Authorization": f"Bearer {aud_token}"}

        # Clear TestClient cookie jar so each client/header check tests its explicit auth mechanism
        client.cookies.clear()

        assert client.get("/api/v1/auth/me", headers=aud_headers).status_code == 200
        assert client.get("/api/v1/stations", headers=aud_headers).status_code == 200
        cams_resp = client.get("/api/v1/cameras", headers=aud_headers)
        assert cams_resp.status_code == 200
        seeded_cam_id = cams_resp.json()[0]["id"]
        seeded_station_id = cams_resp.json()[0]["station_id"]

        assert client.get("/api/v1/analytics/summary", headers=aud_headers).status_code == 200
        assert (
            client.get("/api/v1/analytics/export?format=csv", headers=aud_headers).status_code
            == 200
        )

        # Auditor forbidden on write/admin endpoints -> 403
        line_payload = {
            "line_code": "virtual_loop_01",
            "name": "RBAC Test Line",
            "entry_line": [[100, 150], [500, 150]],
            "exit_line": [[100, 240], [500, 240]],
        }
        station_payload = {"station_code": "ST_RBAC_01", "name": "Tram RBAC"}
        camera_payload = {
            "station_id": seeded_station_id,
            "camera_code": "CAM_RBAC_01",
            "name": "Cam RBAC",
            "stream_uri": "rtsp://10.0.0.5:554/stream1",
            "source_type": "rtsp",
        }
        job_payload = {"camera_id": seeded_cam_id, "model_key": "rf_detr", "variant": "nano"}

        assert client.post("/api/v1/stations", json=station_payload, headers=aud_headers).status_code == 403
        assert client.post("/api/v1/cameras", json=camera_payload, headers=aud_headers).status_code == 403
        assert (
            client.put(
                f"/api/v1/cameras/{seeded_cam_id}/lines",
                json=line_payload,
                headers=aud_headers,
            ).status_code
            == 403
        )
        assert client.post("/api/v1/jobs/start", json=job_payload, headers=aud_headers).status_code == 403
        assert client.get("/api/v1/security/status", headers=aud_headers).status_code == 403

        # Operator Bearer token AND X-API-Key
        ops_login = client.post(
            "/api/v1/auth/login",
            json={"username": "ops", "password": _TEST_USERS["ops"][0]},
        )
        assert ops_login.status_code == 200
        ops_token = ops_login.json()["access_token"]
        client.cookies.clear()

        for op_headers in (
            {"Authorization": f"Bearer {ops_token}"},
            {"X-API-Key": "edge-key-secret-01"},
        ):
            assert (
                client.put(
                    f"/api/v1/cameras/{seeded_cam_id}/lines",
                    json=line_payload,
                    headers=op_headers,
                ).status_code
                == 200
            )
            assert client.post("/api/v1/stations", json=station_payload, headers=op_headers).status_code == 403
            assert client.post("/api/v1/cameras", json=camera_payload, headers=op_headers).status_code == 403
            assert client.get("/api/v1/security/status", headers=op_headers).status_code == 403

        # Admin Bearer token
        adm_login = client.post(
            "/api/v1/auth/login",
            json={"username": "adm", "password": _TEST_USERS["adm"][0]},
        )
        assert adm_login.status_code == 200
        adm_token = adm_login.json()["access_token"]
        client.cookies.clear()
        adm_headers = {"Authorization": f"Bearer {adm_token}"}

        st_create = client.post("/api/v1/stations", json=station_payload, headers=adm_headers)
        assert st_create.status_code == 201
        new_station_id = st_create.json()["id"]

        cam_create = client.post(
            "/api/v1/cameras",
            json={**camera_payload, "station_id": new_station_id},
            headers=adm_headers,
        )
        assert cam_create.status_code == 201
        sec_status = client.get("/api/v1/security/status", headers=adm_headers)
        assert sec_status.status_code == 200
        assert sec_status.json()["auth_enabled"] is True

        # WebSocket auth matrix: unauthenticated rejected with code 1008; ?token=auditor succeeds
        with pytest.raises(WebSocketDisconnect) as ws_exc:
            with client.websocket_connect(f"/ws/v1/cameras/{seeded_cam_id}/live") as ws:
                ws.receive_json()
        assert ws_exc.value.code == 1008

        with client.websocket_connect(
            f"/ws/v1/cameras/{seeded_cam_id}/live?token={aud_token}"
        ) as ws:
            live_payload = ws.receive_json()
            assert live_payload["camera_id"] == seeded_cam_id
            assert "total_count" in live_payload
            assert "counts_by_class" in live_payload

    # Cookie-only auth on a fresh TestClient + /auth/logout clearing access
    with TestClient(app) as cookie_client:
        login_res = cookie_client.post(
            "/api/v1/auth/login",
            json={"username": "adm", "password": _TEST_USERS["adm"][0]},
        )
        assert login_res.status_code == 200
        me_cookie = cookie_client.get("/api/v1/auth/me")
        assert me_cookie.status_code == 200
        assert me_cookie.json()["auth_method"] == "cookie"
        assert cookie_client.get("/api/v1/security/status").status_code == 200

        logout_res = cookie_client.post("/api/v1/auth/logout")
        assert logout_res.status_code == 200
        assert cookie_client.get("/api/v1/security/status").status_code == 401

    # Production weak-secret & placeholder secret guards
    monkeypatch.setenv("VN_TOLL_ENV", "production")
    with pytest.raises(RuntimeError):
        load_auth_config(auth_enabled=True, jwt_secret="short")
    with pytest.raises(RuntimeError):
        load_auth_config(
            auth_enabled=True,
            jwt_secret="REPLACE_WITH_GENERATED_JWT_SECRET_LONG_ENOUGH_12345",
        )
    # Missing VN_TOLL_FERNET_KEY in production (when users_override is None) must fail closed
    monkeypatch.setenv("VN_TOLL_ADMIN_PASSWORD", "StrongProdAdminPass!2026")
    monkeypatch.delenv("VN_TOLL_FERNET_KEY", raising=False)
    configure_fernet_key(None)
    with pytest.raises(RuntimeError):
        load_auth_config(auth_enabled=True, jwt_secret="s" * 48)


# ---------------------------------------------------------------------------
# 2. Fernet AES-128-CBC + HMAC-SHA256 Encryption-at-Rest (enc:)
# ---------------------------------------------------------------------------
def test_fernet_encryption_at_rest_and_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VN_TOLL_FERNET_KEY", raising=False)
    workspace = _make_isolated_workspace(tmp_path)
    db_file = tmp_path / "fernet_at_rest.db"
    key = generate_fernet_key()
    secret_uri = "rtsp://toll_cam:SuperS3cret@Pass#99@10.20.30.40:554/h264"

    try:
        app = create_app(
            database_url=f"sqlite:///{db_file.as_posix()}",
            project_root=workspace,
            auth_enabled=False,
            fernet_key=key,
        )
        with TestClient(app) as client:
            stations = client.get("/api/v1/stations").json()
            station_id = stations[0]["id"]
            resp = client.post(
                "/api/v1/cameras",
                json={
                    "station_id": station_id,
                    "camera_code": "CAM_FERNET_01",
                    "name": "Encrypted Cam",
                    "stream_uri": secret_uri,
                    "source_type": "rtsp",
                },
            )
            assert resp.status_code == 201
            api_uri = resp.json()["stream_uri"]
            assert "***" in api_uri
            assert "SuperS3cret" not in api_uri
            assert "enc:" not in api_uri

        # Direct sqlite3 inspection + WAL checkpoint so raw file bytes are also checked
        raw_conn = sqlite3.connect(str(db_file))
        try:
            raw_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            row = raw_conn.execute(
                "SELECT stream_uri FROM cameras WHERE camera_code = ?",
                ("CAM_FERNET_01",),
            ).fetchone()
        finally:
            raw_conn.close()

        assert row is not None
        raw_stored = str(row[0])
        assert raw_stored.startswith("enc:")
        assert "SuperS3cret" not in raw_stored
        assert b"SuperS3cret" not in db_file.read_bytes()
        wal_file = Path(f"{db_file}-wal")
        if wal_file.exists():
            assert b"SuperS3cret" not in wal_file.read_bytes()

        assert decrypt_stream_uri(raw_stored, key=key) == secret_uri

        # Without active Fernet key, decrypting enc: raises RuntimeError
        configure_fernet_key(None)
        with pytest.raises(RuntimeError):
            decrypt_stream_uri(raw_stored, key=None)
    finally:
        configure_fernet_key(None)


# ---------------------------------------------------------------------------
# 3. Path Traversal (SAFE_CODE_PATTERN) & Anti-SSRF Matrix
# ---------------------------------------------------------------------------
def test_path_traversal_safe_code_and_anti_ssrf_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _make_isolated_workspace(tmp_path)
    db_file = tmp_path / "ssrf_matrix.db"
    app = create_app(
        database_url=f"sqlite:///{db_file.as_posix()}",
        project_root=workspace,
        auth_enabled=False,
    )

    ssrf_vectors = [
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.169.254:80/latest/meta-data/?x=@8.8.8.8",
        "http://localhost:8000/api/?next=@8.8.8.8",
        "http://metadata.google.internal:80/computeMetadata/v1/?x=@8.8.8.8",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "rtsp://127.0.0.1:554/live",
        "rtsp://100.64.0.1:554/cgnat",
        "http://[::1]:8000/",
        "http://localhost:8000/api",
        "http://0.0.0.0:8000/",
        "http://100.100.100.200/latest/meta-data",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://10.0.0.5:8080/internal-admin",
        "https://192.168.1.1/admin",
    ]

    for vec in ssrf_vectors:
        with pytest.raises((ValueError, HTTPException)):
            validate_stream_or_video_source(
                vec,
                allowed_local_dirs=[workspace / "data" / "raw"],
                base_dir=workspace,
            )

    with TestClient(app) as client:
        stations = client.get("/api/v1/stations").json()
        station_id = stations[0]["id"]
        cameras = client.get("/api/v1/cameras").json()
        cam_id = cameras[0]["id"]

        # Path traversal codes rejected by SAFE_CODE_PATTERN -> 422
        assert (
            client.post(
                "/api/v1/cameras",
                json={
                    "station_id": station_id,
                    "camera_code": "../escape",
                    "name": "Bad Cam",
                    "stream_uri": "rtsp://10.0.0.5:554/stream1",
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/stations",
                json={"station_code": "bad/code", "name": "Bad Station"},
            ).status_code
            == 422
        )
        assert (
            client.put(
                f"/api/v1/cameras/{cam_id}/lines",
                json={
                    "line_code": "a..b/c",
                    "entry_line": [[100, 150], [500, 150]],
                    "exit_line": [[100, 240], [500, 240]],
                },
            ).status_code
            == 422
        )

        # All SSRF vectors rejected via POST /api/v1/cameras -> 400
        for idx, vec in enumerate(ssrf_vectors):
            resp = client.post(
                "/api/v1/cameras",
                json={
                    "station_id": station_id,
                    "camera_code": f"CAM_SSRF_{idx}",
                    "name": f"SSRF {idx}",
                    "stream_uri": vec,
                    "source_type": "rtsp",
                },
            )
            assert resp.status_code == 400, f"Expected 400 for SSRF vector: {vec}"

        # Private LAN RTSP allowed when VN_TOLL_ALLOW_PRIVATE_LAN_RTSP=true
        monkeypatch.setenv("VN_TOLL_ALLOW_PRIVATE_LAN_RTSP", "true")
        lan_ok = client.post(
            "/api/v1/cameras",
            json={
                "station_id": station_id,
                "camera_code": "CAM_LAN_OK",
                "name": "On-Prem CCTV",
                "stream_uri": "rtsp://10.0.0.5:554/stream1",
                "source_type": "rtsp",
            },
        )
        assert lan_ok.status_code == 201

        # Private LAN RTSP blocked when VN_TOLL_ALLOW_PRIVATE_LAN_RTSP=false
        monkeypatch.setenv("VN_TOLL_ALLOW_PRIVATE_LAN_RTSP", "false")
        lan_blocked = client.post(
            "/api/v1/cameras",
            json={
                "station_id": station_id,
                "camera_code": "CAM_LAN_BLOCKED",
                "name": "Blocked CCTV",
                "stream_uri": "rtsp://10.0.0.5:554/stream1",
                "source_type": "rtsp",
            },
        )
        assert lan_blocked.status_code == 400

        # Explicit null on non-nullable PATCH /cameras/{id} rejected with 400 (no 500 IntegrityError)
        null_patch = client.patch(
            f"/api/v1/cameras/{cam_id}",
            json={"name": None},
        )
        assert null_patch.status_code == 400


# ---------------------------------------------------------------------------
# 4. Sliding-Window Rate Limiter (429) & OWASP Security Headers
# ---------------------------------------------------------------------------
def test_sliding_window_rate_limiter_and_owasp_headers(tmp_path: Path) -> None:
    workspace = _make_isolated_workspace(tmp_path)
    db_file = tmp_path / "ratelimit.db"
    app = create_app(
        database_url=f"sqlite:///{db_file.as_posix()}",
        project_root=workspace,
        auth_enabled=True,
        jwt_secret=_JWT_TEST_SECRET,
        users_override=_TEST_USERS,
        rate_limit_rpm=4,
        auth_rate_limit_rpm=2,
    )

    with TestClient(app) as client:
        # 1st and 2nd auth login succeed; 3rd rapid call returns 429 with Retry-After + OWASP headers
        r1 = client.post(
            "/api/v1/auth/login",
            json={"username": "aud", "password": _TEST_USERS["aud"][0]},
        )
        assert r1.status_code == 200
        _assert_owasp_headers(r1.headers)
        aud_token = r1.json()["access_token"]
        client.cookies.clear()

        r2 = client.post(
            "/api/v1/auth/login",
            json={"username": "aud", "password": _TEST_USERS["aud"][0]},
        )
        assert r2.status_code == 200
        _assert_owasp_headers(r2.headers)
        client.cookies.clear()

        r3 = client.post(
            "/api/v1/auth/login",
            json={"username": "aud", "password": _TEST_USERS["aud"][0]},
        )
        assert r3.status_code == 429
        assert int(r3.headers.get("retry-after", "0")) >= 1
        _assert_owasp_headers(r3.headers)

        # General API bucket (rate_limit_rpm=4): 5th call returns 429
        auth_hdr = {"Authorization": f"Bearer {aud_token}"}
        for _ in range(4):
            ok_resp = client.get("/api/v1/stations", headers=auth_hdr)
            assert ok_resp.status_code == 200
            _assert_owasp_headers(ok_resp.headers)

        limited_resp = client.get("/api/v1/stations", headers=auth_hdr)
        assert limited_resp.status_code == 429
        assert int(limited_resp.headers.get("retry-after", "0")) >= 1
        _assert_owasp_headers(limited_resp.headers)

        # /api/v1/health remains exempt from rate limiting
        for _ in range(6):
            health_resp = client.get("/api/v1/health")
            assert health_resp.status_code == 200
            _assert_owasp_headers(health_resp.headers)


# ---------------------------------------------------------------------------
# 5. Privacy Anonymization & PII Payload Guard
# ---------------------------------------------------------------------------
def test_privacy_anonymization_and_pii_payload_guard() -> None:
    # High-frequency checkerboard BGR image (120x160x3)
    grid = ((np.indices((120, 160)).sum(axis=0) % 2) * 255).astype(np.uint8)
    frame = np.stack([grid, grid, grid], axis=-1)

    bboxes = [
        [0.0, 0.0, 2.0, 2.0],       # tiny edge-clamped bbox
        [40.0, 20.0, 120.0, 100.0], # normal vehicle bbox (w=80, h=80)
    ]
    anonymized = anonymize_vehicle_regions(frame, bboxes_xyxy=bboxes)

    # Regions outside all bounding boxes must remain untouched
    assert np.array_equal(anonymized[105:, :], frame[105:, :])
    assert np.array_equal(anonymized[:, 125:], frame[:, 125:])

    # Plate band (bottom 38%: y in [70, 100)) and upper face band (top 28%: y in [20, 42)) smoothed
    plate_orig_std = float(np.std(frame[70:100, 40:120]))
    plate_blur_std = float(np.std(anonymized[70:100, 40:120]))
    assert plate_blur_std < plate_orig_std

    face_orig_std = float(np.std(frame[20:42, 40:120]))
    face_blur_std = float(np.std(anonymized[20:42, 40:120]))
    assert face_blur_std < face_orig_std

    # PII guard allows clean crossing payload and blocks forbidden PII keys
    valid_payload = {
        "id": str(uuid.uuid4()),
        "camera_id": "cam-1",
        "run_id": "run-1",
        "line_id": "line-1",
        "track_id": 7,
        "vehicle_class": "car",
        "direction": "inbound_north_to_south",
        "confidence": 0.91,
    }
    assert_event_payload_privacy_safe(valid_payload)

    with pytest.raises(ValueError):
        assert_event_payload_privacy_safe({**valid_payload, "license_plate": "51A-12345"})

    with pytest.raises(ValueError):
        assert_event_payload_privacy_safe({**valid_payload, "meta": {"face_crop": "base64..."}})


# ---------------------------------------------------------------------------
# 6. Alembic Migration 0001 -> 0002 Round-Trip
# ---------------------------------------------------------------------------
def test_alembic_migration_0001_0002_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "alembic_roundtrip.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    alembic_ini = get_project_root() / "database" / "alembic.ini"
    cfg = Config(str(alembic_ini))

    def _current_revision_and_schema() -> tuple[str, set[str], str, set[str], set[str]]:
        eng = create_db_engine(db_url)
        try:
            with eng.connect() as conn:
                rev = str(conn.execute(text("SELECT version_num FROM alembic_version")).scalar())
            insp = inspect(eng)
            tables = set(insp.get_table_names())
            cam_cols = {col["name"]: str(col["type"]).upper() for col in insp.get_columns("cameras")}
            event_cols = {col["name"] for col in insp.get_columns("crossing_events")}
            run_cols = {col["name"] for col in insp.get_columns("model_runs")}
            return rev, tables, cam_cols["stream_uri"], event_cols, run_cols
        finally:
            eng.dispose()

    command.upgrade(cfg, "head")
    rev_head, tables_head, uri_type_head, event_cols_head, run_cols_head = (
        _current_revision_and_schema()
    )
    assert rev_head == "0003_phase4_surveillance_alerts"
    assert "TEXT" in uri_type_head
    assert {
        "stations",
        "cameras",
        "counting_lines",
        "model_runs",
        "crossing_events",
        "count_aggregates_5m",
        "system_health_logs",
        "alert_rules",
    }.issubset(tables_head)
    assert {"snapshot_path", "ocr_tag"}.issubset(event_cols_head)
    assert "inference_backend" in run_cols_head

    command.downgrade(cfg, "0001_initial_vn_toll")
    rev_down, tables_down, uri_type_down, event_cols_down, run_cols_down = (
        _current_revision_and_schema()
    )
    assert rev_down == "0001_initial_vn_toll"
    assert "VARCHAR" in uri_type_down or "512" in uri_type_down
    assert "alert_rules" not in tables_down
    assert "snapshot_path" not in event_cols_down
    assert "inference_backend" not in run_cols_down

    command.upgrade(cfg, "head")
    rev_reup, tables_reup, uri_type_reup, event_cols_reup, run_cols_reup = (
        _current_revision_and_schema()
    )
    assert rev_reup == "0003_phase4_surveillance_alerts"
    assert "TEXT" in uri_type_reup
    assert "alert_rules" in tables_reup
    assert "snapshot_path" in event_cols_reup
    assert "inference_backend" in run_cols_reup


# ---------------------------------------------------------------------------
# 7. Multi-Thread Concurrency & Soak/Load Test (SQLite WAL) + Report JSON
# ---------------------------------------------------------------------------
def test_multithread_wal_concurrency_load_and_report_generation(tmp_path: Path) -> None:
    workspace = _make_isolated_workspace(tmp_path)
    db_file = tmp_path / "wal_load_test.db"
    app = create_app(
        database_url=f"sqlite:///{db_file.as_posix()}",
        project_root=workspace,
        auth_enabled=False,
        rate_limit_rpm=10_000,
    )

    vn6_classes = ("motorbike", "bicycle", "car", "bus", "truck", "container_trailer")
    directions = ("inbound_north_to_south", "outbound_south_to_north")
    base_time = datetime(2026, 12, 7, 10, 0, 0, tzinfo=UTC)

    with TestClient(app) as client:
        health_data = client.get("/api/v1/health").json()
        wal_verified = str(health_data.get("sqlite_journal_mode", "")).lower() == "wal"
        assert wal_verified

        # Setup camera, line, and ModelRun in DB
        with app.state.session_factory() as session:
            station = session.scalar(select(Station))
            assert station is not None
            camera = session.scalar(select(Camera).where(Camera.station_id == station.id))
            assert camera is not None
            line = session.scalar(select(CountingLine).where(CountingLine.camera_id == camera.id))
            assert line is not None

            run = ModelRun(
                id=str(uuid.uuid4()),
                camera_id=camera.id,
                line_id=line.id,
                model_key="rf_detr",
                variant="nano",
                status="running",
                total_frames=2400,
                processed_frames=1200,
                avg_detector_fps=45.0,
                avg_e2e_fps=38.0,
            )
            session.add(run)
            session.commit()
            camera_id = camera.id
            line_id = line.id
            run_id = run.id

        writer_count = 4
        events_per_writer = 60
        batch_size = 15
        dup_attempts_per_writer = 2

        def _writer_task(writer_idx: int) -> int:
            ignored_dups = 0
            session_factory = app.state.session_factory
            for batch_start in range(0, events_per_writer, batch_size):
                with session_factory() as db:
                    batch_records: list[tuple[datetime, str, str, float]] = []
                    for offset in range(batch_size):
                        seq = batch_start + offset
                        global_idx = writer_idx * events_per_writer + seq
                        crossed_at = base_time + timedelta(seconds=global_idx * 5)
                        v_cls = vn6_classes[global_idx % len(vn6_classes)]
                        direction = directions[global_idx % len(directions)]
                        conf = round(0.75 + (global_idx % 20) * 0.01, 4)

                        ev = CrossingEvent(
                            id=str(uuid.uuid4()),
                            crossed_at=crossed_at,
                            camera_id=camera_id,
                            run_id=run_id,
                            line_id=line_id,
                            track_id=1000 + global_idx,
                            class_id=global_idx % len(vn6_classes),
                            vehicle_class=v_cls,
                            direction=direction,
                            confidence=conf,
                            frame_idx=global_idx * 10,
                            pts_ms=float(global_idx * 400),
                            anchor_x=320.0,
                            anchor_y=200.0,
                            dwell_ms=120.0,
                        )
                        # Insert unique row first so SQLite acquires RESERVED lock (busy_timeout applies)
                        with db.begin_nested():
                            db.add(ev)
                            db.flush()
                        batch_records.append((crossed_at, direction, v_cls, conf))

                    # Intentional duplicate attempts on the first batch, handled idempotently
                    if batch_start == 0:
                        for dup_idx in range(dup_attempts_per_writer):
                            dup_ts, dup_dir, dup_cls, dup_conf = batch_records[dup_idx]
                            dup_ev = CrossingEvent(
                                id=str(uuid.uuid4()),
                                crossed_at=dup_ts,
                                camera_id=camera_id,
                                run_id=run_id,
                                line_id=line_id,
                                track_id=1000 + writer_idx * events_per_writer + dup_idx,
                                class_id=0,
                                vehicle_class=dup_cls,
                                direction=dup_dir,
                                confidence=dup_conf,
                                frame_idx=0,
                                pts_ms=0.0,
                                anchor_x=320.0,
                                anchor_y=200.0,
                                dwell_ms=120.0,
                            )
                            try:
                                with db.begin_nested():
                                    db.add(dup_ev)
                                    db.flush()
                            except IntegrityError:
                                ignored_dups += 1

                    # Update CountAggregate5m buckets in the same transaction
                    for crossed_at, direction, v_cls, conf in batch_records:
                        floored_min = (crossed_at.minute // 5) * 5
                        bucket_start = crossed_at.replace(minute=floored_min, second=0, microsecond=0)
                        pk = (bucket_start, camera_id, line_id, direction, v_cls, run_id)
                        agg = db.get(CountAggregate5m, pk)
                        if agg is None:
                            db.add(
                                CountAggregate5m(
                                    bucket_start_utc=bucket_start,
                                    camera_id=camera_id,
                                    line_id=line_id,
                                    direction=direction,
                                    vehicle_class=v_cls,
                                    run_id=run_id,
                                    vehicle_count=1,
                                    avg_confidence=conf,
                                    updated_at=datetime.now(UTC),
                                )
                            )
                        else:
                            prev_n = agg.vehicle_count
                            new_n = prev_n + 1
                            agg.avg_confidence = round(
                                ((agg.avg_confidence * prev_n) + conf) / new_n,
                                4,
                            )
                            agg.vehicle_count = new_n
                            agg.updated_at = datetime.now(UTC)
                        db.flush()

                    db.commit()
            return ignored_dups

        endpoints = [
            f"/api/v1/analytics/summary?run_id={run_id}",
            f"/api/v1/analytics/timeseries-5m?run_id={run_id}",
            f"/api/v1/analytics/events?run_id={run_id}&limit=25",
            f"/api/v1/analytics/export?format=csv&run_id={run_id}",
            f"/api/v1/analytics/export?format=xlsx&run_id={run_id}",
            "/api/v1/health",
        ]

        reader_count = 8
        requests_per_reader = 10

        def _reader_task(reader_idx: int) -> tuple[list[float], list[str], int]:
            local_client = TestClient(app)
            latencies_ms: list[float] = []
            errors: list[str] = []
            xlsx_checked = 0
            for j in range(requests_per_reader):
                url = endpoints[(reader_idx * requests_per_reader + j) % len(endpoints)]
                t0 = time.perf_counter()
                try:
                    resp = local_client.get(url)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    if resp.status_code >= 500 or resp.status_code != 200:
                        errors.append(f"{url} -> HTTP {resp.status_code}")
                    if "format=xlsx" in url and resp.status_code == 200:
                        if resp.content[:4] != b"PK\x03\x04":
                            errors.append(f"{url} -> invalid XLSX magic bytes")
                        xlsx_checked += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{url} -> {type(exc).__name__}: {exc}")
            return latencies_ms, errors, xlsx_checked

        with ThreadPoolExecutor(max_workers=writer_count + reader_count) as pool:
            writer_futures = [pool.submit(_writer_task, w) for w in range(writer_count)]
            reader_futures = [pool.submit(_reader_task, r) for r in range(reader_count)]

            ignored_dups_total = sum(f.result() for f in writer_futures)
            all_latencies: list[float] = []
            all_errors: list[str] = []
            total_xlsx_checked = 0
            for f in reader_futures:
                lats, errs, xlsx_cnt = f.result()
                all_latencies.extend(lats)
                all_errors.extend(errs)
                total_xlsx_checked += xlsx_cnt

        assert ignored_dups_total == writer_count * dup_attempts_per_writer
        assert all_errors == []
        assert len(all_latencies) == reader_count * requests_per_reader
        assert total_xlsx_checked > 0

        summary = client.get(f"/api/v1/analytics/summary?run_id={run_id}").json()
        assert summary["total_count"] == writer_count * events_per_writer

        ts_rows = client.get(f"/api/v1/analytics/timeseries-5m?run_id={run_id}").json()
        assert sum(row["vehicle_count"] for row in ts_rows) == 240

        sorted_lats = sorted(all_latencies)
        p50_ms = _percentile_ms(sorted_lats, 50.0)
        p95_ms = _percentile_ms(sorted_lats, 95.0)
        max_ms = round(sorted_lats[-1], 2)
        assert p95_ms < 1000.0

        report_payload = {
            "total_events_written": 240,
            "duplicate_attempts_ignored": ignored_dups_total,
            "concurrent_api_requests": len(all_latencies),
            "writer_threads": writer_count,
            "reader_threads": reader_count,
            "error_count": len(all_errors),
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "max_ms": max_ms,
            "wal_verified": wal_verified,
            "endpoints_tested": endpoints,
            "generated_at_utc": datetime.now(UTC).isoformat(),
        }
        report_path = get_project_root() / "reports" / "step9_qa_load_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        assert report_path.is_file()
