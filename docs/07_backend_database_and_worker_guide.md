# Step 7: Kiến Trúc Database Layer, Isolated Inference Worker & FastAPI Backend

> Tài liệu kỹ thuật hệ thống **VN Toll Vehicle Counting (VN-6)** — thiết kế theo nguyên tắc **Zero Training-Serving Skew**, tách biệt tiến trình suy luận khỏi FastAPI Asyncio Loop và chuẩn hóa khóa chính tổng hợp sẵn sàng nâng cấp lên **PostgreSQL + TimescaleDB**.

---

## 1. Kiến Trúc Tách Biệt Tiến Trình (Decoupled Process Architecture)

FastAPI **không bao giờ** giải mã OpenCV hay chạy suy luận PyTorch trực tiếp trong event loop HTTP/WebSocket. Mọi phiên chạy suy luận đều được khởi tạo qua `ModelRun` và thực thi trong một tiến trình hệ điều hành độc lập (`python -m backend.worker`).

```mermaid
flowchart LR
    UI["Step 8 Web Dashboard<br/>(REST + WebSocket)"] -->|HTTP REST| API["FastAPI App<br/>backend/main.py"]
    UI -->|WS Live Telemetry| WS["WS /ws/v1/cameras/{id}/live"]
    API -->|Spawn / Stop| WM["WorkerManager<br/>subprocess.Popen"]
    WM -->|Isolated Process| WK["Inference Worker<br/>python -m backend.worker"]
    WK -->|Imports directly| PIPE["StationCountingPipeline<br/>src/vn_traffic/tracking/"]
    WK -->|Writes JPEG Preview| PREV["reports/exports/live_preview_*.jpg"]
    API -->|Reads Snapshot| PREV
    WK -->|WAL Concurrent Write| DB[("SQLite WAL / PostgreSQL<br/>+ TimescaleDB")]
    API -->|WAL Concurrent Read| DB
    WS -->|Polls Telemetry| DB
```

### Quy tắc bất biến (Step 1 P0/P1 Safeguards)
1. **Zero Inference Inside FastAPI:** API chỉ quản lý trạng thái, validate đầu vào và giao tiếp với DB.
2. **SQLite WAL + TimescaleDB Parity:** Mọi kết nối SQLite tự động bật `PRAGMA journal_mode=WAL`, `busy_timeout=10000`, `foreign_keys=ON`, `synchronous=NORMAL`.
3. **Stream PTS / UTC Bucketing:** Bảng `count_aggregates_5m` gom nhóm theo mốc `bucket_start_utc` tính từ Stream PTS, tuyệt đối không chia `frame_idx / nominal_fps`.
4. **Early Security Hygiene:**
   - `mask_stream_uri()` che toàn bộ `user:pass` trong URI `rtsp://` hoặc `http://` thành `***:***@` trước khi trả ra API/Schema.
   - `validate_and_save_upload()` chặn file lạ (`.exe`, ...), chặn path traversal (`..`, `/`, `\`), giới hạn dung lượng chunked streaming (`250 MB`), và lưu bằng tên UUID vào `data/raw/uploads/`.

---

## 2. Sơ Đồ Quan Hệ 7 Bảng Cơ Sở Dữ Liệu (ER Diagram)

```mermaid
erDiagram
    stations ||--o{ cameras : "owns"
    cameras ||--o{ counting_lines : "configures"
    cameras ||--o{ model_runs : "executes"
    counting_lines ||--o{ model_runs : "uses"
    cameras ||--o{ crossing_events : "records"
    model_runs ||--o{ crossing_events : "produces"
    cameras ||--o{ count_aggregates_5m : "aggregates"
    model_runs ||--o{ count_aggregates_5m : "aggregates"
    cameras ||--o{ system_health_logs : "monitors"
    model_runs ||--o{ system_health_logs : "monitors"

    stations {
        string id PK
        string station_code UK
        string name
        string location
        datetime created_at
    }
    cameras {
        string id PK
        string station_id FK
        string camera_code UK
        string stream_uri
        float fps_nominal
        int frame_width
        int frame_height
    }
    counting_lines {
        string id PK
        string camera_id FK
        string line_code
        json entry_line_json
        json exit_line_json
        bool bidirectional
    }
    model_runs {
        string id PK
        string camera_id FK
        string line_id FK
        string model_key
        string status
        int pid
        float avg_detector_fps
        float avg_e2e_fps
    }
    crossing_events {
        string id PK
        datetime crossed_at PK
        string camera_id FK
        string run_id FK
        string line_id
        int track_id
        string vehicle_class
        string direction
        float confidence
    }
    count_aggregates_5m {
        datetime bucket_start_utc PK
        string camera_id PK
        string line_id PK
        string direction PK
        string vehicle_class PK
        string run_id PK
        int vehicle_count
        float avg_confidence
    }
    system_health_logs {
        string id PK
        datetime logged_at PK
        string camera_id FK
        string run_id FK
        float fps_detector
        float fps_e2e
        float gpu_mem_mb
        int dropped_frames
    }
```

---

## 3. Hướng Dẫn Chạy Migration & Khởi Động Server

### 3.1. Cài đặt phụ thuộc (Python 3.11)
```powershell
uv sync --python 3.11 --extra dev
```

### 3.2. Chạy Alembic Migration (SQLite mặc định hoặc PostgreSQL)
```powershell
# SQLite WAL mặc định (data/vn_traffic.db)
uv run alembic -c database/alembic.ini upgrade head

# Hoặc nâng cấp lên PostgreSQL + TimescaleDB
$env:DATABASE_URL="postgresql+psycopg://postgres:secret@localhost:5432/vn_toll"
uv run alembic -c database/alembic.ini upgrade head
# Sau đó chạy script hypertable:
# psql $env:DATABASE_URL -f database/timescaledb_upgrade.sql
```

### 3.3. Khởi động FastAPI Server
```powershell
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3.4. Chạy Worker Độc Lập (Thủ công nếu cần debug)
```powershell
uv run python -m backend.worker --run-id <RUN_UUID>
```

---

## 4. Danh Mục Endpoint REST & WebSocket (`/api/v1` & `/ws/v1`)

| Nhóm | Method & Path | Mô tả |
|---|---|---|
| **System** | `GET /api/v1/health` | Kiểm tra DB dialect, SQLite WAL mode, GPU CUDA, 4-model catalog, active workers |
| **Stations** | `GET /api/v1/stations`, `POST /api/v1/stations` | Quản lý trạm thu phí |
| **Cameras** | `GET/POST /api/v1/cameras`, `PATCH /api/v1/cameras/{id}` | Quản lý camera (tự động che `user:pass` trong `stream_uri`) |
| **Lines** | `GET/POST/PUT /api/v1/cameras/{id}/lines` | Cấu hình Two-Gate Entry/Exit Line |
| **Snapshot** | `GET /api/v1/cameras/{id}/snapshot` | Ảnh JPEG live preview từ worker hoặc frame đầu video |
| **Jobs** | `POST /api/v1/jobs/upload-video` | Upload video an toàn vào `data/raw/uploads/` |
| **Jobs** | `POST /api/v1/jobs/start`, `POST /api/v1/jobs/{run_id}/stop` | Khởi chạy / dừng tiến trình `backend.worker` (chặn chạy trùng `409`) |
| **Jobs** | `GET /api/v1/jobs`, `GET /api/v1/jobs/{run_id}` | Theo dõi tiến độ và FPS của từng `ModelRun` |
| **Analytics** | `GET /api/v1/analytics/summary` | Tổng hợp số xe theo hướng và 6 lớp VN-6 |
| **Analytics** | `GET /api/v1/analytics/timeseries-5m` | Chuỗi thời gian 5 phút chuẩn UTC |
| **Analytics** | `GET /api/v1/analytics/events` | Danh sách sự kiện chi tiết có phân trang (`limit`, `offset`) |
| **Export** | `GET /api/v1/analytics/export?format=csv|xlsx` | Xuất file CSV (UTF-8-SIG) hoặc Excel `.xlsx` |
| **Benchmarks** | `GET /api/v1/benchmarks/step5`, `GET /api/v1/benchmarks/step6` | Dữ liệu đánh giá 4 mô hình Step 5 & Step 6 |
| **Telemetry** | `GET /api/v1/health/logs` | Lịch sử FPS detector, FPS E2E và GPU VRAM |
| **Live WS** | `WS /ws/v1/cameras/{camera_id}/live` | Đẩy JSON đếm xe & telemetry real-time |
