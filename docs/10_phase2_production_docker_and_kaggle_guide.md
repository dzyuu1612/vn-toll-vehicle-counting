# Cẩm Nang Phase 2 Production, Live Weights, Docker TimescaleDB & Kaggle `T4 x2` (`v1.2.0`)

**Phiên bản:** `v1.2.0` (Direction 2 Phase 2 Deep Training + Live Weights Auto-Discovery + Kaggle `T4 x2` Bundle Generator)  
**Repository:** `dzyuu1612/vn-toll-vehicle-counting`  
**Cập nhật:** `2026-12-08`

---

## Mục Lục

1. [Tổng quan Nâng cấp Phase 1 → Phase 2 (`v1.1.0` → `v1.2.0`)](#1-tổng-quan-nâng-cấp-phase-1--phase-2-v110--v120)
2. [Kết quả Thực nghiệm Phase 2 (`5,398` ảnh, `63,979` hộp nhãn, `GOLDEN_REAL` `180` ảnh)](#2-kết-quả-thực-nghiệm-phase-2-5398-ảnh-63979-hộp-nhãn-golden_real-180-ảnh)
3. [Cơ chế Live Weights Auto-Discovery (`weights/pilot_vn6/manifest.json` & `/api/v1/jobs/weights`)](#3-cơ-chế-live-weights-auto-discovery-weightspilot_vn6manifestjson--apiv1jobsweights)
4. [Runbook Production Docker Compose + TimescaleDB + 3-Role RBAC](#4-runbook-production-docker-compose--timescaledb--3-role-rbac)
5. [Runbook Kaggle `T4 x2` (`30–50` Epochs Full Training Bundle)](#5-runbook-kaggle-t4-x2-3050-epochs-full-training-bundle)
6. [Quy trình Đẩy Mã nguồn & Phát hành Tag GitHub (`v1.0.0`, `v1.1.0`, `v1.2.0`)](#6-quy-trình-đẩy-mã-nguồn--phát-hành-tag-github-v100-v110-v120)

---

## 1. Tổng quan Nâng cấp Phase 1 → Phase 2 (`v1.1.0` → `v1.2.0`)

Kiểm chứng trực tiếp từ `reports/step3_harmonization_report.json`, `reports/step5_training_summary.json`, `reports/step6_benchmark_results.json` và `weights/pilot_vn6/manifest.json`:

| Tiêu chí Kỹ thuật | Phase 1 Pilot (`v1.1.0`) | Phase 2 Deep (`v1.2.0`) | Ghi chú Kiểm định |
|---|---:|---:|---|
| **Tổng ảnh sau khử trùng** | `3,442` ảnh (`2,354` / `566` / `522`) | **`5,398` ảnh duy nhất** (`3,763` / `820` / `815`) | Quét `5,406` ảnh thô, loại `8` ảnh trùng `image_sha256` (`step3_harmonization_report.json`) |
| **Tổng hộp nhãn `VN-6`** | `41,211` boxes | **`63,979` boxes** (`41,547` / `11,876` / `10,556`) | Phủ đủ 6 lớp `0..5` trên cả 3 tập Train / Val / Test |
| **Golden Tier A (`GOLDEN_REAL`)** | `150` ảnh (`3,734` boxes) | **`180` ảnh (`5,002` boxes)** | `36` ảnh × `5` lát cắt (`day_clear`, `high_speed`, `night_glare`, `peak_congestion`, `rain_reflection`) |
| **Tỷ lệ nguồn Drone (`VisDrone`)** | `11.94% <= 15%` | **`12.97% <= 15%`** (`700 / 5,398`, `0.129678`) | Khống chế trần góc quay thẳng đứng bảo vệ góc CCTV xiên |
| **Rò rỉ dữ liệu (`Zero Leakage`)** | `0` trùng group / SHA256 | **`0` trùng group / SHA256** (`110 / 23 / 24` groups) | `zero_group_overlap = true`, `zero_hash_overlap = true` |
| **Live Weights Auto-Discovery** | Đường dẫn cấu hình tĩnh | **`manifest.json` + `/api/v1/jobs/weights`** | Tự động nạp 4 checkpoint `VN-6` vào API & React 19 UI |
| **Kaggle `T4 x2` Bundle Generator** | Single kernel helper | **`scripts/build_kaggle_t4x2_bundle.py`** | Đóng gói sạch `dataset/` + `8` kernels + `README_KAGGLE_PUSH.md` |

---

## 2. Kết quả Thực nghiệm Phase 2 (`5,398` ảnh, `63,979` hộp nhãn, `GOLDEN_REAL` `180` ảnh)

### 2.1. Bảng Đối chiếu 4 Mô hình (`Phase 1` → `Phase 2`, Local RTX 5060 `cu128` + `i7-14650HX`)

| Mô hình (`finetuned_vn6`, `640px`) | Bản quyền | Recipe & Epochs | `Val F1` (`P1 → P2`) | `Val P / R` (P2) | `GOLDEN_REAL mAP@50` (`P1 → P2`) | `Golden F1` (P2) | `GPU` / `CPU OpenVINO` / `4K E2E` | Scorecard (`/100`) |
|---|---|---|---|---|---|---|---|---|
| **`RT-DETRv2` (`R18vd`, `20.08M`)** | **Apache-2.0** | `Recipe C Freeze` (`10 ep`) | `0.6936 →` **`0.7133` (#1)** | `0.7612` / `0.6711` | **`47.19%` (#1)** | `0.3746` | `9.99` / `9.91` / `7.74 FPS` | `62.47` |
| **`RF-DETR` (`Nano`, `30.56M` DINOv2)** | **Apache-2.0** | `Recipe A Balanced` (`4 ep`) | `0.6587 →` **`0.6953` (#2)** | **`81.9%`** / `60.4%` | `40.08% →` **`41.72%` (#2)** | **`0.5455` (#1)** | `15.05` / `5.97` *(f32)* / `9.81 FPS` | `62.97` |
| **`D-FINE` (`Nano`, `3.72M` Edge)** | **Apache-2.0** | `Recipe C Freeze` (`12 ep`) | `0.5863 →` **`0.6214`** (`+3.5%`) | `0.7112` / `0.5518` | `34.91% →` **`35.92%`** | `0.3096` | `9.42` / **`61.52 FPS`** / `7.56 FPS` | **`69.04`** **(#1 Apache-2.0)** |
| **`YOLO26` (`yolo26n`, `2.54M`)** | **AGPL-3.0** *(Ref)* | `Recipe C Freeze` (`18 ep`) | **`0.6862`** | `0.7904` / `0.6063` | **`39.94%`** | `0.5162` | **`96.01`** / **`70.25`** / **`31.28 FPS`** | **`69.38`** *(License = 0)* |

### 2.2. Chi tiết `AP@50` Theo Từng Lớp `VN-6` & Điểm Nhấn Thực nghiệm (`GOLDEN_REAL`)

| Mô hình | `Container` (`id=5`) | `Car` (`id=2`) | `Bus` (`id=3`) | `Truck` (`id=4`) | `Motorbike` (`id=0`) | `Bicycle` (`id=1`) | `ONNX (MB)` | `CPU ORT (FPS)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RT-DETRv2`** | **`98.5%`** | **`70.3%`** | **`55.4%`** | **`27.1%`** | **`25.4%`** | **`6.4%`** | `76.94` | `5.23` |
| **`RF-DETR`** | `95.3%` | `67.2%` | `42.2%` | `20.0%` *(P1: `11.7%`)* | `24.4%` *(P1: `0.0%`)* | `1.2%` | `104.17` | `3.05` |
| **`D-FINE`** | `93.8%` *(P1: `79.2%`)* | `49.4%` | `40.8%` | `18.4%` *(P1: `9.8%`)* | `12.3%` | `0.9%` | `14.65` | `21.88` |
| **`YOLO26n`** | `95.6%` | `56.7%` | `49.0%` | `18.3%` | `16.7%` | `3.3%` | **`9.36`** | **`44.75`** |

- **Điểm nhấn Thương mại:**
  - **`D-FINE Nano` (`Apache-2.0`)** đạt **`Scorecard = 69.04 / 100`**, gần như **hòa điểm tuyệt đối với `YOLO26n` (`69.38 / 100`)** nhưng với **`$0` chi phí bản quyền đóng nguồn**, đạt **`61.52 FPS` trên CPU OpenVINO** (`16.26 ms/frame`).
  - **`RT-DETRv2 R18vd` (`Apache-2.0`)** giữ vững ngôi **#1 `Val F1` (`0.7133`)** và **#1 `GOLDEN_REAL mAP@50` (`47.19%`)**, dẫn đầu cả 6/6 lớp xe Việt Nam.
  - **`RF-DETR Nano` (`Apache-2.0`, DINOv2)** bứt phá mạnh ở Phase 2: `Motorbike AP@50` tăng vọt **`0.0% → 24.4%`**, `Truck AP@50` tăng **`11.7% → 20.0%`**, đạt **#1 `Golden F1 = 0.5455`** và `Val Precision = 81.9%` chỉ với `4` epochs.
  - **Tier B MOT & Tier C Counting:** Cả 4 mô hình đạt `HOTA = 0.90`, `IDF1 = 0.9474`, `MOTA = 0.90`, `IDSW = 0` và `Counting Accuracy = 100.0%` (`WAPE = 0.0`, `Directional Confusion = 0.0%`).

---

## 3. Cơ chế Live Weights Auto-Discovery (`weights/pilot_vn6/manifest.json` & `/api/v1/jobs/weights`)

Hệ thống loại bỏ hoàn toàn cấu hình đường dẫn trọng số tĩnh bằng luồng đồng bộ và kiểm chứng 2 pha (`scripts/sync_pilot_weights.py` + `src/vn_traffic/detectors/weights_registry.py` + `backend/routers/jobs.py`):

```mermaid
flowchart LR
    RUNS["runs/step5_training/*/run_summary.json"] -->|"sync_pilot_weights()"| PILOT["weights/pilot_vn6/model_key/"]
    S6["reports/step6_benchmark_results.json"] -->|"golden_map50, gpu_fps, cpu_best_fps"| MANIFEST["weights/pilot_vn6/manifest.json"]
    PILOT --> MANIFEST
    MANIFEST -->|"load_registered_weights() + Path Traversal Guard"| API["GET /api/v1/jobs/weights (auditor+)"]
    API -->|"RegisteredWeightRead[]"| UI["React 19 Dashboard Job Launcher"]
```

1. **Đồng bộ sau huấn luyện (`scripts/sync_pilot_weights.py`):**
   - Quét `runs/step5_training/<model_key>/*/run_summary.json`, chọn run có `best_f1` cao nhất cho từng họ (`d_fine`, `rt_detr_v2`, `rf_detr`, `yolo26`).
   - Sao chép checkpoint chuẩn hóa vào `weights/pilot_vn6/`:
     - `d_fine` → `weights/pilot_vn6/d_fine/checkpoint` (thư mục HuggingFace có đủ `config.json`, `model.safetensors`, `preprocessor_config.json`)
     - `rt_detr_v2` → `weights/pilot_vn6/rt_detr_v2/checkpoint`
     - `rf_detr` → `weights/pilot_vn6/rf_detr/checkpoint_best.pth`
     - `yolo26` → `weights/pilot_vn6/yolo26/best.pt`
   - Ghép chỉ số thực nghiệm từ `reports/step6_benchmark_results.json` và ghi `weights/pilot_vn6/manifest.json` với `coco_to_vn6: false`, `available: true`.
2. **Kiểm chứng lúc chạy (`GET /api/v1/jobs/weights`):**
   - Yêu cầu vai trò `auditor` trở lên.
   - `load_registered_weights()` kiểm tra đường dẫn tương đối không chứa `..`, nằm chặt bên trong `weights/`, và kiểm chứng cấu trúc file/thư mục checkpoint thực tế tồn tại trên đĩa trước khi trả về cho Dashboard.

```powershell
# Chạy đồng bộ lại manifest.json bất cứ khi nào có checkpoint mới từ RTX 5060 hoặc Kaggle T4 x2:
uv run python scripts/sync_pilot_weights.py
```

---

## 4. Runbook Production Docker Compose + TimescaleDB + 3-Role RBAC

### 4.1. Kiến trúc Dịch vụ (`docker-compose.yml`)

| Service | Image / Dockerfile | Port | Nhiệm vụ |
|---|---|---|---|
| `timescaledb` | `timescale/timescaledb:latest-pg16` | Nội bộ `5432` | PostgreSQL 16 + TimescaleDB Hypertable (`crossing_events` phân vùng theo `crossed_at`), volume `timescaledb_data` |
| `backend` | `Dockerfile.backend` | Nội bộ `8000` | Prestart Alembic migrations + FastAPI (`VN_TOLL_AUTH_ENABLED=true`, JWT HS256, Fernet `enc:`, Rate Limiting, Subprocess Worker `backend.worker`) |
| `frontend` | `Dockerfile.frontend` | `${FRONTEND_PORT:-8080}:80` | Nginx reverse proxy (`/api/*`, `/ws/*` → `backend:8000`) + React 19 SPA |

### 4.2. Ma trận Phân quyền 3 Vai trò (`backend/security.py`)

| Vai trò (`Role`) | Mức quyền | Endpoint & Thao tác được phép |
|---|---|---|
| `auditor` | Cấp 1 (Chỉ đọc) | Xem trạm/camera/vạch, xem danh sách job & `/api/v1/jobs/weights`, xem `analytics/summary`, `timeseries-5m`, `events`, xuất CSV/XLSX, kết nối WebSocket live |
| `operator` | Cấp 2 (Vận hành) | Toàn quyền `auditor` + upload video (`/api/v1/jobs/upload-video`), cập nhật vạch Two-Gate (`PUT /api/v1/cameras/{id}/lines`), khởi chạy & dừng inference worker (`/api/v1/jobs/start`, `/{run_id}/stop`) |
| `admin` | Cấp 3 (Quản trị) | Toàn quyền `operator` + tạo trạm (`/api/v1/stations`), đăng ký/sửa/xóa camera RTSP (`/api/v1/cameras`) |

> Hỗ trợ đồng thời 3 kênh xác thực: `Authorization: Bearer <jwt>`, `HttpOnly` Cookie (`vn_toll_access_token`), và `X-API-Key` (so sánh `hmac.compare_digest`).

### 4.3. Lệnh Khởi chạy Production

```bash
# 1. Tạo .env từ mẫu chuẩn
cp .env.example .env

# 2. Sinh khóa bí mật JWT & Fernet và cập nhật vào .env (kèm mật khẩu DB và 3 tài khoản RBAC)
python -c "import secrets; print('VN_TOLL_JWT_SECRET=' + secrets.token_urlsafe(48))"
python -c "from cryptography.fernet import Fernet; print('VN_TOLL_FERNET_KEY=' + Fernet.generate_key().decode())"

# 3. Build và khởi chạy cụm Production
docker compose up -d --build

# 4. Kiểm tra health và kích hoạt TimescaleDB Hypertable (sau Alembic migrate)
docker compose ps
docker compose exec timescaledb psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /opt/timescaledb/timescaledb_upgrade.sql
```

---

## 5. Runbook Kaggle `T4 x2` (`30–50` Epochs Full Training Bundle)

### 5.1. Sinh Staging Bundle Sạch Bằng `scripts/build_kaggle_t4x2_bundle.py`

Script tái sử dụng `prepare_dataset_bundle` và `prepare_kernel_bundle` từ `scripts/kaggle_sync_helper.py` để tạo bundle hoàn chỉnh dưới `build/kaggle_t4x2_bundle/` (đã được `.gitignore` loại trừ khỏi Git):

```powershell
uv run python scripts/build_kaggle_t4x2_bundle.py
```

Cấu trúc sinh ra:
- `build/kaggle_t4x2_bundle/dataset/` (`dataset-metadata.json` cho `dzyuu1612/vn-toll-vehicle-counting-code`, chứa `src/vn_traffic/`, `configs/`, `scripts/prepare_pilot_vn6_dataset.py`, `scripts/run_phase2_deep_training.py`, `scripts/sync_pilot_weights.py`, `requirements-kaggle-t4.txt`, `pyproject.toml`, **0 secret**).
- `build/kaggle_t4x2_bundle/kernels/` gồm 8 thư mục (`00_env_smoke`, `04a_rf_detr`, `04b_d_fine`, `04c_rt_detr_v2`, `04d_yolo26`, `04e_compare`, `05_benchmark`, `06_excel_report`), mỗi thư mục có `kernel-metadata.json` (`enable_gpu: true`, `enable_internet: true`, `is_private: true`, `dataset_sources: ["dzyuu1612/vn-toll-vehicle-counting-code"]`) và file `.ipynb`.
- `build/kaggle_t4x2_bundle/README_KAGGLE_PUSH.md`: hướng dẫn 4 bước đẩy lên Kaggle.

### 5.2. Quy trình 4 Bước Chạy `30–50` Epochs trên Kaggle `T4 x2` (`sm_75`, `FP16`, `Effective Batch = 16`)

1. **Bước 1 — Kiểm tra Kaggle CLI:** `kaggle --version` (đặt token ở `~/.kaggle/kaggle.json` hoặc `%USERPROFILE%\.kaggle\kaggle.json`).
2. **Bước 2 — Đẩy Code Dataset:**
   ```powershell
   # Lần đầu tạo:
   kaggle datasets create -p "build/kaggle_t4x2_bundle/dataset" --dir-mode zip
   # Cập nhật phiên bản mới:
   kaggle datasets version -p "build/kaggle_t4x2_bundle/dataset" -m "phase2 v1.2.0 core code" --dir-mode zip
   ```
3. **Bước 3 — Push Kernels & Bật Full Training (`SMOKE_MODE=False`, `30–50` Epochs):**
   - Trong Kaggle Kernel Settings, bắt buộc chọn **Accelerator = `GPU T4 x2`** (tuyệt đối tránh `P100 sm_60`).
   - Trên các notebook `04a`–`04d`, đặt `os.environ["VN_TRAFFIC_TRAIN_MODE"] = "full"` để kích hoạt `SMOKE_MODE=False` (`50` epochs, `full_seeds`), hoặc chạy script `run_phase2_deep_training.py --hardware-profile kaggle_t4x2` (với `--epochs 30-50` tùy chỉnh trong `Phase2RunSpec`).
   ```powershell
   kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/00_env_smoke"
   kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/04a_rf_detr"
   kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/04b_d_fine"
   kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/04c_rt_detr_v2"
   kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/04d_yolo26"
   kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/04e_compare"
   kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/05_benchmark"
   kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/06_excel_report"
   ```
4. **Bước 4 — Kéo Checkpoint & Đồng bộ Manifest về Local:**
   ```powershell
   kaggle kernels output dzyuu1612/vn-toll-04c-rt-detr-v2 -p reports/kaggle_outputs/04c_rt_detr_v2
   uv run python scripts/sync_pilot_weights.py
   ```

---

## 6. Quy trình Đẩy Mã nguồn & Phát hành Tag GitHub (`v1.0.0`, `v1.1.0`, `v1.2.0`)

```powershell
# 1. Kiểm tra an toàn Git (đảm bảo KHÔNG có build/, weights/, .env, kaggle.json, *.pt, *.mp4)
git status
uv run python scripts/security_audit.py

# 2. Lịch sử các mốc tag phát hành chuẩn:
#    - v1.0.0: Hoàn tất Hướng 1 (9/9 Steps Production Full-Stack + Security Hardening)
#    - v1.1.0: Direction 2 Phase 1 (3,442 ảnh thật VN-6 + 10 Pilot Runs + GOLDEN_REAL 150 ảnh)
#    - v1.2.0: Direction 2 Phase 2 (5,398 ảnh, 63,979 boxes, 180 Golden imgs, Live Weights Registry + Kaggle T4 x2 Bundle)

# 3. Commit & gắn tag v1.2.0 rồi push lên GitHub:
git add .
git commit -m "feat(v1.2.0): phase2 5398-img deep training, live weights manifest, kaggle t4x2 bundle & docs"
git tag -a v1.2.0 -m "v1.2.0: Phase 2 deep training, live weights auto-discovery, Kaggle T4 x2 bundle & production docs"
git push origin main --tags
```
