# `vn-toll-vehicle-counting` — VN Traffic Vehicle Detection, Tracking & Counting System (`v1.2.0`)

> **Phiên bản `v1.2.0` — Phase 2 Deep Training (`5.398` ảnh duy nhất, `63.979` hộp nhãn `VN-6`, `180` ảnh `GOLDEN_REAL` / `5.002` hộp nhãn, `VisDrone 12.97% <= 15%`, `0` rò rỉ), Live Weights Auto-Discovery (`weights/pilot_vn6/manifest.json` + `/api/v1/jobs/weights`), Kaggle `T4 x2` `30–50` Epoch Bundle Generator, FastAPI + TimescaleDB + 3-Role RBAC + React 19 ITS Dashboard.**  
> **Bài toán doanh nghiệp (Company Assignment):** Hệ thống AI nhận diện, theo dõi và đếm lưu lượng 6 nhóm phương tiện giao thông (`VN-6`) theo thời gian thực qua camera CCTV / trạm thu phí tại Việt Nam — tối ưu cho mật độ xe máy dày đặc, góc quay xiên, ban đêm/mưa, chống đếm trùng khi ùn tắc và sẵn sàng triển khai thương mại an toàn pháp lý.  
> **GitHub Repository:** `dzyuu1612/vn-toll-vehicle-counting`

---

## 1. Mục tiêu dự án & Kiến trúc Cốt lõi (Core Architecture)

Hệ thống triển khai pipeline End-to-End chuẩn kỹ nghệ (**Zero Training-Serving Skew** — 100% logic suy luận, chuẩn hóa nhãn và đếm xe dùng chung từ `src/vn_traffic/` cho cả Jupyter Notebooks lẫn Production Worker):

1. **Bộ phân loại 6 nhóm phương tiện đặc thù Việt Nam (`configs/taxonomy_vn6.yaml`):**
   - `0: motorbike` (gộp xe máy, xe tay ga, mô tô, xe ba gác `tricycle`)
   - `1: bicycle` (xe đạp, xe đạp điện cỡ nhỏ)
   - `2: car` (ô tô con, SUV, MPV, gộp bán tải `pickup` & `van`)
   - `3: bus` (xe buýt đô thị, xe khách)
   - `4: truck` (xe tải thân liền, xe ben, xe bồn, đầu kéo rời không thùng)
   - `5: container_trailer` (chuẩn **1 bounding box duy nhất** cho đầu kéo + sơ-mi rơ-moóc)
2. **Pipeline Dữ liệu Công khai VN & Golden Ground-Truth 3 Tầng (`configs/datasets_vn.yaml`, `data/golden/`):**
   Ánh xạ chuẩn hóa từ `Roboflow VN`, `UIT-VinaDeveS22`, `MIO-TCD Localization`, `UA-DETRAC` và `VisDrone` (khống chế trần `<= 15%`), chia tập Group-Aware theo `(source_dataset, camera_id, clip_id)` chống rò rỉ khung hình (`image_sha256`), cùng bộ kiểm thử Golden GT 3 tầng (`tier_a_detection` 5 lát cắt, `tier_b_mot_burst >= 15 FPS`, `tier_c_long_count` 5 phút + Blind QC `kappa >= 0.90`).
3. **Engine theo dõi & đếm phương tiện Two-Gate (`configs/station_default.yaml`):**
   Kết hợp `trackers.ByteTrackTracker` (**Apache-2.0**) + `supervision` (**MIT**) với **Two-Gate Virtual Loop State Machine** (kèm Hysteresis, Cooldown, Fast-Vehicle Jump Guard), **Causal Online Class Smoothing + Class Lock**, **Spatial-Temporal Suppression** (theo nhóm kích thước), và **Trailer-Anchored Non-Transitive Container-Trailer Merge**.
4. **Song song 2 môi trường phần cứng công bằng (`configs/hardware_profiles.yaml`, `configs/training_recipes.yaml`):**
   Huấn luyện & đối chiếu 4 họ mô hình theo 3 công thức (`Recipe A/B/C`) với bất biến **`effective_batch_size = 16`** trên **Local RTX 5060 Laptop 8GB (`sm_120`, `cu128`, `BF16`)** và **Kaggle `T4 x2` (`sm_75`, `FP16`, tuyệt đối tránh `P100 sm_60`)**.
5. **Production Full-Stack & Bảo mật 7 Lớp (`backend/`, `database/`, `frontend/`, `docker/`):**
   Isolated Subprocess Worker + FastAPI REST/WebSocket + SQLite WAL (Dev) / PostgreSQL 16 + TimescaleDB Hypertables (Prod) + React 19 **Swiss Industrial Print Light** Dashboard + JWT/Cookie/API-Key RBAC, mã hóa Fernet `enc:` at-rest, chống SSRF/Path Traversal, Rate Limiting, OWASP Headers và Privacy Blur (`VN_TOLL_PRIVACY_BLUR`).

---

## 2. Bộ 4 Mô hình Benchmark & Ma trận Quyết định Thương mại (`GOLDEN_REAL`, `v1.2.0`)

Nâng cấp từ **Pha 1 (`3.442` ảnh / `41.211` hộp nhãn / `150` Golden ảnh)** lên **Pha 2 (`5.398` ảnh duy nhất / `63.979` hộp nhãn / `180` Golden ảnh, `5.002` Golden boxes, `VisDrone 12.97% <= 15%`, `0` leakage)** và đo đạc `GOLDEN_REAL` (`finetuned_vn6`, `imgsz = 640`, `batch = 1`) trên **RTX 5060 Laptop GPU** + **Intel Core i7-14650HX** (`reports/step5_training_summary.json`, `reports/step6_benchmark_results.json`):

| # | Model (Fine-tuned `VN-6`) | License | `Val F1` (`P1 → P2`) | `GOLDEN_REAL mAP@50` (`P1 → P2`) | `ONNX (MB)` | GPU (`RTX 5060`) | CPU OpenVINO / ORT (`i7`) | 4K E2E | Vai trò & Khuyến nghị Thương mại (`Scorecard`) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **RT-DETRv2** (`R18vd`, `Recipe C` 10 ep) | **Apache-2.0** | `0.6936 →` **`0.7133`** **(#1)** | **`47.19%`** **(#1)** (`Container 98.5%`, `Car 70.3%`, `Bus 55.4%`) | `76.94 MB` | `9.99 FPS` | `9.91 FPS` / `5.23 FPS` | `7.74 FPS` | **#1 `Val F1` (`0.7133`) & #1 `mAP@50` (`47.19%`)**, dẫn đầu cả 6/6 lớp (`Truck 27.1%`, `Motorbike 25.4%`, `Bicycle 6.4%`). |
| 2 | **RF-DETR** (`Nano` DINOv2, `Recipe A` 4 ep) | **Apache-2.0** | `0.6587 →` **`0.6953`** **(#2, `P = 81.9%`)** | `40.08% →` **`41.72%`** **(#2, #1 Golden F1 = `0.5455`)** | `104.17 MB` | **`15.05 FPS`** | `5.97 FPS` *(ghim `f32`)* / `3.05 FPS` | **`9.81 FPS`** | Bứt phá ở Pha 2 (`Motorbike 0.0% → 24.4%`, `Truck 11.7% → 20.0%`, `Container 95.3%`), hội tụ siêu nhanh cho GPU. |
| 3 | **D-FINE** (`Nano` `3.7M`, `Recipe C` 12 ep) | **Apache-2.0** | `0.5863 →` **`0.6214`** (`+3.5%`) | `34.91% →` **`35.92%`** (`Container 79.2% → 93.8%`, `Truck 9.8% → 18.4%`) | `14.65 MB` | `9.42 FPS` | **`61.52 FPS`** / `21.88 FPS` | `7.56 FPS` | **#1 Thương mại Edge/CPU (`Scorecard = 69.04/100`)**, **hòa điểm thực tế với `YOLO26` (`69.38`) tại `$0` phí bản quyền**! |
| 4 | **YOLO26** (`yolo26n`, `Recipe C` 18 ep) | **AGPL-3.0** *(Ref)* | **`0.6862`** | **`39.94%`** (`Container 95.6%`, `Car 56.7%`, `Bus 49.0%`) | **`9.36 MB`** | **`96.01 FPS`** | **`70.25 FPS`** / `44.75 FPS` | **`31.28 FPS`** | **Mốc tham chiếu tốc độ (`Scorecard = 69.38/100`)**. ⚠️ Bắt buộc mua **Ultralytics Enterprise License** nếu đóng nguồn thương mại. |

> **Ghi chú tối ưu & Live Weights:** Cấu hình `use_kernels=False` cho HuggingFace `transformers 5.x` (`D-FINE`, `RT-DETRv2`) tăng tốc huấn luyện **22×**. Toàn bộ 4 trọng số VN-6 đã được đồng bộ vào `weights/pilot_vn6/manifest.json` và tự động hiển thị qua API `GET /api/v1/jobs/weights`.

---

## 3. Phần cứng & Môi trường vận hành (Hardware & Runtime Targets)

- **Local Workstation (Dev / Inference / CPU & GPU Benchmark):**
  - **GPU:** NVIDIA GeForce RTX 5060 Laptop 8GB VRAM (**Blackwell `sm_120`** → bắt buộc **PyTorch `cu128`+**).
  - **CPU:** Intel Core i7-14650HX (ONNX Runtime & OpenVINO `batch=1`, `intra_op_threads=4`).
  - **RAM:** 16 GB (kiểm soát micro-batch, gradient accumulation, DataLoader workers & queue depth).
- **Cloud Training (Kaggle):**
  - Sử dụng **Kaggle `T4 x2` (`sm_75`)** (`requirements-kaggle-t4.txt`).
  - ⚠️ **Tuyệt đối tránh `P100` (`sm_60`)** vì không tương thích với stack PyTorch `cu128` / kernel hiện đại.

---

## 4. Cấu trúc thư mục dự án (Repository Directory Tree)

```text
vn-toll-vehicle-counting/
├── configs/                                # 6 cấu hình YAML chuẩn hóa hệ thống
│   ├── datasets_vn.yaml                    # 7 nguồn dữ liệu VN/quốc tế & cap VisDrone <= 15%
│   ├── hardware_profiles.yaml              # Parity RTX 5060 cu128 <-> Kaggle T4 x2 (eff_batch=16)
│   ├── models_4way.yaml                    # Đặc tả 4 họ mô hình & bản quyền
│   ├── station_default.yaml                # Cấu hình trạm, Two-Gate, Smoothing, Suppression
│   ├── taxonomy_vn6.yaml                   # Chuẩn 6 lớp VN-6 & ánh xạ từ các bộ dữ liệu
│   └── training_recipes.yaml               # 3 công thức huấn luyện (Recipe A / B / C)
├── src/vn_traffic/                         # Shared core Python package (Zero Training-Serving Skew)
│   ├── config.py                           # Pydantic v2 schemas & hardware auto-resolution
│   ├── env_check.py                        # CUDA sm_120 matmul, ONNX/OpenVINO & Kaggle check
│   ├── privacy.py                          # Privacy Blur (VN_TOLL_PRIVACY_BLUR) & PII payload guard
│   ├── data/                               # downloader.py, harmonizer.py, splitter.py, exporters.py, golden.py
│   ├── detectors/                          # base.py, adapters.py (4 models + use_kernels=False + f32 hint), weights_registry.py
│   ├── tracking/                           # geometry.py, container_merge.py, class_smoother.py, two_gate_counter.py, pipeline.py
│   ├── training/                           # common.py, hf_trainer.py, rfdetr_trainer.py, yolo26_trainer.py, threshold_eval.py, plots.py
│   ├── evaluation/                         # detection_metrics.py, mot_metrics.py, counting_metrics.py, benchmark_runtime.py
│   └── reporting/                          # charts.py, excel_exporter.py (7-sheet Excel + 7 UTF-8-SIG CSV)
├── notebooks/                              # 11 Jupyter Notebooks (00 -> 06)
│   ├── 00_env_hardware_and_4model_smoke_test.ipynb
│   ├── 01_data_audit_and_vn_harmonization.ipynb
│   ├── 02_golden_dataset_validation_and_eda.ipynb
│   ├── 03_tracking_and_twogate_counting_prototype.ipynb
│   ├── 04a_train_rf_detr.ipynb             # 04a -> 04d: Huấn luyện 4 họ mô hình theo 3 recipes
│   ├── 04b_train_dfine.ipynb
│   ├── 04c_train_rtdetrv2.ipynb
│   ├── 04d_train_yolo26.ipynb
│   ├── 04e_training_recipes_visual_comparison.ipynb
│   ├── 05_unified_4model_benchmark_cpu_gpu.ipynb
│   └── 06_metrics_charts_and_excel_report.ipynb
├── database/                               # SQLAlchemy 2.0 + Alembic + PostgreSQL/TimescaleDB
│   ├── alembic.ini
│   ├── models.py                           # 7 bảng chuẩn (Composite PK với crossed_at)
│   ├── session.py                          # SQLite WAL / PostgreSQL pool setup
│   ├── seed.py                             # Seed trạm, camera & vạch đếm mẫu
│   ├── timescaledb_upgrade.sql             # Hypertable + compression + retention policies
│   └── migrations/                         # Alembic migration scripts
├── backend/                                # FastAPI REST/WebSocket + Isolated Subprocess Worker
│   ├── main.py                             # App factory, CORS, Security Middleware, Routers
│   ├── schemas.py                          # Pydantic v2 API contracts & SAFE_CODE_PATTERN
│   ├── security.py                         # JWT HS256, Cookie, API-Key, 3-Role RBAC, Fernet, Rate Limit, OWASP
│   ├── security_hygiene.py                 # RTSP masking, SSRF guard, Path Traversal & upload check
│   ├── worker.py                           # Tiến trình suy luận tách biệt (python -m backend.worker)
│   ├── worker_manager.py                   # Quản lý vòng đời subprocess worker
│   └── routers/                            # auth.py, stations.py, jobs.py, analytics.py, ws.py
├── frontend/                               # React 19 + TypeScript + Vite 6 + Tailwind v4 Dashboard
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── App.tsx                         # Shell điều hướng 4 màn hình Swiss Industrial Print Light
│       ├── api/                            # client.ts (REST + WebSocket + Auth + Blob Export)
│       ├── components/                     # LiveStationView, TwoGateCanvas, AnalyticsView, BenchmarkExplorerView, SystemHealthView, StatusUi
│       └── types/                          # TypeScript domain definitions
├── docker/                                 # Production container runtime assets
│   ├── entrypoint.backend.sh               # Prestart Alembic + Uvicorn entrypoint
│   └── nginx.conf                          # Nginx reverse proxy /api & /ws + static SPA
├── scripts/                                # Automation, Phase 2 Training, Kaggle Bundle & Audit CLIs
│   ├── setup_local_cu128.ps1               # Cài đặt .venv + PyTorch cu128 + Jupyter kernel
│   ├── kaggle_sync_helper.py               # Core helper đóng gói code dataset & kernel sạch (0 secret)
│   ├── build_kaggle_t4x2_bundle.py         # Sinh staging bundle Kaggle T4 x2 (dataset + 8 kernels + push guide)
│   ├── prepare_pilot_vn6_dataset.py        # Tải & hòa hợp 5,398 ảnh thật VN-6 + Golden Tier A (180 imgs)
│   ├── run_pilot_training_4models.py       # Huấn luyện Pilot Phase 1 trên RTX 5060
│   ├── run_phase2_deep_training.py         # Huấn luyện Phase 2 Deep Training (idempotent, multi-model)
│   ├── sync_pilot_weights.py               # Đồng bộ 4 checkpoint tốt nhất vào weights/pilot_vn6/manifest.json
│   └── security_audit.py                   # Quét secret, dangerous sink, pip-audit & npm audit
├── docs/                                   # 10 tài liệu hướng dẫn & nghiệm thu đầy đủ
│   ├── 01_research_and_blueprint.md
│   ├── 02_environment_and_kaggle_guide.md
│   ├── 03_vn_dataset_and_golden_gt_guide.md
│   ├── 04_tracking_and_twogate_counting.md
│   ├── 05_multirecipe_training_guide.md
│   ├── 06_benchmark_and_reporting_guide.md
│   ├── 07_backend_database_and_worker_guide.md
│   ├── 08_frontend_dashboard_guide.md
│   ├── 09_security_qa_and_handover_report.md
│   └── 10_phase2_production_docker_and_kaggle_guide.md
├── reports/                                # Báo cáo JSON, 17 PNG figures, Excel 7-sheet & 7 CSV
│   ├── step2_env_smoke_report.json         # ... -> step9_security_audit_report.json
│   ├── figures/                            # step3..step6 charts (150 DPI PNG)
│   └── exports/                            # vn_toll_4model_benchmark_report.xlsx & sheets_csv/
├── tests/                                  # Bộ kiểm thử tự động Step 2 -> Step 9
│   ├── test_step2_config_and_env.py
│   ├── test_step3_data_and_golden.py
│   ├── test_step4_tracking_and_counting.py
│   ├── test_step5_training_and_recipes.py
│   ├── test_step6_evaluation_and_reporting.py
│   ├── test_step7_backend_and_database.py
│   └── test_step9_security_qa_and_load.py
├── data/                                   # (Gitignored) raw/, interim/, processed/, manifests/, golden/
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── .env.example
├── pyproject.toml
├── requirements-kaggle-t4.txt
└── README.md
```

---

## 5. Trạng thái Lộ trình 9 Bước (9-Step Roadmap — `v1.0.0` Complete)

| Step | Giai đoạn | Kết quả Bàn giao Chính | Trạng thái |
|---|---|---|---|
| **Step 1** | **Research, Blueprint & Git Init** | Kiến trúc VN-6, phân tích license 4 models, Adversarial Review P0/P1/P2 | ✅ Hoàn tất |
| **Step 2** | **Environment & Core Scaffolding** | `.venv` (`cu128`), `src/vn_traffic/` schemas, CUDA `sm_120` & ONNX/OpenVINO smoke check | ✅ Hoàn tất |
| **Step 3** | **Data Sourcing & Golden GT Curation** | Chuẩn hóa 7 nguồn VN/quốc tế, split zero-leakage, Golden GT 3 tầng + EDA | ✅ Hoàn tất |
| **Step 4** | **Counting & Tracking Engine** | `ByteTrackTracker`, Two-Gate State Machine, Causal Class Lock, Container Merge, Suppression | ✅ Hoàn tất |
| **Step 5** | **Multi-Recipe Training Pipeline** | 3 Recipes × 4 Models (`use_kernels=False` tăng tốc 22×), parity RTX 5060 & Kaggle `T4 x2` | ✅ Hoàn tất |
| **Step 6** | **Comprehensive Benchmark & Report** | Scorecard 4 models CPU/GPU, 14 biểu đồ training/benchmark, Excel 7-sheet & 7 CSV | ✅ Hoàn tất |
| **Step 7** | **Backend API & Decoupled Worker** | SQLite WAL / PostgreSQL+TimescaleDB, Alembic, Isolated Worker, FastAPI REST + WebSocket | ✅ Hoàn tất |
| **Step 8** | **Web Dashboard UI** | React 19 + TypeScript Swiss Industrial Print Light (4 màn hình + vẽ Two-Gate ROI) | ✅ Hoàn tất |
| **Step 9** | **Security, Stress-Test & Handover QA** | Auth/RBAC, Fernet at-rest, SSRF/Rate-limit/OWASP/Privacy Blur, Security Audit & Handover Report | ✅ Hoàn tất |

---

## 6. Quickstart (`v1.2.0`)

### 6.1. Cài đặt Môi trường & Kiểm định Tự động (Environment & Verification)
```powershell
# 1. Cài đặt môi trường Local (.venv Python 3.11 + PyTorch cu128 + Jupyter Kernel)
.\scripts\setup_local_cu128.ps1

# 2. Chạy toàn bộ bộ test kiểm định (Steps 2 -> 9)
uv run pytest -q

# 3. Chạy kiểm toán bảo mật tự động (Secrets, Sinks, pip-audit, npm audit)
uv run python scripts/security_audit.py
```

### 6.2. Chạy Full-Stack Local (FastAPI `:8000` + React 19 Dashboard `:5173`)
Mở 2 cửa sổ terminal tại `d:\AI Detection`:
```powershell
# Terminal 1: Khởi chạy FastAPI Backend + Isolated Worker Manager (Port 8000)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Khởi chạy React 19 + Vite 6 Dashboard (Port 5173)
cd frontend
npm install
npm run dev
```
Truy cập Dashboard tại `http://127.0.0.1:5173` (proxy tự động chuyển tiếp `/api/*` và `/ws/*` tới `http://127.0.0.1:8000`).

### 6.3. Triển khai Production Docker Compose + TimescaleDB
```bash
# 1. Tạo cấu hình môi trường từ mẫu chuẩn
cp .env.example .env

# 2. Sinh khóa bí mật JWT & Fernet và cập nhật vào .env (cùng mật khẩu DB/RBAC)
python -c "import secrets; print('VN_TOLL_JWT_SECRET=' + secrets.token_urlsafe(48))"
python -c "from cryptography.fernet import Fernet; print('VN_TOLL_FERNET_KEY=' + Fernet.generate_key().decode())"

# 3. Build và khởi chạy cụm Production (TimescaleDB PG16 + FastAPI + Nginx :8080)
docker compose up -d --build

# 4. Kích hoạt TimescaleDB Hypertable (sau khi Alembic migrate hoàn tất)
docker compose exec timescaledb psql -U $POSTGRES_USER -d $POSTGRES_DB -f /opt/timescaledb/timescaledb_upgrade.sql
```

### 6.4. Chạy Notebooks (`00` → `06`) & Đóng gói Kaggle `T4 x2` (`30–50` Epochs)
```powershell
# Chạy kiểm chứng Notebook trên Local kernel "VN Toll Counting (Python 3.11 cu128)"
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/00_env_hardware_and_4model_smoke_test.ipynb

# Sinh trọn bộ Kaggle T4 x2 staging bundle (build/kaggle_t4x2_bundle/: dataset + 8 kernels + README_KAGGLE_PUSH.md)
uv run python scripts/build_kaggle_t4x2_bundle.py

# Đồng bộ lại trọng số VN-6 vào weights/pilot_vn6/manifest.json (tự động cấp qua GET /api/v1/jobs/weights)
uv run python scripts/sync_pilot_weights.py
```
Xem hướng dẫn đẩy Kaggle `T4 x2` (`30–50` epochs), Live Weights Auto-Discovery, Docker TimescaleDB & phát hành GitHub tags (`v1.0.0` → `v1.2.0`) tại [`docs/10_phase2_production_docker_and_kaggle_guide.md`](docs/10_phase2_production_docker_and_kaggle_guide.md).

---

## 7. Danh mục Tài liệu Kỹ thuật & Bàn giao (`docs/01` → `docs/10`)

1. [`docs/01_research_and_blueprint.md`](docs/01_research_and_blueprint.md) — Nghiên cứu bài toán giao thông VN, so sánh 4 models/license, Golden GT 3 tầng & Adversarial Audit.
2. [`docs/02_environment_and_kaggle_guide.md`](docs/02_environment_and_kaggle_guide.md) — Hướng dẫn setup Local RTX 5060 (`cu128`) & đồng bộ Kaggle `T4 x2` từ VS Code.
3. [`docs/03_vn_dataset_and_golden_gt_guide.md`](docs/03_vn_dataset_and_golden_gt_guide.md) — Quy chuẩn nhãn VN-6, 7 nguồn dữ liệu, chia tập zero-leakage & quy trình X-AnyLabeling/CVAT.
4. [`docs/04_tracking_and_twogate_counting.md`](docs/04_tracking_and_twogate_counting.md) — Thiết kế `ByteTrackTracker`, Two-Gate Virtual Loop, Causal Class Lock & Container Merge.
5. [`docs/05_multirecipe_training_guide.md`](docs/05_multirecipe_training_guide.md) — Chi tiết 3 Recipes (`A/B/C`), bất biến `effective_batch_size=16` và đọc 4 nhóm biểu đồ Step 5.
6. [`docs/06_benchmark_and_reporting_guide.md`](docs/06_benchmark_and_reporting_guide.md) — Hướng dẫn đọc chỉ số 3 tầng, mở Excel 7-sheet & chia sẻ 7 CSV Google Sheets.
7. [`docs/07_backend_database_and_worker_guide.md`](docs/07_backend_database_and_worker_guide.md) — Kiến trúc Worker tách biệt, schema 7 bảng SQLite WAL / TimescaleDB & REST/WebSocket API.
8. [`docs/08_frontend_dashboard_guide.md`](docs/08_frontend_dashboard_guide.md) — Hướng dẫn vận hành 4 màn hình React 19 Dashboard (Swiss Industrial Print Light).
9. [`docs/09_security_qa_and_handover_report.md`](docs/09_security_qa_and_handover_report.md) — **Báo cáo Nghiệm thu Điều hành ("Chú"), Bảo mật 7 Lớp, Runbook & Kết quả Thực nghiệm (`v1.2.0`).**
10. [`docs/10_phase2_production_docker_and_kaggle_guide.md`](docs/10_phase2_production_docker_and_kaggle_guide.md) — **Cẩm nang Phase 2 Production, Live Weights Auto-Discovery, Docker TimescaleDB & Kaggle `T4 x2` (`30–50` Epochs) (`v1.2.0`).**
