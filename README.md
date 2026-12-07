# `vn-toll-vehicle-counting` — VN Traffic Vehicle Detection, Tracking & Counting System

> **Bài toán doanh nghiệp (Company Assignment):** Hệ thống AI nhận diện, theo dõi và đếm lưu lượng phương tiện giao thông theo thời gian thực qua camera CCTV / trạm thu phí tại Việt Nam — tối ưu cho mật độ xe máy dày đặc, góc quay xiên, ban đêm/mưa, và vận hành ổn định ở quy mô Production.
> **GitHub Repository:** `dzyuu1612/vn-toll-vehicle-counting`

---

## 1. Mục tiêu dự án & Các quyết định đã khóa (Locked Step 1 Decisions)

Xây dựng pipeline End-to-End chuẩn kỹ nghệ (Production-grade Computer Vision & Data Engineering) gồm:
1. **Nhận diện 6 nhóm phương tiện đặc thù Việt Nam (`configs/taxonomy_vn6.yaml`):**
   `0: motorbike`, `1: bicycle`, `2: car` (bao gồm xe bán tải/pickup & van), `3: bus`, `4: truck`, `5: container_trailer` (chuẩn 1 bbox duy nhất cho đầu kéo + sơ-mi rơ-moóc).
2. **Benchmark công bằng 4 mô hình Object Detection thế hệ mới (`configs/models_4way.yaml`):**
   - `rf_detr` (`RFDETRNano` / `RFDETRSmall`, **Apache-2.0**, `rfdetr`)
   - `d_fine` (`ustc-community/dfine-nano-coco` / `ustc-community/dfine-small-obj2coco`, **Apache-2.0**, `transformers`)
   - `rt_detr_v2` (`PekingU/rtdetr_v2_r18vd` / `PekingU/rtdetr_v2_r34vd`, **Apache-2.0**, `transformers`)
   - `yolo26` (`yolo26n.pt` / `yolo26s.pt`, **AGPL-3.0** — Speed Benchmark Reference, `ultralytics`)
3. **Song song 2 môi trường phần cứng công bằng (`configs/hardware_profiles.yaml`):**
   Huấn luyện cả 4 mô hình trên **Local RTX 5060 Laptop 8GB (`sm_120`, `cu128`, `BF16`)** VÀ **Kaggle `T4 x2` (`sm_75`, `FP16`, tuyệt đối tránh `P100 sm_60`)** với tham số đồng nhất: `effective_batch_size = 16` (`micro_batch_size * grad_accum_steps * num_gpus`), `seed = 42`, `epochs = 50` (`smoke_epochs = 2`), `imgsz = 640` (tùy chọn `960`), và benchmark CPU `batch = 1` trên `onnxruntime` & `openvino`.
4. **Pipeline dữ liệu công khai VN & Golden GT (`data/golden/`):** Ánh xạ chuẩn hóa từ COCO, MIO-TCD Localization, UA-DETRAC, VisDrone kết hợp dữ liệu camera VN theo 3 tier (`tier_a_detection`, `tier_b_mot_burst`, `tier_c_long_count`).
5. **Engine theo dõi & đếm phương tiện chống sai số thực tế (`configs/station_default.yaml`):** kết hợp `trackers.ByteTrackTracker` (**Apache-2.0**) + `supervision` (**MIT**) với **Two-Gate Virtual Loop State Machine**, **Causal Online Class Smoothing + Class Lock**, **Spatial-Temporal Suppression**, và **Container-Trailer Merge Rule**.
6. **Kiến trúc tách rời (`src/vn_traffic/` + `backend/` + `database/` + `frontend/`):** đảm bảo **Zero Training-Serving Skew**.

---

## 2. Bộ 4 mô hình Benchmark (Multi-Agent Cross-Checked Lineup)

| # | Model | Variants | Source Repo | License | Kiến trúc & Vai trò trong Benchmark | Cảnh báo bản quyền thương mại |
|---|-------|----------|-------------|---------|-------------------------------------|-------------------------------|
| 1 | **RF-DETR** | `Nano`, `Small` | [`roboflow/rf-detr`](https://github.com/roboflow/rf-detr) | **Apache-2.0** | DINOv2 backbone, NMS-free Vision Transformer — **Ứng viên dẫn đầu độ chính xác trên GPU**. | Miễn phí sử dụng thương mại & closed-source (Apache-2.0). |
| 2 | **D-FINE** | `Nano`, `Small` | [`Peterande/D-FINE`](https://github.com/Peterande/D-FINE) (via HuggingFace `transformers`) | **Apache-2.0** | Fine-grained Distribution Refinement, NMS-free Hybrid DETR nhẹ — **Cân bằng Accuracy/Speed**. | Miễn phí sử dụng thương mại & closed-source (Apache-2.0). |
| 3 | **RT-DETRv2** | `R18vd`, `R34vd` | [`lyuwenyu/RT-DETR`](https://github.com/lyuwenyu/RT-DETR) (via HuggingFace `transformers`) | **Apache-2.0** | Real-Time DETR thế hệ 2 — **Industrial Baseline** xuất ONNX / OpenVINO / TensorRT cực kỳ ổn định. | Miễn phí sử dụng thương mại & closed-source (Apache-2.0). |
| 4 | **YOLO26** | `yolo26n`, `yolo26s` | [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | Native NMS-free + loại bỏ DFL (+43% tốc độ CPU ONNX so với YOLO11n) — **Speed Benchmark Reference**. | ⚠️ **BẮT BUỘC lưu ý:** AGPL-3.0 yêu cầu mở mã nguồn nếu dùng làm dịch vụ mạng, hoặc phải mua **Ultralytics Commercial License** cho sản phẩm đóng (closed-source production). |

---

## 3. Engine Tracking & Counting

- **Multi-Object Tracker:** [`roboflow/trackers`](https://github.com/roboflow/trackers) (**Apache-2.0**) `ByteTrackTracker` kết hợp [`roboflow/supervision`](https://github.com/roboflow/supervision) (**MIT License**) (tương thích hoàn toàn với `supervision>=0.32`).
- **4 cơ chế chống đếm sai (Anti-Double/Miss-Count Mechanics):**
  1. **Two-Gate Virtual Loop State Machine:** Vùng đếm gồm 2 cổng (Gate A → Gate B hoặc ngược lại) thay cho 1 đường line đơn — triệt tiêu lỗi đếm lặp khi xe dừng/nhích ngay trên vạch kẹt xe.
  2. **Causal Online Class Smoothing:** Chỉ dùng lịch sử quá khứ (`[t-k, t]`) với EMA / Weighted Vote theo confidence + area; **khóa nhãn (Class Lock)** ngay khi qua Gate 1 để không bị lật class giữa chừng (tránh `+1 car` rồi `-1 truck`).
  3. **Spatial-Temporal Suppression:** Chống nhảy ID (ID-Switch) tạo 2 lượt đếm giả tại cùng vùng không gian trong cửa sổ thời gian ngắn $\Delta t$.
  4. **Container-Trailer Merge Rule:** Gộp cặp bounding box đầu kéo + sơ-mi rơ-moóc có quan hệ hình học & vector chuyển động đồng nhất thành một thực thể `container_trailer` duy nhất.

---

## 4. Phần cứng & Môi trường huấn luyện (Hardware & Runtime Targets)

- **Local Workstation (Dev / Inference / TensorRT / CPU Benchmark):**
  - **GPU:** NVIDIA GeForce RTX 5060 Laptop 8GB VRAM (**Blackwell `sm_120`** → bắt buộc dùng **PyTorch `cu128`+**).
  - **CPU:** Intel Core i7-14650HX (benchmark CPU ONNX Runtime & OpenVINO `batch=1`).
  - **RAM:** 16 GB (giới hạn batch size, DataLoader `num_workers`, và bộ đệm frame cẩn thận để tránh OOM).
- **Cloud Training (Kaggle):**
  - Sử dụng **Kaggle `T4 x2` (`sm_75`)** cho training đa mô hình.
  - ⚠️ **Tránh `P100` (`sm_60`):** Không tương thích với PyTorch `cu128` / một số kernel hiện đại của stack 2025–2026.

---

## 5. Cấu trúc thư mục dự án (Repository Structure)

```text
vn-toll-vehicle-counting/
├── docs/                       # Tài liệu nghiên cứu, blueprint, hướng dẫn môi trường & Kaggle
│   ├── 01_research_and_blueprint.md
│   └── 02_environment_and_kaggle_guide.md
├── configs/                    # YAML configs: taxonomy_vn6, models_4way, hardware_profiles, station_default
├── data/                       # (Gitignored raw/interim/processed)
│   ├── raw/                    # Video CCTV gốc & public datasets
│   ├── interim/                # Keyframes trích xuất, pre-labels
│   ├── processed/              # Dữ liệu đã chuẩn hóa
│   ├── manifests/              # Split manifests (theo camera/clip, zero leakage)
│   └── golden/                 # Golden Ground-Truth (tier_a_detection, tier_b_mot_burst, tier_c_long_count)
├── notebooks/                  # Jupyter notebooks (00_env_hardware_and_4model_smoke_test.ipynb, ...)
├── scripts/                    # Setup Local cu128 & Kaggle VS Code sync helper
├── src/
│   └── vn_traffic/             # Shared core Python package (Zero Training-Serving Skew)
│       ├── config.py           # Pydantic v2 config schemas & auto hardware detection
│       ├── env_check.py        # CUDA sm_120 matmul test & ONNX/OpenVINO smoke check
│       ├── detectors/          # Unified wrapper cho RF-DETR, D-FINE, RT-DETRv2, YOLO26
│       ├── tracking/           # trackers.ByteTrackTracker & Two-Gate Virtual Loop State Machine
│       ├── evaluation/         # Detection, MOT, Counting & Latency metrics
│       └── reporting/          # Excel/Chart benchmark exporter
├── backend/                    # FastAPI REST/WebSocket API + Decoupled Video Inference Worker
├── database/                   # Migrations & schema (SQLite WAL dev -> PostgreSQL/TimescaleDB prod)
├── frontend/                   # Web Dashboard (Step 8)
├── reports/                    # Báo cáo JSON/Excel/CSV, confusion matrix, biểu đồ benchmark
├── tests/                      # Pytest unit & integration tests
├── pyproject.toml              # uv + PyTorch cu128 config
├── requirements-kaggle-t4.txt  # Gói tầng trên cho Kaggle T4 x2 (giữ nguyên torch Kaggle)
├── .gitignore
└── README.md
```

---

## 6. Lộ trình 9 bước & Review Gates (9-Step Phased Roadmap)

| Step | Giai đoạn | Mục tiêu chính | Review Gate |
|------|-----------|----------------|-------------|
| **Step 1** | **Research, Blueprint & Git Init** | Nghiên cứu mô hình, license, dataset, kiến trúc & khởi tạo Git | **Gate 1:** User duyệt Blueprint trước khi viết code |
| **Step 2** | **Environment & Core Scaffolding** | Setup `.venv` (`cu128`), `pyproject.toml`, `src/vn_traffic/` skeleton & unit tests | **Gate 2:** Kiểm tra PyTorch `sm_120` CUDA & test suite xanh |
| **Step 3** | **Data Sourcing & Golden GT Curation** | Thu thập public VN/global datasets + xây **Golden GT (Tier A, B, C)** | **Gate 3:** Audit chất lượng nhãn, split theo camera/clip không rò rỉ |
| **Step 4** | **Counting & Tracking Engine** | Hiện thực Two-Gate State Machine, Causal Class Lock, Container Merge, Suppression | **Gate 4:** Test synthetic + Tier B/C edge cases (kẹt xe, IDSW, container) |
| **Step 5** | **Training & Fine-Tuning Pipeline** | Fine-tune 4 models (local RTX 5060 + Kaggle `T4 x2`) với unified taxonomy | **Gate 5:** Kiểm tra convergence, không overfit, lưu checkpoints chuẩn |
| **Step 6** | **Comprehensive Benchmark & Report** | Đánh giá full Detection + MOT + Counting + Latency (`batch=1` CPU/GPU) & xuất Excel/Charts | **Gate 6:** Chọn Production Champion (khuyến nghị Apache-2.0) + báo cáo |
| **Step 7** | **Backend API & Decoupled Worker** | FastAPI + SQLite WAL / TimescaleDB schema + Video Worker streaming | **Gate 7:** Integration test end-to-end video → DB → API |
| **Step 8** | **Web Dashboard UI** | Giao diện trực quan (ROI/Two-Gate editor, live stream, biểu đồ lưu lượng, export) | **Gate 8:** UX review & live demo trạm đếm xe |
| **Step 9** | **Security, Stress-Test & Final QA** | Auth/RBAC, path traversal/RTSP SSRF check, soak test 16GB RAM / 8GB VRAM | **Gate 9:** Production Readiness Sign-Off |

---

## 7. Quickstart — Step 2 (Local RTX 5060 `cu128` & Kaggle `T4 x2`)

1. **Cài đặt môi trường Local (`uv` + Python 3.11 + PyTorch `cu128`):**
   ```powershell
   .\scripts\setup_local_cu128.ps1
   ```
2. **Chạy test kiểm định cấu hình & parity (`effective_batch_size = 16`):**
   ```powershell
   uv run pytest -q
   ```
3. **Mở & chạy Notebook kiểm chứng:**
   `notebooks/00_env_hardware_and_4model_smoke_test.ipynb` (chọn kernel `VN Toll Counting (Python 3.11 cu128)`).
4. **Đồng bộ chạy trên Kaggle `T4 x2` từ VS Code:** xem chi tiết tại [`docs/02_environment_and_kaggle_guide.md`](docs/02_environment_and_kaggle_guide.md).
