# VN Traffic Vehicle Detection, Tracking & Counting System

> **Bài toán doanh nghiệp (Company Assignment):** Hệ thống AI nhận diện, theo dõi và đếm lưu lượng phương tiện giao thông theo thời gian thực qua camera CCTV / trạm thu phí tại Việt Nam — tối ưu cho mật độ xe máy dày đặc, góc quay xiên, ban đêm/mưa, và vận hành ổn định ở quy mô Production.

---

## 1. Mục tiêu dự án (Project Goal)

Xây dựng pipeline End-to-End chuẩn kỹ nghệ (Production-grade Computer Vision & Data Engineering) gồm:
1. **Nhận diện 6 nhóm phương tiện đặc thù Việt Nam:** `motorbike`, `bicycle`, `car`, `bus`, `truck`, `container_trailer` (kèm quy tắc xử lý `tricycle` / xe ba gác).
2. **Benchmark công bằng 4 mô hình Object Detection thế hệ mới (2025–2026)** trên cùng bộ **Vietnamese Golden Ground-Truth** và cùng điều kiện phần cứng (`batch=1`, GPU PyTorch/TensorRT & CPU ONNX/OpenVINO).
3. **Engine theo dõi & đếm phương tiện chống sai số thực tế:** kết hợp `sv.ByteTrack` với **Two-Gate Virtual Loop State Machine**, **Causal Online Class Smoothing**, **Spatial-Temporal Suppression**, và **Container-Trailer Merge Rule**.
4. **Kiến trúc tách rời (Decoupled Inference Worker + FastAPI Backend + SQLite WAL / TimescaleDB + Web Dashboard)** đảm bảo **Zero Training-Serving Skew** (code xử lý & inference dùng chung từ `src/vn_traffic/`).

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

- **Multi-Object Tracker:** [`roboflow/supervision`](https://github.com/roboflow/supervision) (**MIT License**) — `sv.ByteTrack` (hỗ trợ giữ quỹ đạo qua occlusion ngắn, dễ tùy chỉnh `track_activation_threshold`, `lost_track_buffer`, `minimum_matching_threshold`).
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

## 5. Cấu trúc thư mục dự kiến (Planned Repository Structure)

```text
d:\AI Detection\
├── docs/                       # Tài liệu nghiên cứu, blueprint, benchmark report
│   └── 01_research_and_blueprint.md
├── configs/                    # YAML configs: taxonomy, camera ROI/gates, model hyperparams
├── data/                       # (Gitignored raw/interim/processed)
│   ├── raw/                    # Video CCTV gốc & public datasets
│   ├── interim/                # Keyframes trích xuất, pre-labels
│   ├── processed/              # Golden Ground-Truth (Tier A, B, C)
│   └── manifests/              # Split manifests (theo camera/clip, zero leakage)
├── notebooks/                  # Jupyter notebooks cho EDA, Train, Eval & Export báo cáo Excel/Biểu đồ
├── src/
│   └── vn_traffic/             # Shared core Python package (Zero Training-Serving Skew)
│       ├── taxonomy/           # Class mapping & label validation
│       ├── detectors/          # Unified wrapper cho RF-DETR, D-FINE, RT-DETRv2, YOLO26
│       ├── tracker/            # ByteTrack wrapper & motion smoothing
│       ├── counting/           # Two-Gate State Machine, Class Lock, Container Merge, Suppression
│       └── evaluation/         # Detection, MOT, Counting & Latency metrics + Excel/Chart exporter
├── backend/                    # FastAPI REST/WebSocket API + Decoupled Video Inference Worker
├── database/                   # Migrations & schema (SQLite WAL dev -> PostgreSQL/TimescaleDB prod)
├── frontend/                   # Web Dashboard (Step 8 - sau khi hoàn thiện AI pipeline)
├── reports/                    # Bảng tổng hợp Excel/CSV, confusion matrix, biểu đồ benchmark
├── tests/                      # Unit tests, geometry/state-machine tests, security/QA tests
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
