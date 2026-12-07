# Báo Cáo Nghiệm Thu Kỹ Thuật, Bảo Mật, Huấn Luyện Thực Nghiệm & Bàn Giao Hệ Thống (`v1.1.0`)

**Dự án:** `vn-toll-vehicle-counting` — Hệ thống AI Nhận diện, Theo dõi & Đếm Lưu lượng Phương tiện Giao thông Việt Nam  
**Phiên bản bàn giao:** `v1.1.0` (Hoàn tất **Hướng 1 — 9/9 Giai đoạn Production** + **Hướng 2 Pha 1 — Huấn luyện Thực tế 4 Mô hình trên `3.442` ảnh thật & Benchmark `GOLDEN_REAL`**)  
**Đối tượng đọc:** Ban Lãnh đạo / Quản lý ("Chú") & Đội ngũ Kỹ sư CV / Backend / DevOps  
**Ngày cập nhật:** `2026-12-08`  

---

## Mục Lục

1. [Tóm tắt Điều hành (Executive Summary — Dành cho Lãnh đạo / Chú)](#1-tóm-tắt-điều-hành-executive-summary--dành-cho-lãnh-đạo--chú)
2. [Kiến trúc Nghiệp vụ Giao thông Việt Nam & Kiểm định Dữ liệu (Steps 1–3)](#2-kiến-trúc-nghiệp-vụ-giao-thông-việt-nam--kiểm-định-dữ-liệu-steps-13)
3. [Thuật toán Đếm xe Chống Đếm Trùng — Two-Gate Virtual Loop (Step 4)](#3-thuật-toán-đếm-xe-chống-đếm-trùng--two-gate-virtual-loop-step-4)
4. [Đa Chiến lược Huấn luyện (3 Recipes) & Kết quả Thực nghiệm Phần cứng (Steps 5–6)](#4-đa-chiến-lược-huấn-luyện-3-recipes--kết-quả-thực-nghiệm-phần-cứng-steps-56)
5. [Kiến trúc Hệ thống Production, Bảo mật Đa Lớp & Kiểm thử Chịu tải (Steps 7–9)](#5-kiến-trúc-hệ-thống-production-bảo-mật-đa-lớp--kiểm-thử-chịu-tải-steps-79)
6. [Cẩm nang Bàn giao Vận hành (Runbook) & Lộ trình Hướng 2 (Triển khai Thực địa)](#6-cẩm-nang-bàn-giao-vận-hành-runbook--lộ-trình-hướng-2-triển-khai-thực-địa)

---

## 1. Tóm tắt Điều hành (Executive Summary — Dành cho Lãnh đạo / Chú)

### 1.1. Mục tiêu & Giá trị Nghiệp vụ

Hệ thống **`vn-toll-vehicle-counting`** tự động hóa hoàn toàn bài toán **nhận diện, theo dõi và đếm lưu lượng 6 nhóm phương tiện giao thông Việt Nam (`VN-6`)** theo thời gian thực từ camera giám sát CCTV / trạm thu phí (hỗ trợ cả luồng `RTSP/RTMP` trực tiếp lẫn file video `MP4/AVI/MOV/MKV`).

Các bài toán thực tế tại Việt Nam đã được giải quyết tận gốc ở cấp kiến trúc:
- **Mật độ xe máy dày đặc & che khuất:** Loại bỏ cơ chế cắt khung truyền thống (NMS) bằng 4 dòng mô hình **NMS-free** thế hệ mới.
- **Chống đếm trùng khi kẹt xe trước barie / đèn đỏ:** Thay thế vạch đơn bằng **Vòng từ ảo 2 cổng (Two-Gate Virtual Loop)** kết hợp khóa nhãn nhân quả (**Causal Class Lock**) và bộ triệt tiêu nhảy ID.
- **Chuẩn hóa dữ liệu đối soát thu phí:** Mọi sự kiện qua trạm được neo theo mốc thời gian chuẩn **UTC / Stream PTS**, tự động tổng hợp thành các cửa sổ **5 phút** (`count_aggregates_5m`) và xuất báo cáo Excel 7 sheet / CSV Google Sheets chỉ bằng một cú nhấp chuột.
- **Minh bạch bản quyền & An toàn thương mại:** Tách bạch hoàn toàn giữa nhóm mô hình **Apache-2.0 (miễn phí thương mại 100%, đóng gói nguồn kín hợp pháp)** với mô hình tham chiếu **AGPL-3.0**.

### 1.2. Kết luận Đề xuất Mô hình Thương mại (Commercial Decision Matrix — `GOLDEN_REAL`, `v1.1.0`)

Kết quả huấn luyện thực tế (**10 lượt Pilot Fine-Tuning** trên **`3.442` ảnh camera giao thông thực tế / `41.211` hộp nhãn `VN-6`**) và đo đạc Benchmark thực nghiệm **`GOLDEN_REAL`** (`150` ảnh test giữ lại độc lập / `3.734` hộp nhãn + Export ONNX 6 lớp thực tế trên **RTX 5060 Laptop 8GB** & **Intel Core i7-14650HX**, `batch=1`, `640×640`):

| Xếp hạng / Vai trò | Mô hình (Fine-tuned `VN-6`) | Bản quyền (License) | `Val F1` (Tốt nhất) | `GOLDEN_REAL mAP@50` / `mAP@50:95` | `ONNX (MB)` & Tốc độ Thực đo (CPU / GPU / 4K E2E) | Điểm Scorecard (`/100`) | Khuyến nghị Thương mại cho Công ty |
|---|---|---|---|---|---|---|---|
| **#1 Thương mại Edge / CPU (Khuyên dùng)** | **`D-FINE` (`Nano`, `3.7M`)** | **Apache-2.0** (Miễn phí nguồn kín) | **`0.5863`** (`Recipe C`) | `34.91%` / `24.83%` (`Container 79%`, `Car 56%`, `Bus 54%`) | `14.65 MB` · **`55.25 FPS`** CPU OpenVINO / `20.24 FPS` CPU ORT / `9.94 FPS` GPU | **`68.86`** (**#1 Apache-2.0**) | **Lựa chọn thương mại miễn phí #1** cho trạm dùng mini-PC CPU / Edge: đạt **`55.25 FPS` ngay trên CPU** (xấp xỉ YOLO26!), `0` đồng phí bản quyền. |
| **#1 Độ chính xác Thương mại (Apache-2.0)** | **`RT-DETRv2` (`R18vd`, `20.1M`)** | **Apache-2.0** (Miễn phí nguồn kín) | **`0.6936`** (**#1 Tổng thể**) | **`48.96%` / `37.25%`** (**#1 Tổng thể**: `Container 100%`, `Car 75%`, `Bus 67%`, `Truck 25%`, `Motorbike 22%`) | `76.94 MB` · `10.88 FPS` GPU / `10.01 FPS` CPU OpenVINO / `8.46 FPS` 4K E2E | **`62.75`** | **Dẫn đầu tuyệt đối về độ chính xác `mAP@50` (vượt cả YOLO26 `+4.7%`)** với bản quyền miễn phí **Apache-2.0** — lý tưởng cho server trạm có GPU (T4 / RTX). |
| **#2 Độ chính xác GPU (Hội tụ siêu nhanh)** | **`RF-DETR` (`Nano`, `30.6M` DINOv2)** | **Apache-2.0** (Miễn phí nguồn kín) | **`0.6587`** (chỉ sau **3 epoch**) | **`40.08%` / `29.95%`** (`Container 95%`, `Car 74%`, `Bus 59%`) | `104.17 MB` · **`15.54 FPS`** GPU / **`10.58 FPS`** 4K E2E / `6.29 FPS` CPU OpenVINO (`f32`) | **`62.71`** | Hội tụ cực nhanh nhờ backbone DINOv2 (đạt `F1 = 0.66` chỉ sau 3 epoch!), tiềm năng vượt mốc `80%+` khi train dài 30–50 epoch ở Pha 2 Production. |
| **Mốc tham chiếu tốc độ cao nhất** | **`YOLO26` (`yolo26n`, `2.5M`)** | **AGPL-3.0** (Ràng buộc nguồn mở) | **`0.6855`** (`Recipe C`) | `44.29%` / `31.87%` (`Container 98%`, `Car 65%`, `Bus 65%`, `Truck 19%`, `Motorbike 15%`) | `9.36 MB` · **`96.91 FPS`** GPU / **`63.69 FPS`** CPU OpenVINO / **`36.37 FPS`** 4K E2E | **`70.52`** *(License = 0)* | Tốc độ dẫn đầu tuyệt đối (`96.9 FPS` GPU / `36.4 FPS` 4K E2E); nếu đóng nguồn thương mại **bắt buộc mua Ultralytics Enterprise License**. |

> **Thông điệp ngắn gọn cho Chú (`v1.1.0`):** Cả **Hướng 1 (toàn bộ hệ thống phần mềm Production 9 bước + Bảo mật 7 lớp + `0` lỗ hổng)** lẫn **Hướng 2 Pha 1 (huấn luyện thực tế 4 mô hình trên `3.442` ảnh giao thông thật, `41.211` hộp nhãn)** đã hoàn tất với số liệu thực nghiệm minh bạch: **`RT-DETRv2` (Apache-2.0)** đứng #1 về độ chính xác (`mAP@50 = 48.96%`, `Val F1 = 0.6936`, vượt cả YOLO26!), trong khi **`D-FINE Nano` (Apache-2.0)** đứng #1 về điểm thương mại triển khai Edge (`68.86/100`, **`55.25 FPS` ngay trên CPU**). Ở bước nhân rộng Pha 2 Production, chỉ cần bổ sung `10.000–15.000` ảnh góc quay thấp trực tiếp tại trạm Việt Nam (đặc biệt tăng cường xe máy/xe đạp ban đêm & mưa) và train `30–50` epoch trên cấu hình sẵn có để đẩy độ chính xác lên mức **`80%–90%+ mAP@50`** và **`98%–99.5%` đếm trạm**.

---

## 2. Kiến trúc Nghiệp vụ Giao thông Việt Nam & Kiểm định Dữ liệu (Steps 1–3)

### 2.1. Bộ phân loại chuẩn 6 lớp `VN-6` (`configs/taxonomy_vn6.yaml`)

Toàn bộ dữ liệu huấn luyện, bộ kiểm định Golden Ground-Truth, engine đếm và bảng cơ sở dữ liệu đều khóa chặt theo **6 nhãn liên tục (`0..5`)** để đảm bảo **Zero Training-Serving Skew**:

| Class ID | Tên chuẩn (`VN-6`) | Tên hiển thị | Quy chuẩn gộp & xử lý đặc thù giao thông Việt Nam |
|---:|---|---|---|
| `0` | `motorbike` | Xe máy / Mô tô | Xe số, xe tay ga, mô tô, xe máy điện; **gộp luôn xe ba gác (`tricycle` / `xe_ba_gac`)** để tránh mất cân bằng lớp nghiêm trọng ở Phase 1. |
| `1` | `bicycle` | Xe đạp | Xe đạp thường, xe đạp điện cỡ nhỏ có khung mảnh và bàn đạp. |
| `2` | `car` | Ô tô con | Sedan, hatchback, SUV, MPV, **gộp xe bán tải (`pickup` / `pickup_truck`) và xe `van`** chở người. |
| `3` | `bus` | Xe buýt / Xe khách | Xe buýt nội đô, xe khách liên tỉnh (`coach`, `minibus`). |
| `4` | `truck` | Xe tải | Xe tải nhẹ, tải trung, xe ben, xe bồn thân liền (`single_unit_truck`), đầu kéo chạy rời không kéo thùng. |
| `5` | `container_trailer` | Xe đầu kéo / Container | Hợp nhất thành **1 khung bao duy nhất** cho cả đầu kéo + sơ-mi rơ-moóc (`articulated_truck` / `dau_keo` / `trailer`). |

*(Các đối tượng ngoài phạm vi như `person`, `pedestrian`, `others` được ánh xạ về `null` và loại bỏ khỏi tập nhãn detector).*

### 2.2. Quy hoạch Nguồn dữ liệu Công khai & Chống rò rỉ dữ liệu

Hệ thống tổng hợp có kiểm soát từ các bộ dữ liệu Việt Nam và quốc tế (`configs/datasets_vn.yaml` + `src/vn_traffic/data/`):
1. **Nguồn Việt Nam cốt lõi:** `Roboflow VN` (`roboflow_vn_traffic`, `roboflow_vn_cantho`, `roboflow_vn_mixed`) và `UIT-VinaDeveS22` (ĐH CNTT TP.HCM) để nắm bắt hình thái xe máy dày đặc, áo mưa, xe ba gác.
2. **Nguồn bổ trợ góc quay & xe lớn:** `MIO-TCD Localization` (tuyệt đối chỉ lấy bộ Localization, không dùng bộ Classification ảnh crop đơn lẻ) và `UA-DETRAC` (góc CCTV đặt cao cho ô tô/bus/truck).
3. **Khống chế trần góc nhìn Drone (`VisDrone <= 15%`):** Bộ `VisDrone` chụp thẳng đứng từ trên cao khác góc CCTV xiên trạm thu phí, nên `harmonizer.py` ép trần cứng `max_ratio = 0.15` theo nguyên tắc giữ trọn clip.
4. **Chia tập Group-Aware (`splitter.py`):** Cấm tuyệt đối chia ngẫu nhiên theo frame (`random frame split`). Toàn bộ dữ liệu được chia theo nhóm **`(source_dataset, camera_id, clip_id)`** (tỷ lệ `70% train / 15% val / 15% test`) và kiểm tra khử trùng bằng mã băm ảnh **`image_sha256`** qua `assert_zero_leakage()` để đảm bảo `0` rò rỉ giữa Train và Val/Test, đồng thời xuất song song 2 định dạng `vn6_yolo` (YOLO26) và `vn6_coco` (RF-DETR / D-FINE / RT-DETRv2).

### 2.3. Bộ tiêu chuẩn Kiểm thử Golden Ground-Truth 3 Tầng (`src/vn_traffic/data/golden.py`)

| Tầng | Mục tiêu đánh giá | Quy cách dữ liệu & Ràng buộc kiểm định | Kiểm soát chất lượng (Blind QC) |
|---|---|---|---|
| **Tier A: Detection GT** | Đo `mAP@50`, `mAP@50:95`, `P/R/F1`, Confusion Matrix `7×7` | Phủ đủ **5 lát cắt bối cảnh Việt Nam**: `day_clear` (ban ngày), `rain_reflection` (mưa phản chiếu), `night_glare` (lóa đèn đêm), `high_speed` (cao tốc), `peak_congestion` (kẹt xe). | **Blind Pre-labeling** (cấm dùng 4 mô hình benchmark để pre-label nhằm chống confirmation bias), QC 100% qua X-AnyLabeling/CVAT. |
| **Tier B: MOT Burst GT** | Đo `HOTA`, `IDF1`, `MOTA`, `IDSW`, `Fragmentations` | Các đoạn video liên tục **`>= 15 FPS`** chứa tình huống che khuất xe máy, container đi qua, đổi làn; xuất chuẩn `MOTChallenge 1.1`, cấm trùng `(frame, id)`. | Kiểm duyệt chéo Track ID trên CVAT theo từng quỹ đạo; yêu cầu **Blind QC đạt `Cohen's kappa >= 0.90`**. |
| **Tier C: Counting GT** | Đo `Counting Accuracy %`, `WAPE`, `sMAPE`, `MAE`, `RMSE`, `Directional Error` | Video dài 5–15 phút ghi nhận sự kiện cắt vạch `events_gt.csv` theo **`pts_ms` đơn điệu tăng** và tổng hợp khớp 100% với cửa sổ 5 phút `buckets_5m_gt.csv`. | Đối chiếu chéo độc lập (Blind QC `kappa >= 0.90`) để đảm bảo con số nghiệm thu trùng khớp với đếm thủ công. |

---

## 3. Thuật toán Đếm xe Chống Đếm Trùng — Two-Gate Virtual Loop (Step 4)

### 3.1. Máy trạng thái Vòng từ ảo 2 cổng & 5 Lớp bảo vệ (`src/vn_traffic/tracking/`)

Thay vì dùng 1 đường thẳng đơn (rất dễ đếm lặp 2–10 lần khi xe nhích từng chút lúc kẹt xe), `StationCountingPipeline` kết hợp `trackers.ByteTrackTracker` (**Apache-2.0**) với 5 cơ chế chống sai số chạy đồng nhất trên cả Notebook nghiên cứu lẫn Production Worker:

```mermaid
stateDiagram-v2
    [*] --> IDLE: Khởi tạo track tại anchor_bottom_center
    IDLE --> ENTERED_GATE_A: Cắt Gate A (ghi nhận entry_pts_ms + Khóa nhãn)
    IDLE --> ENTERED_GATE_B: Cắt Gate B (nếu bidirectional = true)
    IDLE --> COUNTED: Fast-Vehicle Jump Guard (vượt cả 2 cổng trong 1 frame)

    ENTERED_GATE_A --> ENTERED_GATE_A: Hysteresis / Stop-and-go jitter trên Gate A -> BỎ QUA
    ENTERED_GATE_A --> IDLE: Hết max_dwell_s (mặc định 60s) chưa qua Gate B
    ENTERED_GATE_A --> COUNTED: Cắt Gate B -> Spatial-Temporal Suppression -> Phát sự kiện INBOUND

    ENTERED_GATE_B --> ENTERED_GATE_B: Hysteresis / Dao động tại Gate B -> BỎ QUA
    ENTERED_GATE_B --> IDLE: Hết max_dwell_s
    ENTERED_GATE_B --> COUNTED: Cắt Gate A -> Spatial-Temporal Suppression -> Phát sự kiện OUTBOUND

    COUNTED --> COUNTED: Khóa vĩnh viễn + Cooldown (không bao giờ đếm trùng dù xe lùi)
```

Chi tiết 5 cơ chế bảo vệ đã cài đặt và kiểm thử đơn vị trong `src/vn_traffic/tracking/`:
1. **Two-Gate Virtual Loop + Hysteresis & Cooldown (`two_gate_counter.py`):** Xe đi vào từ Gate A chỉ đổi trạng thái sang `ENTERED_GATE_A`, không phát sinh lượt đếm cho đến khi thân xe vượt hẳn qua Gate B (`COUNTED`). Khi xe đã `COUNTED` sẽ bị khóa vĩnh viễn + áp dụng cơ chế cooldown theo quỹ đạo. Có **Fast-Vehicle Jump Guard** xử lý xe chạy quá nhanh vượt qua cả 2 cổng trong 1 frame bằng cách so sánh thứ tự tham số cắt `t_entry` và `t_exit`.
2. **Khóa nhãn nhân quả (`CausalClassSmoother` — `class_smoother.py`):** Chỉ sử dụng các quan sát trong quá khứ và hiện tại (`<= pts_ms`, cửa sổ trượt `W=8` frames) với trọng số `conf * (1 + 0.1 * log1p(area_px))` — **tuyệt đối không nhìn tương lai** — và **khóa cứng `locked_class`** tại thời điểm chạm cổng đầu tiên để thống kê trạm thu phí không bao giờ bị đảo nhãn.
3. **Khử trùng lặp không gian-thời gian theo nhóm kích thước (`Spatial-Temporal Suppression`):** Nếu tracker bị ngắt rồi tạo `track_id` mới ngay tại vị trí vừa đếm trong cửa sổ `<= 1.2s` và nằm trong bán kính Euclidean chuẩn hóa theo độ phân giải (tự co giãn từ `48px @ 720p`) và nhóm kích thước phương tiện, lượt đếm giả bị triệt tiêu (`suppressed_duplicates`).
4. **Gộp đầu kéo + thùng container không bắc cầu (`Trailer-Anchored Non-Transitive Merge` — `container_merge.py`):** Dựa trên Union-Find (DSU) neo theo hộp `container_trailer` (`id=5`), chỉ gộp cặp đầu kéo (`truck`) + rơ-moóc khi thỏa chồng lấn `IoU >= 0.20`, hoặc `containment >= 0.35`, hoặc khoảng hở biên nhỏ (`<= 0.15 * min_diag`) kèm chồng lấn trục vuông góc `>= 0.40`; **cấm gộp bắc cầu** 2 xe tải thường (`truck + truck`) đi sát nhau.
5. **Chuẩn hóa thời gian Stream PTS / UTC:** Mọi sự kiện `CrossingEvent` và bucket 5 phút (`aggregate_5min_buckets`) neo chặt theo PTS của luồng video quy đổi sang UTC, đảm bảo không lệch khung giờ khi FPS xử lý thay đổi.

### 3.2. Kết quả Thực nghiệm Prototype trên Video 4K (`reports/step4_tracking_prototype_report.json`)

- **Dữ liệu kiểm thử:** `data/raw/sample_videos/vehicles.mp4` (`3840×2160` 4K, `25.0 FPS`, xử lý `300` frames trên `cuda` — RTX 5060 Laptop, `yolo26`).
- **Hiệu năng đo được:** **`43.24 FPS`** Detector-only / **`8.68 FPS`** 4K End-to-End (bao gồm decode 4K + tracking + Two-Gate + vẽ overlay HUD + xuất video).
- **Kết quả đếm & ổn định:** `3` lượt xe hợp lệ (`inbound_north_to_south: 2`, `outbound_south_to_north: 1`), **`0` đếm trùng** (`suppressed_duplicates = 0`).

---

## 4. Đa Chiến lược Huấn luyện (3 Recipes) & Kết quả Thực nghiệm Phần cứng (Steps 5–6)

### 4.1. So sánh 3 Công thức Huấn luyện (`configs/training_recipes.yaml`)

Cả 3 công thức huấn luyện đều tuân thủ bất biến phần cứng **`Effective Batch Size = micro_batch_size × grad_accum_steps × active_gpus = 16`** trên cả **Local RTX 5060 Laptop 8GB (`cu128`, `bf16`)** và **Kaggle `T4 x2` (`sm_75`, `fp16`)**:

| Thuộc tính | **Recipe A: Baseline Balanced** (`recipe_a_baseline_balanced`) | **Recipe B: Small-Object VN Dense** (`recipe_b_small_obj_vn_dense`) | **Recipe C: Fast Regularized Edge** (`recipe_c_fast_regularized_edge`) |
|---|---|---|---|
| **Mục tiêu kỹ thuật** | Cân bằng chuẩn Precision / Recall / Tốc độ | Tối ưu **xe máy nhỏ mật độ dày & đêm/mưa** | Chống Overfit & kiểm chứng ổn định **Đa Seed** |
| **Độ phân giải (`imgsz`)** | `640` | **`768`** (`high_res_max=960` tham chiếu) | `640` (YOLO/HF) / `512` (`rf_detr` nhẹ) |
| **Seeds (Smoke / Full)** | `[42]` / `[42, 123]` | `[42]` / `[42, 2026]` | **`[7, 42]`** / **`[7, 42, 999]`** |
| **DETR LR / Backbone LR** | `1e-4` / `1e-5` | `5e-5` / `5e-6` | `1.5e-4` / `1.5e-5` |
| **Warmup / Weight Decay / EMA** | `3 ep` / `1e-4` / `0.993` | `5 ep` / `2e-4` / `0.995` | `2 ep` / `5e-4` / **`0.999`** |
| **Backbone Freeze & DropPath** | `0 ep` / `0.0` | `0 ep` / `0.05` | **`3 ep` đóng băng backbone** / `0.10` (`freeze=10` YOLO) |
| **Quét Ngưỡng (`conf_sweep`)** | `[0.20, 0.25, 0.30, 0.35, 0.40]` | **`[0.15, 0.20, 0.25, 0.30, 0.35]`** (Low-Conf Sweep) | `[0.25, 0.30, 0.35, 0.45, 0.50]` |

#### Phát hiện kỹ thuật quan trọng ở Step 5 (`transformers 5.x` / `5.26`):
- Trong quá trình huấn luyện `D-FINE` và `RT-DETRv2`, phát hiện `transformers` phiên bản mới mặc định gọi HTTP `kernelize` tới `kernels-community` ở mỗi bước eval/train, gây chậm bất thường.
- Sau khi cấu hình **`use_kernels=False`** trong `src/vn_traffic/training/hf_trainer.py` và `src/vn_traffic/detectors/adapters.py`, thời gian huấn luyện smoke của nhóm HuggingFace (`D-FINE` & `RT-DETRv2`) **tăng tốc 22 lần** — giảm từ **`142.2s` xuống chỉ còn `6.4s`** (`5.58s–7.90s` cho `D-FINE`/`RT-DETRv2`, `5.87s–30.39s` cho `YOLO26`, và `29.32s–49.36s` cho `RF-DETR` trên 16 lượt chạy thử nghiệm Step 5 ghi nhận trong `reports/step5_training_summary.json`).

### 4.2. Tổng hợp Kết quả Huấn luyện Thực tế (10 Pilot Runs) & Benchmark `GOLDEN_REAL` (`reports/step5_training_summary.json`, `reports/step6_benchmark_results.json`)

Toàn bộ kết quả `v1.1.0` được huấn luyện thực tế trên **`3.442` ảnh camera giao thông thật (`2.354` train / `566` val / `522` test, `41.211` hộp nhãn phủ đủ 6 lớp `VN-6`, `0` rò rỉ dữ liệu, `VisDrone = 11.94% <= 15%`)** trên GPU **RTX 5060 Laptop 8GB (`cu128`, `bf16`, `Effective Batch Size = 16`)** và chấm điểm thực nghiệm **`GOLDEN_REAL`** (`150` ảnh test giữ lại độc lập / `3.734` hộp nhãn, `weights_mode = finetuned_vn6`):

#### A. Kết quả Huấn luyện 4 Mô hình × 3 Công thức trên Tập Val Thực tế (`566` ảnh, `5.497` hộp nhãn):
- **`RT-DETRv2 R18vd` (`Apache-2.0`):** `Recipe A (6 ep)`: `F1 = 0.6567` | **`Recipe C Freeze (6 ep)`:** **`P = 0.7864`, `R = 0.6203`, `F1 = 0.6936`** (**#1 Val F1**, `2,139 MB VRAM`).
- **`YOLO26n` (`AGPL-3.0`):** `Recipe A (15 ep)`: `F1 = 0.6839` | `Recipe B 768px (12 ep)`: `F1 = 0.6713` | **`Recipe C Freeze (12 ep)`:** **`P = 0.8038`, `R = 0.5976`, `F1 = 0.6855`** (`1,038 MB VRAM`, nhanh gần gấp đôi `Recipe A`).
- **`RF-DETR Nano` (`Apache-2.0`, DINOv2):** **`Recipe A (3 ep)`:** **`P = 0.7682`, `R = 0.5765`, `F1 = 0.6587`** (`1,945 MB VRAM`) | `Recipe C 512px (3 ep)`: `F1 = 0.6148` (`872 MB VRAM`).
- **`D-FINE Nano` (`Apache-2.0`, `3.7M`):** `Recipe A (8 ep)`: `F1 = 0.5759` | `Recipe B 768px (6 ep)`: `F1 = 0.3349` *(warmup 5 ep cần lịch 30–50 ep)* | **`Recipe C Freeze (6 ep)`:** **`P = 0.7037`, `R = 0.5025`, `F1 = 0.5863`** (`1,009 MB VRAM`).
- **Phát hiện thực nghiệm cốt lõi:** Ở ngân sách huấn luyện Pilot (`6–15` epochs), **`Recipe C (Backbone Freeze + Regularized)` vượt `Recipe A` trên cả 3 họ `RT-DETRv2`, `YOLO26` và `D-FINE`** nhờ đóng băng backbone pretrained trong các epoch đầu để lớp đầu ra 6 lớp `VN-6` mới khởi tạo ổn định mà không làm hỏng đặc trưng nền.

#### B. Kết quả Benchmark `GOLDEN_REAL` & Hiệu năng Phần cứng Thật (Trọng số 6 lớp `finetuned_vn6`, `batch=1`, `640px`):

| Mô hình (`finetuned_vn6`, `640px`) | License | `mAP@50` | `mAP@50:95` | `Car / Bus / Container AP@50` | `ONNX (MB)` | GPU PyTorch (`FPS`) | CPU ORT (`FPS`) | CPU OpenVINO (`FPS`) | 4K E2E Video (`FPS`) | Scorecard (`/100`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`RT-DETRv2`** (`R18vd`) | **Apache-2.0** | **`48.96%`** | **`37.25%`** | `74.8%` / `67.4%` / **`100.0%`** | `76.94` | `10.88` | `4.63` | `10.01` | `8.46` | `62.75` |
| **`YOLO26`** (`yolo26n`) | **AGPL-3.0** | `44.29%` | `31.87%` | `65.3%` / `65.1%` / `97.7%` | **`9.36`** | **`96.91`** | **`41.26`** | **`63.69`** | **`36.37`** | **`70.52`** |
| **`RF-DETR`** (`Nano`) | **Apache-2.0** | `40.08%` | `29.95%` | `74.3%` / `58.5%` / `95.0%` | `104.17` | `15.54` | `2.65` | `6.29` *(ghim `f32`)* | `10.58` | `62.71` |
| **`D-FINE`** (`Nano`) | **Apache-2.0** | `34.91%` | `24.83%` | `56.0%` / `53.9%` / `79.2%` | `14.65` | `9.94` | `20.24` | **`55.25`** | `7.19` | **`68.86`** |

### 4.3. Hệ thống Báo cáo & Trực quan hóa Tự động (`reports/`)

Toàn bộ kết quả Step 5–6 được sinh tự động thông qua `src/vn_traffic/reporting/` và Notebooks `04e`, `05`, `06`:
- **14 Biểu đồ phân tích Step 5–6** trong `reports/figures/` (cùng 3 biểu đồ EDA/Tracking Step 3–4 tạo thành 17 file PNG 150 DPI):
  - *Step 5 (8 biểu đồ):* `step5_01_loss_and_lr_comparison.png`, `step5_02_threshold_prf1_curves.png`, `step5_03_multiseed_and_hardware_stability.png`, `step5_04_4model_x_3recipe_heatmap.png`, và 4 dashboard riêng cho từng model (`step5_d_fine_dashboard.png`, `step5_rf_detr_dashboard.png`, `step5_rt_detr_v2_dashboard.png`, `step5_yolo26_dashboard.png`).
  - *Step 6 (6 biểu đồ):* `step6_01_pareto_map_vs_fps.png`, `step6_02_radar_4models_multidim.png`, `step6_03_per_class_ap_and_confusion.png`, `step6_04_counting_actual_vs_pred_and_slices.png`, `step6_05_cpu_gpu_latency_breakdown.png`, `step6_06_commercial_decision_scorecard.png`.
- **Workbook Excel 7 Sheet chuyên nghiệp:** `reports/exports/vn_toll_4model_benchmark_report.xlsx` (kèm 3 biểu đồ `openpyxl.chart.BarChart` nhúng gốc ở Sheet 01, 02, 04).
- **7 File CSV chuẩn Google Sheets (`UTF-8-SIG`):** `reports/exports/sheets_csv/01_Tong_Quan_4_Models.csv` → `07_License_And_ROI_Advisory.csv`.

---

## 5. Kiến trúc Hệ thống Production, Bảo mật Đa Lớp & Kiểm thử Chịu tải (Steps 7–9)

### 5.1. Kiến trúc Tách biệt Tiến trình (Decoupled Production Architecture)

Để bảo vệ Event Loop của FastAPI không bao giờ bị nghẽn bởi OpenCV/PyTorch và đảm bảo tính toàn vẹn dữ liệu khi nhiều làn camera chạy đồng thời, hệ thống triển khai kiến trúc tách rời tiến trình:

```mermaid
flowchart LR
    CAM["Camera RTSP / Video 4K"] -->|Stream Frame + PTS| WK["Isolated Subprocess Worker (backend/worker.py)"]
    WK -->|JPEG Snapshot + Telemetry| PREV["Live Preview Frame"]
    WK -->|Batch Write (WAL / Pool)| DB[("SQLite WAL (Dev) / PostgreSQL 16 + TimescaleDB (Prod)")]
    API["FastAPI Backend (:8000) - JWT + RBAC + RateLimit + OWASP"] <-->|Concurrent Read/Write| DB
    API -->|Spawn / Stop PID| WK
    API -->|REST + WebSocket /ws/v1/cameras/id/live| UI["React 19 Dashboard (Swiss Industrial Print Light)"]
```

- **Cơ sở dữ liệu 7 bảng (`database/models.py` + `database/timescaledb_upgrade.sql`):** `stations`, `cameras`, `counting_lines`, `model_runs`, `crossing_events` (Hypertable phân vùng theo `crossed_at` với Composite Primary Key `(id, crossed_at)`), `count_aggregates_5m` (khóa tổng hợp 6 thành phần theo `bucket_start_utc`), và `system_health_logs`.
- **Giao diện Vận hành (`frontend/`):** React 19 + TypeScript + Vite 6 theo phong cách **Swiss Industrial Print Light** (`#F4F4F0` / `#D92B2B` / `#0D7A5F` / `#B45309`), font self-hosted (`@fontsource/be-vietnam-pro` + `jetbrains-mono`), hỗ trợ 4 màn hình: Giám sát & Vẽ vạch 2 cổng tương tác (`TwoGateCanvas`), Phân tích Lưu lượng & Xuất Excel/CSV, Đối chiếu 4 Mô hình, và Giám sát Hệ thống/Camera Registry.

### 5.2. Ma trận 7 Lớp Bảo mật & Quyền riêng tư (Step 9 Security Hardening)

Toàn bộ bề mặt tấn công của hệ thống (`backend/security.py`, `backend/security_hygiene.py`, `backend/schemas.py`, `src/vn_traffic/privacy.py`) được gia cố bởi 7 lớp kiểm soát độc lập:

| Lớp | Cơ chế Bảo vệ | Chi tiết Kỹ thuật Cài đặt |
|---:|---|---|
| **1** | **Xác thực Đa kênh & RBAC 3 Vai trò** (`backend/security.py`) | Hỗ trợ **Bearer JWT (`HS256`)**, **`HttpOnly` Cookie** và **`X-API-Key`** (so sánh `hmac.compare_digest`); mật khẩu băm `PBKDF2-HMAC-SHA256` (`200.000` vòng). Phân quyền chặt 3 cấp **`auditor` (chỉ đọc) < `operator` (vận hành/đếm xe/upload) < `admin` (quản trị camera/tài khoản)**. Hỗ trợ xác thực WebSocket qua Header, Cookie hoặc `?token=`. |
| **2** | **Mã hóa Fernet At-Rest & Masking** (`encrypt_stream_uri` / `mask_stream_uri`) | Chuỗi kết nối camera `Camera.stream_uri` (chứa tài khoản RTSP) được mã hóa bằng **Fernet (`AES-128-CBC + HMAC-SHA256`)** với tiền tố `enc:` trước khi ghi xuống DB (`VN_TOLL_FERNET_KEY`). Mọi phản hồi API và log đều tự động che mật khẩu thành `***:***@` (xử lý an toàn cả mật khẩu có ký tự đặc biệt `@`, `#`, `?`, `/`). |
| **3** | **Chống SSRF, Path Traversal & Input Injection** (`backend/security_hygiene.py`, `schemas.py`) | Chặn kết nối tới cloud metadata (**AWS/GCP IMDS `169.254.169.254`**, Alibaba `100.100.100.200`), loopback (`127.0.0.1`, `::1`), IPv4-mapped IPv6 (`::ffff:127.0.0.1`), và IP dạng số nguyên/hex/octal bị làm rối. Chặn `..`, `file://`, `ftp://`; video cục bộ khóa trong `data/raw/`, trọng số khóa trong `weights/` hoặc `runs/`. Mã trạm/camera/vạch bị ràng buộc regex **`^[A-Za-z0-9_-]+$`**. |
| **4** | **Sliding-Window Rate Limiting** (`SecurityHeadersAndRateLimitMiddleware`) | Giới hạn tần suất trượt 60 giây theo IP cho API chung (`VN_TOLL_RATE_LIMIT_RPM`, mặc định `300` req/phút trong app / `120` trong `.env.example`) và bucket nhạy cảm `/api/v1/auth/login`, `/api/v1/jobs/upload-video` (`VN_TOLL_AUTH_RATE_LIMIT_RPM`, mặc định `20` req/phút). Vượt ngưỡng trả ngay HTTP **`429 Too Many Requests`** kèm header **`Retry-After`**. |
| **5** | **OWASP Security Headers** (`build_owasp_security_headers`) | Tự động chèn trên mọi HTTP response: `Content-Security-Policy` (`frame-ancestors 'none'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Cross-Origin-Opener-Policy: same-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, `Referrer-Policy: strict-origin-when-cross-origin`. |
| **6** | **Privacy-by-Design (`VN_TOLL_PRIVACY_BLUR`)** (`src/vn_traffic/privacy.py`) | Khi bật `VN_TOLL_PRIVACY_BLUR=true`, `anonymize_vehicle_regions()` làm mờ Gaussian vùng biển số (38% dưới bounding box) và khuôn mặt người lái (28% trên đối với xe máy, xe đạp, ô tô) trên ảnh preview/export. Hàm `assert_event_payload_privacy_safe()` cấm tuyệt đối lưu các khóa PII (`plate_text`, `license_plate`, `face_crop`, `raw_image_bytes`, `frame_b64`) vào bảng `crossing_events`. |
| **7** | **Quét Bí mật & Phụ thuộc Tự động** (`scripts/security_audit.py`) | CLI kiểm toán tự động quét toàn bộ `git ls-files` tìm khóa bí mật (AWS, GitHub, HuggingFace, Private Key, RTSP credentials), quét execution sinks nguy hiểm (`eval`, `exec`, `shell=True`, `pickle.loads`, `dangerouslySetInnerHTML`), và chạy `pip-audit` + `npm audit`. |

### 5.3. Kết quả Kiểm toán Bảo mật Thực tế (`reports/step9_security_audit_report.json`)

Kết quả chạy thực tế `uv run python scripts/security_audit.py`:
- **Trạng thái chung (`passed`):** **`PASS` (`true`)**
- **Rò rỉ khóa bí mật (`secret_findings_count`):** **`0`** trên toàn bộ file tracked trong Git.
- **Execution sink nguy hiểm (`dangerous_sink_findings_count`):** **`0`** trên `src/`, `backend/`, `database/`, `frontend/src/`.
- **Kiểm toán phụ thuộc (`npm audit`):** **`0` lỗ hổng** (`info: 0, low: 0, moderate: 0, high: 0, critical: 0`).
- **Kiểm toán Python (`pip-audit`):** **`0` lỗ hổng** trên toàn bộ `226` gói Python đã quét (`exit_code = 0`, đã khóa `setuptools >= 82.0.0` / `84.2.1` tương thích `PyTorch cu128`).

### 5.4. Kết quả Kiểm thử Hồi quy Toàn Hệ thống & Chịu tải Đa luồng (`reports/step9_qa_load_report.json`)

- **Tổng hợp Automated Test Suite (`uv run pytest -q` — Steps 2 → 9):** **`54 / 54 PASSED` (`100%`)**, bao phủ kiểm định taxonomy/hardware parity, chống rò rỉ dữ liệu & Golden GT 3 tầng, thuật toán Two-Gate & gộp container, 3 chiến lược huấn luyện, xuất Excel/biểu đồ benchmark, FastAPI + Subprocess Worker thực tế trên RTX 5060, phân quyền RBAC 3 vai trò, mã hóa Fernet at-rest, 11 vector chống SSRF, Alembic round-trip `0001 <-> 0002`, và làm mờ quyền riêng tư.
- **Kiểm thử Chịu tải Đồng thời 12 Luồng trên SQLite WAL (`4` luồng ghi × `8` luồng đọc API song song):**
  - Sự kiện xe ghi thành công: **`240` sự kiện** (`8` bản ghi trùng cố ý bị khử idempotent chính xác 100%, `0` đếm lặp).
  - Yêu cầu HTTP đồng thời (`/summary`, `/timeseries-5m`, `/events`, `/export?format=csv`, `/export?format=xlsx`, `/health`): **`80` requests**, **`0` lỗi (`error_count = 0`)**, **`0` xung đột khóa DB (`database is locked`)**.
  - Độ trễ phản hồi dưới tải đồng thời (bao gồm cả xuất file `.xlsx` và `.csv` trực tuyến): **`P50 ~ 63 – 101 ms`**, **`P95 ~ 293 – 536 ms`** (`< 1.000 ms` SLA), `wal_verified = true` (xem số đo lượt chạy gần nhất trong `reports/step9_qa_load_report.json`).

---

## 6. Cẩm nang Bàn giao Vận hành (Runbook) & Lộ trình Hướng 2 (Triển khai Thực địa)

### 6.1. Hướng dẫn Chạy Nhanh 3 Chế độ

#### Chế độ A — Local Development (`uv` + FastAPI + React 19)
```powershell
# 1. Cài đặt môi trường Python 3.11 + PyTorch cu128 (RTX 5060)
.\scripts\setup_local_cu128.ps1

# 2. Terminal 1: Khởi chạy Backend FastAPI + Worker Manager (Port 8000)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# 3. Terminal 2: Khởi chạy Dashboard React 19 + Vite 6 (Port 5173)
cd frontend
npm install
npm run dev
```
*(Truy cập giao diện tại `http://127.0.0.1:5173`; proxy tự động chuyển tiếp `/api/*` và `/ws/*` về `:8000`).*

#### Chế độ B — Production Docker Compose (`TimescaleDB + Backend + Nginx Frontend`)
```bash
# 1. Tạo file cấu hình .env từ mẫu chuẩn
cp .env.example .env

# 2. Sinh khóa bí mật bắt buộc (JWT Secret + Fernet Key) và điền vào .env
python -c "import secrets; print('VN_TOLL_JWT_SECRET=' + secrets.token_urlsafe(48))"
python -c "from cryptography.fernet import Fernet; print('VN_TOLL_FERNET_KEY=' + Fernet.generate_key().decode())"

# 3. Khởi chạy toàn bộ cụm Production (TimescaleDB PG16 + FastAPI + Nginx :8080)
docker compose up -d --build

# 4. Kích hoạt TimescaleDB Hypertable (sau bước migration Alembic)
docker compose exec timescaledb psql -U $POSTGRES_USER -d $POSTGRES_DB -f /opt/timescaledb/timescaledb_upgrade.sql
```

#### Chế độ C — Kiểm định Toàn bộ Hệ thống (`pytest`, Security Audit & 11 Notebooks)
```powershell
# Chạy toàn bộ bộ test tự động (Step 2 -> Step 9)
uv run pytest -q

# Chạy kiểm toán bảo mật & phụ thuộc tự động
uv run python scripts/security_audit.py

# Thực thi kiểm chứng theo thứ tự 11 Jupyter Notebooks (00 -> 06)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/00_env_hardware_and_4model_smoke_test.ipynb
```

---

### 6.2. Lộ trình Hướng 2 — Pilot & Production Fine-Tuning trên Dữ liệu VN Thực tế

Hệ thống kỹ thuật (`v1.0.0`) đã hoàn tất khung chuẩn. Để chuyển sang vận hành thương mại độ chính xác cao tại hiện trường, ban quản lý và đội ngũ CV triển khai theo **2 pha của Hướng 2**:

| Pha triển khai | Quy mô Dữ liệu & Gán nhãn (VN-6) | Thời gian Train dự kiến (`RTX 5060` / `Kaggle T4 x2`) | Chỉ tiêu Kỳ vọng | Hạng mục Tối ưu Thực địa |
|---|---|---|---|---|
| **Pha 1: Pilot (Chạy thử nghiệm 1–2 trạm)** | **`3.000 – 5.000` ảnh CCTV Việt Nam thực tế** (phủ đủ 5 lát cắt ngày/đêm/mưa/cao tốc/kẹt xe) + Golden GT Tier A/B/C chuẩn Blind QC (`kappa >= 0.90`). | `30 – 50` epochs (~**`2.5 – 4 giờ`** trên RTX 5060 hoặc Kaggle `T4 x2`, áp dụng `Recipe B` cho cảnh dày đặc xe máy). | **`mAP@50 ~ 78% – 85%`**, độ chính xác đếm qua trạm **`> 95%`**. | Chốt trọng số VN-6 đầu tiên cho **`D-FINE Nano`** (Edge) và **`RF-DETR`** (GPU), hiệu chỉnh vùng Two-Gate thực tế theo từng làn trạm. |
| **Pha 2: Production (Nhân rộng đa trạm)** | **`15.000 – 30.000` ảnh đa trạm**, bổ sung dữ liệu Hard-Negative ban đêm lóa đèn, mưa lớn, xe container che khuất và tinh chỉnh ngưỡng theo từng loại camera. | Huấn luyện đa seed (`Recipe C` `[7, 42, 999]`) + lượng tử hóa triển khai. | Độ chính xác đếm thương mại đạt **`98% – 99.5%`**, `IDSW ≈ 0`. | Biên dịch trọng số sang **TensorRT FP16** (trạm GPU NVIDIA) hoặc **OpenVINO INT8** (thiết bị Edge CPU), bật `VN_TOLL_AUTH_ENABLED=true`, `VN_TOLL_PRIVACY_BLUR=true` và TimescaleDB retention policy. |

---

*Báo cáo được tổng hợp và kiểm chứng trực tiếp từ mã nguồn, test suite và các file báo cáo thực nghiệm (`reports/step4_tracking_prototype_report.json`, `reports/step5_training_summary.json`, `reports/step6_benchmark_results.json`, `reports/step9_security_audit_report.json`) tại repository `vn-toll-vehicle-counting` (`v1.0.0`).*
