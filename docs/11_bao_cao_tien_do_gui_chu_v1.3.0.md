# BÁO CÁO TIẾN ĐỘ DỰ ÁN: HỆ THỐNG AI ĐẾM PHƯƠNG TIỆN GIAO THÔNG VIỆT NAM (VN-6)

> **Kính gửi:** Chú (Quản lý dự án công ty)  
> **Người báo cáo:** nguyndy | **Ngày báo cáo:** 12/12/2026  
> **Phiên bản hiện tại:** `v1.3.0` (Commit `3067e56`) | **Phần cứng đánh giá:** NVIDIA GeForce RTX 5060 Laptop GPU  
> **Trạng thái tổng thể:** **Hoàn thành 9/9 bước lõi + 3 pha huấn luyện dữ liệu thật - Sẵn sàng sang Pha 4 Camera Realtime**

---

## Tóm tắt điều hành (Đọc nhanh 30 giây)

Hệ thống AI **nhận diện, theo dõi và đếm 6 nhóm phương tiện Việt Nam (VN-6)** (`motorbike`, `bicycle`, `car`, `bus`, `truck`, `container_trailer`) được xây dựng cho bài toán giám sát lưu lượng trạm thu phí và tuyến đường với chi phí bản quyền **$0 (Apache-2.0)**. Đến mốc **`v1.3.0`**, toàn bộ kiến trúc Full-Stack và 3 pha huấn luyện dữ liệu thật đã hoàn tất, đạt **54/54 bài kiểm thử**, **0 lỗ hổng CVE**, sẵn sàng kết nối camera thực tế ở **Pha 4**.

| Quy mô dữ liệu thật | #1 Chính xác (Apache-2.0) | Tốc độ biên CPU (OpenVINO) | Kiểm thử tự động | Bảo mật & Lỗ hổng | Trọng số biên ONNX |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **8.401 ảnh**<br>80.406 box / 0 rò rỉ | **RT-DETRv2: 52.78%**<br>mAP@50 (+5.58 pp vs P2) | **D-FINE: 26.22 FPS**<br>*(Mốc YOLO26: 68.38 FPS)* | **54/54 PASS**<br>0 lỗi ruff / Build PASS | **0 CVE**<br>226 gói Py + npm sạch | **4/4 ONNX**<br>Đủ 4 mô hình sẵn sàng |

---

## 1. Yêu cầu bài toán & Nhu cầu thực tế

### 1.1. Vì sao bộ đếm 1 vạch truyền thống thất bại tại trạm thu phí Việt Nam?

* **Đàn xe máy hỗn hợp mật độ dày:** Xe 2 bánh (`motorbike`, `bicycle`) và xe ba gác chạy xen kẽ sát nhau, dễ bị che khuất hoặc tách sai nhãn ở góc camera đường phố/trạm thu phí.
* **Ùn ứ dừng-nhích trước barie gây đếm lặp (`double-counting`):** Bộ đếm 1 đường kẻ truyền thống đếm nhầm 1 xe nhiều lần khi xe nhích qua vạch rồi lùi/dừng khi chờ đóng phí ETC/MTC.
* **Đầu kéo container bị tách đôi (`tractor-trailer split`):** Detector thông thường dễ tách phần đầu kéo và rơ-moóc thành 2 xe tải riêng biệt, làm sai lệch sản lượng xe hạng nặng.
* **Điều kiện ánh sáng và thời tiết khắc nghiệt:** Chói đèn pha ban đêm (`night_glare`) và phản quang mặt đường khi mưa (`rain_reflection`) làm rớt độ tin cậy của detector đơn khung hình.

### 1.2. 5 yêu cầu cốt lõi của công ty (`problem_requirements`)

| Mã YC | Yêu cầu nghiệp vụ & kỹ thuật | Giải pháp đã triển khai trong hệ thống | Tham chiếu cấu hình/mã nguồn |
| :--- | :--- | :--- | :--- |
| **REQ-01** | **Phân loại chuẩn 6 lớp VN-6** | Chuẩn hóa 6 lớp (`motorbike`, `bicycle`, `car`, `bus`, `truck`, `container_trailer`); gộp bán tải/van vào `car`, xe ba gác vào `motorbike`, khóa 1 box duy nhất cho đầu kéo container. | `configs/taxonomy_vn6.yaml` |
| **REQ-02** | **Đếm 2 chiều IN/OUT chống lặp & gộp container** | Máy trạng thái **Two-Gate Virtual Loop** (`Entry -> Exit`, `t_entry < t_exit`), khử lặp không gian-thời gian (`48.0 px` / `1.2 s`), khóa nhãn **Causal Class Lock** (8 frame) và gộp đầu kéo (`IoU >= 0.20`, `containment >= 0.35`, `gap_ratio <= 0.15`). | `configs/station_default.yaml`, `two_gate_counter.py`, `pipeline.py` |
| **REQ-03** | **Chạy realtime cả GPU trạm & CPU biên** | Hỗ trợ GPU RTX 5060 Blackwell (`sm_120`, PyTorch `2.10.0+cu128`: RF-DETR `12.96 FPS`) lẫn thiết bị biên không GPU qua ONNX Runtime `1.32.0` + OpenVINO `2026.5.0` (D-FINE `26.22 FPS` CPU, `14.65 MB`). | `pyproject.toml`, `configs/models_4way.yaml` |
| **REQ-04** | **An toàn bản quyền thương mại $0** | Dùng 3 họ detector **Apache-2.0** (`RT-DETRv2`, `RF-DETR`, `D-FINE`), tracker **Apache-2.0** (`ByteTrackTracker`) và `supervision` (MIT). `YOLO26` (`AGPL-3.0`) chỉ làm mốc đối chứng tốc độ. | `configs/models_4way.yaml` |
| **REQ-05** | **Bảo mật 7 lớp, ẩn danh & lưu vết dài hạn** | RBAC 3 vai trò (`auditor < operator < admin`), JWT HS256 / PBKDF2 200.000 vòng, mã hóa Fernet AES-128, chặn SSRF 2 bộ phân tích, Privacy Blur (38% dưới / 28% trên) và TimescaleDB lưu tổng hợp 5 phút tới 3 năm (`1,095 ngày`). | `backend/security.py`, `privacy.py`, `timescaledb_upgrade.sql` |

---

## 2. Công nghệ sử dụng & Kiến trúc hệ thống

Kiến trúc 6 tầng tách lớp rõ ràng, toàn bộ phiên bản thư viện đối chiếu trực tiếp từ `.venv` và `frontend/package.json`:

| Tầng kiến trúc | Công nghệ & Phiên bản chính xác | Vai trò kỹ thuật & Bản quyền |
| :--- | :--- | :--- |
| **1. Mô hình AI (VN-6)** | `rfdetr 1.13.0` (`RFDETRNano`), `transformers 5.26.0` (`RT-DETRv2`, `D-FINE`), `ultralytics 8.4.229` (`YOLO26n`) | So sánh công bằng 4 họ detector ở `640px`: 3 mô hình **Apache-2.0** phục vụ thương mại + 1 mốc **AGPL-3.0** (`YOLO26`) đối chứng tốc độ. |
| **2. Bám vết & Đếm Two-Gate** | `trackers 2.7.0` (`ByteTrackTracker`), `supervision 0.32.3`, `vn_traffic.tracking` | Theo dõi ID (`lost_track_buffer=30`, `activation=0.25`), gộp đầu kéo/rơ-moóc, bầu chọn nhãn 8 frame trước khi qua cổng vào và tổng hợp bucket 5 phút UTC. |
| **3. Runtime Suy luận Biên** | `torch 2.10.0+cu128`, `onnx 1.23.2`, `onnxruntime 1.32.0`, `openvino 2026.5.0`, `opencv-python-headless 5.1.0.95` | Huấn luyện GPU RTX 5060 (`sm_120`) và Kaggle T4 x2; xuất ONNX opset 17; OpenVINO tăng tốc CPU `1.35x-2.03x` (FP16 cho Hybrid-DETR/YOLO26, FP32 cho RF-DETR). |
| **4. Backend & CSDL Chuỗi thời gian** | `fastapi 0.165.2`, `uvicorn 0.55.0`, `pydantic 2.14.4`, `sqlalchemy 2.1.10`, `alembic 1.20.1`, TimescaleDB PG16 | REST/WebSocket bất đồng bộ + `backend.worker` tách tiến trình độc lập (truyền `DATABASE_URL` qua env, khóa job theo camera); CSDL 7 bảng SQLite WAL / TimescaleDB nén 7-14 ngày. |
| **5. Giao diện Vận hành** | `react 19.1.0`, `typescript 5.8.3`, `vite 6.3.5`, `tailwindcss 4.1.4`, `motion 12.12.1`, `recharts 2.15.3`, `@phosphor-icons/react 2.1.7` | Giao diện sáng tối giản (Swiss Industrial UI), **Video-2 HUD** vẽ trực tiếp 2 cổng đếm/làn xe thích ứng độ phân giải (`720p->1x`, `4K->3x`), tải video & xuất CSV. |
| **6. Bảo mật & Đóng gói** | `PyJWT 2.15.1`, `cryptography 51.0.1` (Fernet), `backend.security`, `src/vn_traffic/privacy.py`, `docker-compose.yml` | Bảo vệ 7 lớp (RBAC, SSRF, Rate Limit, OWASP CSP, upload 250 MB, Privacy Blur) và đóng gói 3 container production (`timescaledb`, `backend`, `frontend` Nginx `8080:80`). |

---

## 3. Dữ liệu huấn luyện: Nguồn gốc, chất lượng & So sánh với thực tế

### 3.1. Nguồn gốc 7 bộ dữ liệu thật (8.401 ảnh / 80.406 bounding boxes)

| Nguồn (`source_key`) | Nền tảng & `repo_id` | Bản quyền | Số ảnh (Tỷ lệ) | Góc camera & Mục đích sử dụng trong VN-6 |
| :--- | :--- | :---: | :---: | :--- |
| **`kaggle_road_vehicles`** *(Mới Pha 3)* | Kaggle: [`ashfakyeafi/road-vehicle-images-dataset`](https://www.kaggle.com/datasets/ashfakyeafi/road-vehicle-images-dataset) | `dbcl-1.0` | **3.003** (`35.75%`) | Giao thông đường phố châu Á (gần bối cảnh VN); tăng mạnh mẫu `motorbike`, `bicycle`, `car`, `bus`, `truck`. |
| **`hf_ua_detrac`** | HuggingFace: [`PRAS4NTH/traffic-vehicle-detection`](https://huggingface.co/datasets/PRAS4NTH/traffic-vehicle-detection) | `cc-by-4.0` | **1.800** (`21.43%`) | Camera CCTV trên cao (28 chuỗi clip `MVI_*` góc cầu vượt/trạm); cung cấp chuỗi chuyển động `car`, `bus`. |
| **`hf_truck_movement`** | HuggingFace: [`LibreYOLO/truck-movement`](https://huggingface.co/datasets/LibreYOLO/truck-movement) | `cc-by-4.0` | **1.000** (`11.90%`) | CCTV cổng cảng & bãi xe đầu kéo; nguồn chủ lực cho `container_trailer` và `truck` chuẩn 1 box. |
| **`hf_road_traffic`** | HuggingFace: [`LibreYOLO/road-traffic`](https://huggingface.co/datasets/LibreYOLO/road-traffic) | `cc-by-4.0` | **814** (`9.69%`) | Giao thông đô thị đa lớp góc mặt đường; bổ sung mẫu `motorbike`, `bicycle`, `car`, `bus`, `truck` tại giao lộ. |
| **`hf_trucks_yolov8`** | HuggingFace: [`beethogedeon/Trucks-Detection-Yolov8`](https://huggingface.co/datasets/beethogedeon/Trucks-Detection-Yolov8) | `cc-by-4.0` | **707** (`8.42%`) | Góc nhìn đường phố & cao tốc; tăng mật độ xe tải đơn thân (`truck`) để giảm nhầm với `bus`/`container_trailer`. |
| **`visdrone`** | HuggingFace: [`Voxel51/VisDrone2019-DET`](https://huggingface.co/datasets/Voxel51/VisDrone2019-DET) | `cc-by-sa-3.0` | **700** (`8.33%`) | Góc drone/trên cao (~29 chuỗi); bổ sung xe 2 bánh mật độ dày nhưng bị khóa cứng `<= 15.0%` tránh lệch miền. |
| **`hf_highway_tr`** | HuggingFace: [`kenantabak/evren-highway-bus-truck-4class-detection-tr`](https://huggingface.co/datasets/kenantabak/evren-highway-bus-truck-4class-detection-tr) | `cc-by-4.0` | **377** (`4.49%`) | CCTV cao tốc & làn thu phí ngày/đêm; tăng khả năng tổng quát hóa bối cảnh làn xe thu phí. |

### 3.2. Tiến hóa quy mô & Kiểm soát chất lượng qua 3 pha

| Giai đoạn | Tổng ảnh thật (`Train / Val / Test`) | Tổng Box VN-6 | Tỷ lệ VisDrone (Trần 15%) | Số nguồn | Rò rỉ dữ liệu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pha 1 (`v1.1.0`)** | 3.442 *(2.354 / 566 / 522)* | 41.211 | 11.94% | 5 nguồn | 0 nhóm / 0 hash |
| **Pha 2 (`v1.2.0`)** | 5.398 *(3.763 / 820 / 815)* | 63.979 | 12.97% | 6 nguồn | 0 nhóm / 0 hash |
| **Pha 3 (`v1.3.0`)** | **8.401** *(5.881 / 1.260 / 1.260)* | **80.406** *(9.57/ảnh)* | **8.33%** *(700 ảnh)* | **7 nguồn** | **0 nhóm / 0 hash** *(3.160 nhóm)* |

* **Phân bố 6 lớp Pha 3 (80.406 box):** `car` **38.243** (`27.917/4.809/5.517`) | `bus` **20.094** (`12.201/3.668/4.225`) | `motorbike` **10.731** (`7.357/1.845/1.529`) | `truck` **5.490** (`4.174/674/642`) | `container_trailer` **3.278** (`2.239/513/526`) | `bicycle` **2.570** (`1.753/331/486`).
* **Phân bố 5 kịch bản (8.401 ảnh):** `rain_reflection` **2.757** | `day_clear` **2.507** | `peak_congestion` **1.703** | `night_glare` **1.177** | `high_speed` **257**.
* **Tập kiểm thử chuẩn `GOLDEN_REAL` (Tier-A):** **180 ảnh thật / 3.878 nhãn**, chia đều 5 kịch bản (36 ảnh/nhóm), đồng thuận nhãn **Cohen's Kappa `0.94`**, **0** ảnh trùng với Train/Val.

### 3.3. Đánh giá trung thực chất lượng dữ liệu so với thực tế trạm thu phí Việt Nam (`reality_gap`)

| Khía cạnh đánh giá | Thực tế đo được trên `GOLDEN_REAL` & Tập dữ liệu Pha 3 | Nguyên nhân & Cách xử lý ở Pha 4 |
| :--- | :--- | :--- |
| **Điểm mạnh đã đạt** | - **`container_trailer` đạt AP@50 `92.5%-99.8%`** (`RT-DETRv2 99.79%`, `YOLO26 99.60%`, `RF-DETR 95.29%`, `D-FINE 92.51%`).<br>- **`bus` đạt `60.2%-71.8%`**, **`car` đạt `48.3%-68.5%`** nhờ `38.243` box ô tô và `20.094` box xe buýt.<br>- Hạ VisDrone từ `12.97% -> 8.33%` giúp mAP@50 TB 4 mô hình tăng **+14.75%** (`0.4119 -> 0.4727`). | Bộ dữ liệu đa góc nhìn (cổng cảng + cầu vượt CCTV + đường phố châu Á) đã giúp các lớp xe lớn sẵn sàng nhận diện tốt ngay trước khi nối camera trạm. |
| **Khoảng trống thực tế VN (`Reality Gap`)** | - **`motorbike` mới đạt `11.4%-26.1%` AP@50** (`D-FINE 11.42%`, `YOLO26 18.02%`, `RF-DETR 21.94%`, `RT-DETRv2 26.07%`).<br>- **`bicycle` mới đạt `4.7%-11.0%` AP@50** (`D-FINE 4.72%`, `YOLO26 6.19%`, `RF-DETR 8.42%`, `RT-DETRv2 11.00%`).<br>- **`AP_small` trên `GOLDEN_REAL` chỉ đạt `16.48%-24.14%`**. | 1) Mất cân bằng lớp (`car/bus` áp đảo `bicycle 2.570` & `motorbike 10.731`).<br>2) 7 nguồn công khai **chưa có ảnh cổng thu phí ETC Việt Nam thực tế** (góc lắp cố định, đàn xe máy trộn làn, chói đèn pha đêm tại barie).<br>3) Huấn luyện Pha 3 khóa ở `640x640` làm mờ vật thể nhỏ ở xa. |
| **Lộ trình lấp đầy ở Pha 4** | Sau khi nhận 1 luồng RTSP/video thực tế tại trạm của công ty, trích xuất và gán nhãn **500-2.000 frame CCTV bản địa** (đủ ca ngày, đêm chói đèn barie và mưa). | Fine-tune bổ sung bằng `recipe_b_small_obj_vn_dense` (độ phân giải **`768px`**, hỗ trợ `high_res_max=960`, `mosaic 1.0`, `vn_night_rain_dense`) để kéo mạnh `motorbike`, `bicycle` và `truck`. |

---

## 4. Kết quả thực nghiệm & Lộ trình đã hoàn thành (`v1.0.0 -> v1.3.0`)

### 4.1. Lộ trình bàn giao các phiên bản

| Phiên bản | Ngày / Commit | Nội dung bàn giao chính | Trạng thái |
| :--- | :--- | :--- | :---: |
| **`v1.0.0`** | 07/12/2026 / `fa5a3b4` | Hoàn thiện 9/9 bước lõi Full-Stack: chuẩn VN-6, Two-Gate ByteTrack, khung train 4 mô hình, FastAPI + SQLite WAL, React UI, bảo mật 7 lớp. | **Đã xong** |
| **`v1.1.0`** | 08/12/2026 / `05d2965` | **Pha 1:** Tập dữ liệu thật `3.442` ảnh (`41.211` box, 5 nguồn), tập chuẩn `GOLDEN_REAL` 180 ảnh, mAP@50 TB `42.06%`. | **Đã xong** |
| **`v1.2.0`** | 08/12/2026 / `c87b4cc` | **Pha 2:** Mở rộng `5.398` ảnh (`63.979` box), Live VN-6 Demo, RBAC QA load test, Docker Compose & Kaggle (`nguydny`: 1 dataset + 8 kernels). | **Đã xong** |
| **`v1.3.0`** | 12/12/2026 / `3067e56` | **Pha 3:** Mở rộng `8.401` ảnh (`80.406` box), mAP@50 TB `47.27%` (+14.75% vs P2), RT-DETRv2 `52.78%`, giao diện sáng tối giản & **Video-2 HUD**. | **Đã xong** |
| **`Pha 4`** | Dự kiến (Tiếp theo) | **Camera Giám Sát Realtime:** Kết nối RTSP/Webcam auto-reconnect, Evidence Snapshot, cảnh báo Toast/Telegram, suy luận biên ONNX/OpenVINO + fine-tune 500-2.000 frame trạm. | **Tiếp theo** |

### 4.2. Đối chiếu độ chính xác 4 mô hình (`GOLDEN_REAL` 180 ảnh - Pha 2 vs Pha 3)

| Mô hình (640px) | Pha 2 -> Pha 3 mAP@50 | mAP@50:95 | Val F1 / Macro-F1 | AP@50: Xe tải / Xe máy / Container | Bản quyền | Vai trò khuyến nghị |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **RT-DETRv2** | 47.19% -> **52.78%** (`+5.58 pp` / `+11.83%`) | **37.15%** | **71.42%** / **60.72%** | **39.54%** / **26.07%** / **99.79%** | **Apache-2.0** | **#1 Chính xác (GPU)** |
| **RF-DETR** | 41.72% -> **48.29%** (`+6.57 pp` / `+15.75%`) | 33.18% | 69.51% / 57.74% | 35.36% / 21.94% / 95.29% | **Apache-2.0** | **#1 Production GPU (`65.24/100`)** |
| **D-FINE** | 35.92% -> **41.23%** (`+5.30 pp` / `+14.77%`) | 28.34% | 62.17% / 50.72% | 30.21% / 11.42% / 92.51% | **Apache-2.0** | **#1 CPU biên ($0 phí)** |
| **YOLO26** | 39.94% -> **46.78%** (`+6.84 pp` / `+17.12%`) | 32.65% | 69.17% / 59.19% | 35.09% / 18.02% / 99.60% | **AGPL-3.0** | **Mốc tốc độ (Cần mua License)** |

### 4.3. Hiệu năng phần cứng thật & Bảng điểm triển khai thương mại (Thang 100)

| Mô hình | GPU RTX 5060 (FPS / P95 / VRAM) | CPU ONNX -> OpenVINO | Kích thước ONNX / Tham số | Đếm & Bám vết (Tier-B/C) | Điểm thương mại (/100) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RT-DETRv2** | 8.38 FPS / 149.59 ms / 184.2 MB | 2.97 -> 4.28 FPS | 76.94 MB / 20.08M | 100% đếm / 0 IDSW | **64.02** *(Hạng #4, 15/15 bản quyền)* |
| **RF-DETR** | **12.96 FPS** / 104.35 ms / 248.3 MB | 1.84 -> 2.48 FPS | 104.17 MB / 30.56M | 100% đếm / 0 IDSW | **65.24** *(Hạng #2 tổng, #1 GPU Apache-2.0)* |
| **D-FINE** | 7.00 FPS / 177.20 ms / 69.3 MB | 18.01 -> **26.22 FPS** | **14.65 MB** / 3.72M | 100% đếm / 0 IDSW | **64.78** *(Hạng #3 tổng, #1 CPU Apache-2.0)* |
| **YOLO26** | **44.26 FPS** / 41.67 ms / 34.1 MB | 33.68 -> **68.38 FPS** | **9.36 MB** / 2.54M | 100% đếm / 0 IDSW | **70.90** *(Hạng #1 tốc độ, 0/15 bản quyền)* |

> **Bám vết & đếm trạm (cả 4 mô hình):** Tier-C đạt **`100.0%`** (`MAE 0.0`, `WAPE 0.0`); Tier-B đạt **`MOTA 90.0%`**, **`IDF1 94.74%`**, **`HOTA 90.0%`**, **`0` ID switches**.

#### Độ ổn định theo 5 kịch bản thời tiết & mật độ (`GOLDEN_REAL` F1 tại `conf = 0.25`)

| Mô hình | Ngày nắng (`day_clear`) | Cao tốc (`high_speed`) | Đêm chói (`night_glare`) | Mưa phản quang (`rain_reflection`) | Giờ cao điểm (`peak_congestion`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RT-DETRv2** | 41.58% | 76.35% | 51.02% | 45.67% | 41.05% |
| **RF-DETR** *(Apache-2.0 #1 cảnh khó)* | **57.27%** | **77.74%** | **67.71%** | **66.77%** | **51.11%** |
| **D-FINE** | 31.91% | 61.84% | 46.05% | 35.55% | 31.03% |
| **YOLO26** *(Mốc AGPL-3.0)* | 60.48% | 83.14% | 69.12% | 66.79% | 50.28% |

### 4.4. Khuyến nghị thương mại ($0 bản quyền) & Biểu đồ thực nghiệm Pha 3

* **Trạm có GPU / máy chủ trung tâm:** Chọn **RF-DETR** (`65.24/100`, `12.96 FPS` GPU, dẫn đầu Apache-2.0 ở đêm chói `67.71%` & mưa `66.77%`) hoặc **RT-DETRv2** khi ưu tiên đỉnh chính xác tĩnh (`52.78%` mAP@50).
* **Trạm biên chạy CPU không GPU rời:** Chọn **D-FINE** (`26.22 FPS` qua OpenVINO, `14.65 MB` ONNX, `3.72M` tham số, `64.78/100`) để đạt realtime với chi phí phần cứng và bản quyền $0.
* **Không dùng YOLO26 cho bản đóng gói thương mại:** `YOLO26` (`68.38 FPS` CPU / `44.26 FPS` GPU) chịu giấy phép **AGPL-3.0**, chỉ dùng làm mốc đối chứng tốc độ trừ khi công ty mua giấy phép Ultralytics.

| Biểu đồ / Bảng tính Pha 3 (`12/12/2026`) | Đường dẫn mở nhanh | Điểm nhấn chính |
| :--- | :--- | :--- |
| **Hình 1: Đường biên Pareto** | [`step6_01_pareto_map_vs_fps.png`](../reports/figures/step6_01_pareto_map_vs_fps.png) | Chính xác (`mAP@50`) vs Tốc độ GPU RTX 5060 & CPU OpenVINO của 4 mô hình. |
| **Hình 2: AP@50 & Nhầm lẫn VN-6** | [`step6_03_per_class_ap_and_confusion.png`](../reports/figures/step6_03_per_class_ap_and_confusion.png) | `container_trailer` `92.5%-99.8%`, `bus` `60.2%-71.8%`, `car` `48.3%-68.5%`; định hướng Pha 4 cho xe 2 bánh. |
| **Hình 3: Hiệu năng GPU / CPU Edge** | [`step6_05_cpu_gpu_latency_breakdown.png`](../reports/figures/step6_05_cpu_gpu_latency_breakdown.png) | OpenVINO tăng tốc `1.35x-2.03x` so với ONNX Runtime; D-FINE chỉ `14.65 MB`. |
| **Hình 4: Bảng điểm thương mại** | [`step6_06_commercial_decision_scorecard.png`](../reports/figures/step6_06_commercial_decision_scorecard.png) | Trọng số 4 tiêu chí: Chính xác (35%), Đếm (25%), Tốc độ (25%), Bản quyền (15%). |
| **Bảng tính Excel 7 sheet** | [`vn_toll_4model_benchmark_report.xlsx`](../reports/exports/vn_toll_4model_benchmark_report.xlsx) | Toàn bộ bảng số liệu benchmark Pha 3 chi tiết của 4 mô hình. |

---

## 5. Kiểm chứng phần mềm, Bảo mật 7 lớp & Chịu tải

| Hạng mục kiểm chứng | Phạm vi & Cơ chế đã kiểm tra | Kết quả đo đạc (`12/12/2026`) |
| :--- | :--- | :--- |
| **Kiểm thử tự động & Build** | Toàn bộ suite `pytest` toàn luồng, kiểm tra lint `ruff` và build đóng gói giao diện React production (`frontend/dist`). | **`54/54` pytest PASS** (`0` failed), **`0` lỗi ruff**, **`npm build` PASS** (`07:59:24`). |
| **Kiểm toán bảo mật 7 lớp** | RBAC 3 vai trò, mã hóa Fernet `stream_uri`, chặn SSRF 2 lớp, allowlist đường dẫn, giới hạn upload 250 MB, Rate Limiter/CSP, Privacy Blur & quét lỗ hổng phụ thuộc. | **Security Audit PASS**, **`0` CVE** (`pip-audit` quét **226** gói Python + `npm audit` sạch), **`0` secrets / `0` sinks**. |
| **Kiểm thử chịu tải đồng thời** | Giả lập **12 luồng** (`4` writer + `8` reader) ghi **240** sự kiện, **80** yêu cầu API đồng thời, **8** lượt cố tình ghi trùng khóa chống lặp. | **`0` lỗi**, bỏ qua đủ **8/8** lượt trùng, **`P50 90.98 ms` / `P95 473.79 ms` / `Max 592.04 ms`**, SQLite WAL đã xác minh. |

---

## 6. Hiện trạng, Đề xuất Pha 4 (Camera giám sát realtime) & Liên kết nhanh

### 6.1. Đề xuất triển khai Pha 4

| # | Hạng mục Pha 4 | Giá trị vận hành mang lại | Hướng triển khai kỹ thuật |
| :---: | :--- | :--- | :--- |
| **1** | **Kết nối RTSP / Webcam tự phục hồi** | Đọc luồng camera trạm 24/7, tự kết nối lại (`auto-reconnect`) khi mất mạng hoặc camera khởi động lại. | Watchdog giám sát nền + giới hạn bộ đệm chống tràn RAM. |
| **2** | **Fine-tune dữ liệu trạm thật (500-2.000 frame)** | Lấp khoảng trống thực tế của `motorbike`, `bicycle`, `truck` tại đúng góc camera trạm và ban đêm/mưa. | Gán nhãn 500-2.000 frame trạm + `recipe_b_small_obj_vn_dense` (`768px`, tối đa `960px`). |
| **3** | **Evidence Snapshot & Cảnh báo tức thời** | Lưu ảnh bằng chứng khi qua cổng kèm làn/loại xe/timestamp; cảnh báo Toast/Telegram khi ùn tắc hoặc mất tín hiệu. | Snapshot gắn ID sự kiện CSDL + push UI Toast / Telegram Bot / Webhook. |
| **4** | **Chạy biên trực tiếp ONNX / OpenVINO** | Đưa suy luận nhẹ (**D-FINE `26.22 FPS` CPU**) lên máy trạm không GPU rời, giảm chi phí triển khai. | Nạp sẵn 4 file `.onnx` đã kiểm định tại `weights/onnx_exports/`. |

### 6.2. Hai đầu mục xin ý kiến Chú để bắt đầu Pha 4

1. **Chọn 01 nguồn camera/video thực tế tại trạm mục tiêu:** Chú cho phép chọn 1 đường link RTSP hoặc video quay trực tiếp tại 1 trạm cụ thể của công ty để cấu hình vùng đếm mẫu và trích xuất 500-2.000 frame fine-tune.
2. **Chốt kênh nhận thông báo & quy tắc cảnh báo:** Chú ưu tiên nhận cảnh báo ùn tắc, xe quá khổ/container hoặc mất tín hiệu camera qua **Telegram nội bộ**, **Webhook hệ thống công ty**, hay **Dashboard Toast** trước?

### 6.3. Liên kết tra cứu nhanh

| Tài nguyên dự án | Liên kết / Đường dẫn | Ghi chú |
| :--- | :--- | :--- |
| **Mã nguồn GitHub** | [github.com/dzyuu1612/vn-toll-vehicle-counting](https://github.com/dzyuu1612/vn-toll-vehicle-counting) | Đủ mã nguồn & lịch sử `v1.0.0 -> v1.3.0` (`3067e56`) |
| **Trang quản trị Notion** | [Notion Project Home](https://app.notion.com/p/42fbaf6454cb8133a450e788cb812d6b) | Nhật ký tiến độ & kế hoạch các pha |
| **Tài nguyên Kaggle** | [kaggle.com/nguydny](https://www.kaggle.com/nguydny) (`nguydny`) | Đã đồng bộ `1 dataset + 8 kernels` GPU đám mây |
| **Báo cáo Word / Web-PDF** | [`Bao_Cao_Tien_Do_VN_Traffic_v1.3.0.docx`](../reports/exports/Bao_Cao_Tien_Do_VN_Traffic_v1.3.0.docx) / [`Bao_Cao_Tien_Do_VN_Traffic_v1.3.0.html`](../reports/exports/Bao_Cao_Tien_Do_VN_Traffic_v1.3.0.html) | Bản trình bày in/gửi & bản web `Ctrl+P` |

### 6.4. Xác thực nguồn số liệu

* **100% đối chiếu tự động từ kho lưu trữ:** Số liệu trong báo cáo được trích xuất trực tiếp từ `_progress_report_facts_v1.3.0.json`, `split_manifest.json`, `step6_benchmark_results.json`, `step9_security_audit_report.json`, `step9_qa_load_report.json` và lịch sử git `v1.0.0 -> v1.3.0` (`3067e56`).
* **Trạng thái kho lưu trữ:** `54/54` pytest PASS, `0` lỗi ruff, `0` CVE, `4/4` trọng số ONNX sẵn sàng tại `weights/onnx_exports/`.

> **Trân trọng báo cáo,**  
> **nguyndy** - Ngày 12/12/2026 (`vn-toll-vehicle-counting` | `v1.3.0`)
