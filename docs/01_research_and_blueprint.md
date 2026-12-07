# Tài Liệu Nghiên Cứu & Kiến Trúc Hệ Thống (Step 1 Blueprint)

**Dự án:** Hệ thống AI Nhận diện, Theo dõi & Đếm Lưu lượng Phương tiện Giao thông Việt Nam qua Camera  
**Phiên bản:** v1.0 (Step 1 — Research, Architecture Blueprint & Adversarial Audit)  
**Đối tượng đọc:** Kỹ sư AI/Backend mới tham gia dự án & Hội đồng Review kỹ thuật doanh nghiệp  

---

## Mục Lục

1. [Phân tích bài toán & Thách thức giao thông Việt Nam](#1-phân-tích-bài-toán--thách-thức-giao-thông-việt-nam)
2. [So sánh chuyên sâu 4 Mô hình Detection, Tracker & Bản quyền Thương mại](#2-so-sánh-chuyên-sâu-4-mô-hình-detection-tracker--bản-quyền-thương-mại)
3. [Bộ phân loại phương tiện (Taxonomy), Dữ liệu công khai & Giao thức Golden Ground-Truth 3 Tầng](#3-bộ-phân-loại-phương-tiện-taxonomy-dữ-liệu-công-khai--giao-thức-golden-ground-truth-3-tầng)
4. [Hệ thống Chỉ số Đánh giá Toàn diện (Metrics Suite & Reporting)](#4-hệ-thống-chỉ-số-đánh-giá-toàn-diện-metrics-suite--reporting)
5. [Kiến trúc Hệ thống, Engine Đếm Two-Gate, Database & Zero Training-Serving Skew](#5-kiến-trúc-hệ-thống-engine-đếm-two-gate-database--zero-training-serving-skew)
6. [Tổng hợp Phản biện Đa Tác tử (Multi-Agent Adversarial Review Summary)](#6-tổng-hợp-phản-biện-đa-tác-tử-multi-agent-adversarial-review-summary)
7. [Kế hoạch Triển khai 9 Bước, Review Gates & Checklist Bảo mật/QA](#7-kế-hoạch-triển-khai-9-bước-review-gates--checklist-bảo-mậtqa)

---

## 1. Phân tích bài toán & Thách thức giao thông Việt Nam

Đếm phương tiện tại các nút giao thông, quốc lộ và trạm thu phí ở Việt Nam khó hơn nhiều so với bài toán giao thông phương Tây (như UA-DETRAC hay KITTI) vì 6 đặc thù sau:

1. **Mật độ xe máy cực cao & che khuất lẫn nhau (Dense Motorbike Occlusion):**
   - Tại các đô thị lớn (TP.HCM, Hà Nội), xe máy chiếm >70–80% lưu lượng, di chuyển san sát thành cụm lớn.
   - Khi nhiều xe máy đi sát nhau, các detector phụ thuộc **NMS (Non-Maximum Suppression)** truyền thống dễ xóa nhầm box nhỏ nằm gần box lớn, gây tụt Recall nghiêm trọng.
   - *Giải pháp kiến trúc:* Ưu tiên các kiến trúc **NMS-free** (`RF-DETR`, `D-FINE`, `RT-DETRv2`, `YOLO26`) kết hợp tập huấn luyện chứa cảnh đông đúc thực tế tại Việt Nam.

2. **Góc quay CCTV xiên, đặt cao & biến dạng phối cảnh (Oblique CCTV Perspective):**
   - Camera giao thông thường lắp ở độ cao 6–12m với góc nghiêng chéo để bao quát nhiều làn.
   - Xe ở xa có kích thước rất nhỏ (20×20 px), còn xe gần chiếm lớn khung hình; xe lớn (bus/container) che khuất hoàn toàn xe máy phía sau trong vài frame.
   - *Giải pháp kiến trúc:* Tracker `ByteTrack` dùng ngưỡng match 2 vòng (High-conf + Low-conf) để giữ quỹ đạo khi box tạm mờ hoặc bị che khuất một phần, đồng thời đặt vùng đếm (Virtual Loop) tại khu vực camera nhìn rõ nhất và ít perspective distortion nhất.

3. **Xe Container bị tách thành 2 Bounding Box (Split Tractor-Trailer Problem):**
   - Các mô hình train trên COCO thường nhận diện phần đầu kéo (tractor) là `truck` và phần thùng rơ-moóc (trailer) tách rời hoặc bị sót. Nếu đếm ngây thơ, 1 xe container đi qua bị đếm thành 2 xe `truck` hoặc 1 `truck` + 1 `container_trailer`.
   - *Giải pháp kiến trúc:* Chuẩn hóa nhãn `container_trailer` bao trọn cả đầu kéo + rơ-moóc khi nối liền, **cộng thêm tầng hậu xử lý `Container-Trailer Merge Rule`** dựa trên IoU/khoảng cách hình học và độ đồng pha vector vận tốc.

4. **Ánh sáng khắc nghiệt ban đêm, chói đèn pha & mưa (Glare, Night & Rain):**
   - Ban đêm, đèn pha xe tải/ô tô gây lóa (blooming/flare) làm mất chi tiết thân xe máy bên cạnh; trời mưa gây mờ ống kính và phản chiếu mặt đường ướt.
   - *Giải pháp kiến trúc:* Bổ sung dữ liệu ban đêm/mưa vào cả tập train và **Golden GT Tier A/B/C** để đánh giá riêng điều kiện ánh sáng yếu; áp dụng photometric augmentation (brightness/contrast/blur/rain-streak) có kiểm soát.

5. **Dừng kẹt xe hoặc nhích từng chút ngay tại vạch đếm (Stop-and-Go Jitter at Virtual Line):**
   - Nếu chỉ dùng 1 đường thẳng (single virtual line), xe dừng đèn đỏ hoặc kẹt xe ngay trên vạch sẽ có tâm bounding box rung nhẹ qua lại liên tục → bị đếm lặp 2–5 lần cho cùng một xe.
   - *Giải pháp kiến trúc:* Thay 1 line bằng **Two-Gate Virtual Loop State Machine** (phải đi qua Gate A rồi mới tới Gate B mới ghi nhận 1 lượt đếm, có hysteresis và trạng thái `ENTERED_A -> CROSSED` / `ENTERED_B -> CROSSED`).

6. **Lật nhãn (Class Flickering) khi xe tiến gần camera:**
   - Khi xe mới vào khung hình từ xa, model đoán là `car`, đến gần hơn đoán đúng là `truck` hoặc `bus`. Nếu gán nhãn tại thời điểm qua line chỉ dựa vào frame đơn lẻ, dữ liệu thống kê thu phí/lưu lượng sẽ sai lệch.
   - *Giải pháp kiến trúc:* **Causal Online Class Smoothing** (chỉ dùng dữ liệu quá khứ, không nhìn tương lai) + **Class Lock** tại Gate 1 hoặc tại thời điểm chốt đếm.

---

## 2. So sánh chuyên sâu 4 Mô hình Detection, Tracker & Bản quyền Thương mại

### 2.1. Bảng so sánh 4 Mô hình Benchmark Lineup

Tất cả 4 mô hình đều hỗ trợ suy luận **NMS-free (End-to-End)** — loại bỏ bước hậu xử lý NMS nhạy ngưỡng IoU khi xe máy chen chúc.

| Tiêu chí | 1. **RF-DETR** (`Nano` / `Small`) | 2. **D-FINE** (`Nano` / `Small`) | 3. **RT-DETRv2** (`R18vd` / `R34vd`) | 4. **YOLO26** (`yolo26n` / `yolo26s`) |
|---|---|---|---|---|
| **GitHub Repo chính thức** | [`roboflow/rf-detr`](https://github.com/roboflow/rf-detr) | [`Peterande/D-FINE`](https://github.com/Peterande/D-FINE) | [`lyuwenyu/RT-DETR`](https://github.com/lyuwenyu/RT-DETR) | [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics) |
| **Cách tích hợp khuyến nghị** | Package `rfdetr` | HuggingFace `transformers` (`DFineForObjectDetection`) | HuggingFace `transformers` (`RTDetrV2ForObjectDetection`) | Package `ultralytics` |
| **Giấy phép (License)** | **Apache-2.0** | **Apache-2.0** | **Apache-2.0** | **AGPL-3.0** (hoặc Ultralytics Commercial) |
| **Dùng thương mại đóng (Closed-Source)** | ✅ **Miễn phí, an toàn pháp lý** | ✅ **Miễn phí, an toàn pháp lý** | ✅ **Miễn phí, an toàn pháp lý** | ⚠️ **Rủi ro AGPL-3.0** nếu không mua license thương mại |
| **Xương sống (Backbone / Kiến trúc)** | DINOv2 ViT + Deformable DETR | HGNetv2 + Fine-Grained Distribution Refinement (FDR) | ResNet-18vd / 34vd + Hybrid Encoder + DETR Decoder | CNN/CSP + Native NMS-free End-to-End (bỏ DFL) |
| **Tham chiếu COCO mAP@50:95 (Official)** | Nhóm dẫn đầu phân khúc Nano/Small (~48–53% tùy variant & resolution) | Cao vượt trội trong dòng Hybrid DETR nhẹ (~43–49%) | Mức Baseline công nghiệp ổn định (~46–49% với R18/R34) | Cao & tối ưu edge (~40–47% cho `n`/`s`, +43% tốc độ CPU ONNX vs YOLO11n) |
| **Độ phù hợp GPU (`RTX 5060` / TensorRT)** | ⭐⭐⭐ **Rất mạnh** (Accuracy leader trên GPU) | ⭐⭐⭐ **Rất mạnh** (FP16 TensorRT nhanh, hội tụ tốt) | ⭐⭐⭐ **Rất mạnh** (Hệ sinh thái ONNX/TRT chín muồi) | ⭐⭐⭐ **Cực nhanh** (Latency thấp nhất) |
| **Độ phù hợp CPU (`i7-14650HX` ONNX/OpenVINO)** | ⭐ Trung bình (ViT nặng hơn trên CPU thuần) | ⭐⭐ Khá tốt với bản `Nano` | ⭐⭐ Tốt với `R18vd` + OpenVINO INT8/FP16 | ⭐⭐⭐ **Tốt nhất** trên CPU do không dùng Attention nặng & bỏ DFL |
| **Vai trò trong Benchmark** | **Accuracy Champion Candidate (Apache-2.0)** | **Balanced Lightweight Candidate (Apache-2.0)** | **Industrial Baseline (Apache-2.0)** | **Speed Reference Benchmark (AGPL-3.0)** |

> **Lưu ý về tính trung thực số liệu:** Mọi thông số chính xác (mAP@50, mAP@50-95, Latency ms `batch=1`, FPS, VRAM, RAM, Model MB) trên dữ liệu Việt Nam và phần cứng thực tế (`RTX 5060 Laptop 8GB` + `i7-14650HX`) sẽ được đo đạc thực nghiệm ở **Step 6**, không ước đoán thay cho kết quả chạy thật.

### 2.2. Phân tích Tracker & Các thư viện mã nguồn mở liên quan

| Thành phần | Repo / Công cụ | License | Lý do lựa chọn |
|---|---|---|---|
| **Multi-Object Tracker** | [`roboflow/supervision`](https://github.com/roboflow/supervision) (`sv.ByteTrack`) | **MIT** | Chuẩn công nghiệp, nhẹ, không cần model ReID nặng (tránh bottleneck CPU/VRAM), giữ track qua che khuất ngắn bằng Kalman Filter + 2-stage association. |
| **Pre-labeling Tool** | [`CVHub520/X-AnyLabeling`](https://github.com/CVHub520/X-AnyLabeling) | **GPL-3.0** (chỉ dùng làm công cụ gắn nhãn offline) | Hỗ trợ chạy pre-label nhanh (SAM2 / model local) giúp giảm 70% thời gian vẽ tay; chỉ dùng ở bước chuẩn bị dữ liệu nội bộ, không link vào runtime sản phẩm. |
| **Annotation QC Tool** | [`cvat-ai/cvat`](https://github.com/cvat-ai/cvat) | **MIT** | Chuẩn review nhãn video/frame theo từng track ID, hỗ trợ xuất định dạng COCO & MOTChallenge cho Tier A & Tier B. |
| **Evaluation Suite** | `pycocotools` / `torchmetrics` + `TrackEval` (MIT) | **BSD / Apache-2.0 / MIT** | Tính chuẩn xác COCO mAP (Detection) và HOTA / IDF1 / MOTA / IDSW (Tracking). |

### 2.3. Kết luận Pháp lý Thương mại (Commercial Licensing Gate)

Vì đây là bài toán cho doanh nghiệp (**Company Assignment**):
- Nếu doanh nghiệp triển khai hệ thống đóng mã nguồn (proprietary / SaaS / on-premise cho khách hàng), **KHÔNG mặc định chọn YOLO26** nếu chưa có ngân sách mua **Ultralytics Enterprise/Commercial License**.
- **Ba ứng viên Apache-2.0 (`RF-DETR`, `D-FINE`, `RT-DETRv2`)** hoàn toàn miễn phí sử dụng thương mại. `YOLO26` được giữ trong benchmark với vai trò **mốc tham chiếu tốc độ/độ chính xác (Speed Reference)** để báo cáo minh bạch cho doanh nghiệp bài toán đánh đổi (Trade-off): *nếu chọn Apache-2.0 thì chênh lệch bao nhiêu FPS/mAP so với YOLO26 thương mại?*

---

## 3. Bộ phân loại phương tiện (Taxonomy), Dữ liệu công khai & Giao thức Golden Ground-Truth 3 Tầng

### 3.1. Vietnamese Vehicle Taxonomy (6 Core Classes + Quy tắc Tricycle)

Hệ thống chuẩn hóa toàn bộ dữ liệu về **6 lớp cốt lõi (Unified Taxonomy IDs `0..5`)**:

| ID | Tên Class chuẩn | Mô tả & Quy chuẩn gán nhãn Việt Nam |
|---|---|---|
| `0` | `motorbike` | Xe mô tô, xe gắn máy 2 bánh, xe tay ga, xe máy điện. |
| `1` | `bicycle` | Xe đạp thường, xe đạp điện (có bàn đạp rõ ràng, khung mảnh). |
| `2` | `car` | Ô tô con 4–9 chỗ (sedan, hatchback, SUV, MPV, bán tải/pickup, van nhỏ chở người). |
| `3` | `bus` | Xe buýt đô thị, xe khách 16–45 chỗ, xe giường nằm. |
| `4` | `truck` | Xe tải nhẹ, tải trung, tải ben, xe bồn, xe đông lạnh thân liền (không kéo sơ-mi rơ-moóc). |
| `5` | `container_trailer` | Xe đầu kéo kéo theo sơ-mi rơ-moóc / thùng container (khi tách rời chỉ có đầu kéo không thùng → xếp vào `truck`, hoặc gộp theo quy tắc hình học ở Stage Counting). |

**Chính sách xử lý `tricycle` (Xe ba gác / Xe lam / Xe lôi):**
- Trong tập dữ liệu công khai và thực tế Việt Nam, số lượng `tricycle` xuất hiện không đều và dễ gây mất cân bằng lớp nghiêm trọng nếu tách thành class thứ 7.
- **Quyết định kỹ thuật:**
  - Nếu bài toán trạm thu phí không có mức phí riêng cho xe ba gác → gộp `tricycle` về `motorbike` (hoặc tạo sub-tag `attributes.is_tricycle=true` trong file annotation gốc để linh hoạt chuyển đổi khi cần, nhưng **model train thống nhất 6 class** ở Phase 1).
  - Các phương tiện ngoài 6 nhóm (xe cứu hỏa đặc chủng, máy xúc công trình...) không nằm trong scope đếm chuẩn sẽ bị bỏ qua hoặc map rõ trong config `configs/taxonomy.yaml` để tránh làm nhiễu loss.

### 3.2. Nguồn Dữ liệu Công khai (Public Datasets Strategy)

Sử dụng kết hợp dữ liệu Việt Nam đặc thù + dữ liệu quốc tế để model vừa học chuẩn hình thái Việt Nam vừa chống overfit góc quay:

1. **AI City Challenge (TP.HCM / Việt Nam clips):** Nhiều góc CCTV giao thông đô thị thực tế tại Việt Nam với mật độ xe máy dày.
2. **UIT-VinaDeveS22 (ĐH CNTT TP.HCM):** Bộ dữ liệu phương tiện giao thông Việt Nam đa điều kiện.
3. **Roboflow Universe VN Vehicle Datasets (chọn lọc & lọc trùng):** Các bộ ảnh đường phố VN (cần audit kỹ nhãn trước khi gộp vì chất lượng cộng đồng không đồng đều).
4. **MIO-TCD Localization:** Rất mạnh cho phân biệt `car` / `pickup` / `truck` / `bus` / `articulated_truck` (lưu ý map `articulated_truck` → `container_trailer` có kiểm tra).
5. **UA-DETRAC:** Camera góc cao CCTV chuẩn (chủ yếu ô tô/bus/truck — giúp học góc nhìn trên cao).
6. **VisDrone (Capped Sampling):** Chỉ lấy mẫu có chọn lọc (cap tối đa ~10–15% tổng tập train) cho xe nhỏ/góc cao; **không lấy toàn bộ** vì VisDrone là góc drone thẳng đứng khác với góc CCTV trạm thu phí/ngã tư.

> ⚠️ **Quy tắc chống rò rỉ dữ liệu (Zero Data Leakage):** Chia Train / Val / Test **strictly theo `camera_id` / `video_clip_id`**, tuyệt đối **không** chia ngẫu nhiên theo từng frame (random frame split) vì các frame cách nhau 0.1 giây gần như giống hệt nhau sẽ làm phồng giả chỉ số mAP lên >95% nhưng thất bại ngoài thực tế.

### 3.3. Giao thức Golden Ground-Truth 3 Tầng (3-Tier Golden GT Protocol)

Để benchmark vừa chính xác về **Detection**, vừa đo được **Tracking**, vừa phản ánh đúng **Counting Accuracy** thực tế mà không tốn công gắn nhãn toàn bộ hàng chục giờ video, dự án áp dụng giao thức **3-Tier Golden GT**:

| Tầng (Tier) | Mục đích đánh giá | Quy cách dữ liệu & Tần suất frame | Công cụ & Quy trình tạo nhãn |
|---|---|---|---|
| **Tier A: Sparse Keyframe Detection GT** | Đo P, R, F1, mAP@50, mAP@50-95, Per-Class AP | Trích **1 frame mỗi 2–5 giây** (sparse sampling) từ đa dạng camera, khung giờ (ngày/đêm/mưa/kẹt xe). Mục tiêu: ~1,000–2,000 keyframes sạch. | **Blind Pre-labeling** bằng X-AnyLabeling (tuyệt đối **không** dùng chính model trong nhóm 4 benchmark để pre-label nhằm tránh confirmation bias), sau đó sửa tay & QC 100% trên CVAT. |
| **Tier B: Track-Burst MOT GT** | Đo MOTA, IDF1, HOTA, IDSW | Chọn **8–12 đoạn clip ngắn (10–15 giây/clip)** ở **Native FPS (25–30 FPS)** chứa các tình huống khó: che khuất xe máy, container đi qua, đổi làn, lật sáng. | Gắn nhãn **đầy đủ từng frame kèm `track_id` nhất quán** trên CVAT (dùng interpolation của CVAT + kiểm duyệt thủ công từng track). |
| **Tier C: Long-Clip Count GT** | Đo MAE, RMSE, WAPE, sMAPE, Counting Accuracy %, Directional Error | **4–6 clip dài (5–15 phút/clip)** bao phủ ngày, đêm, giờ cao điểm, mưa. | Chỉ gắn nhãn **sự kiện đi qua Virtual Loop (Entry/Exit timestamp, hướng đi, class chuẩn)** — có thể kiểm đếm thủ công kết hợp video slow-motion. Đo đúng mục tiêu kinh doanh cuối cùng! |

---

## 4. Hệ thống Chỉ số Đánh giá Toàn diện (Metrics Suite & Reporting)

Toàn bộ kết quả của 4 mô hình sẽ được ghi nhận tự động vào CSV/Excel (`reports/`) kèm biểu đồ trực quan từ Jupyter Notebooks.

### 4.1. Detection Metrics (trên Tier A)
- **Precision ($P$), Recall ($R$), F1-Score** (tại ngưỡng confidence tối ưu theo validation curve).
- **mAP@50** (tiêu chuẩn phát hiện đúng vị trí cơ bản) & **mAP@50-95** (đo độ khít của bounding box — rất quan trọng cho container và xe máy chen chúc).
- **Per-Class AP@50 & AP@50-95** cho từng lớp trong 6 lớp (`motorbike`, `bicycle`, `car`, `bus`, `truck`, `container_trailer`).
- **Confusion Matrix** chuẩn hóa (phát hiện nhầm lẫn `car` ↔ `truck`, `truck` ↔ `container_trailer`, `motorbike` ↔ `bicycle`).

### 4.2. Multi-Object Tracking Metrics (trên Tier B)
- **HOTA (Higher Order Tracking Accuracy):** Chỉ số cân bằng giữa độ chính xác phát hiện và độ bền liên kết quỹ đạo.
- **IDF1:** Đo tỷ lệ thời gian tracker giữ đúng một ID duy nhất cho cùng một xe (quan trọng nhất với bài toán đếm).
- **MOTA:** Tổng hợp lỗi miss, false positive và ID switch.
- **IDSW (ID Switches):** Số lần đổi ID — trực tiếp cảnh báo nguy cơ đếm trùng.

### 4.3. Counting Metrics (trên Tier C — Chỉ số Nghiệp vụ Cốt lõi)
Với mỗi clip dài $i$, gọi $y_i$ là số lượng Ground-Truth và $\hat{y}_i$ là số lượng hệ thống đếm được:
- **MAE (Mean Absolute Error):** $\frac{1}{N}\sum |y_i - \hat{y}_i|$
- **RMSE (Root Mean Squared Error):** $\sqrt{\frac{1}{N}\sum (y_i - \hat{y}_i)^2}$ (phạt nặng các clip sai số đột biến).
- **WAPE (Weighted Absolute Percentage Error):** $\frac{\sum |y_i - \hat{y}_i|}{\sum y_i} \times 100\%$ — ổn định hơn MAPE khi có class thưa (như `bicycle`, `container_trailer`).
- **sMAPE (Symmetric MAPE):** $\frac{100\%}{N} \sum \frac{|y_i - \hat{y}_i|}{(|y_i| + |\hat{y}_i|)/2 + \epsilon}$ — tránh chia cho 0 khi một khung giờ không có xe nào thuộc class đó.
- **Counting Accuracy (%):** $\max(0, 1 - \text{WAPE}) \times 100\%$ (theo từng class và tổng thể).
- **Directional Error:** Sai số tách riêng theo chiều **IN (Vào)** / **OUT (Ra)** (hoặc theo làn thu phí).

### 4.4. Efficiency & Deployment Metrics (Thực đo `batch=1`)
Đo trên **cả 2 chế độ** để phân biệt rõ điểm nghẽn nằm ở AI model hay ở tiền/hậu xử lý:
1. **Detector-Only Latency (ms) & FPS (`batch=1`):**
   - GPU (`RTX 5060 Laptop 8GB`): PyTorch FP16 & TensorRT FP16.
   - CPU (`Intel i7-14650HX`): ONNX Runtime & OpenVINO.
2. **End-to-End Pipeline FPS (`batch=1`):** Video decode → Preprocess → Detect → ByteTrack → Two-Gate Counting → Overlay/DB log.
3. **Resource Footprint:** Số lượng Parameters (M), Kích thước file weights (MB), Peak VRAM (MB), Peak System RAM (MB).

### 4.5. Báo cáo Excel & Biểu đồ trong Notebooks
- Tự động xuất file `reports/benchmark_summary.xlsx` gồm các sheet: `Overview`, `Per_Class_AP`, `MOT_Metrics`, `Counting_TierC`, `Latency_Hardware`.
- Biểu đồ sinh tự động: **Pareto Frontier (Counting Accuracy / mAP vs E2E FPS)**, **Grouped Bar per-class AP**, **Confusion Matrix**, và **Time-series Error Analysis**.

---

## 5. Kiến trúc Hệ thống, Engine Đếm Two-Gate, Database & Zero Training-Serving Skew

### 5.1. Kiến trúc Tổng thể (System Architecture)

```text
+-----------------------+      +----------------------------------------------+
|  RTSP CCTV / MP4 File | ---> | Inference Worker (src/vn_traffic)            |
+-----------------------+      |  1. Frame Reader (PTS / UTC Timestamp)       |
                               |  2. Unified Detector (ONNX / TRT / PyTorch)  |
                               |  3. sv.ByteTrack (MIT)                       |
                               |  4. Container-Trailer Merge Rule             |
                               |  5. Two-Gate State Machine + Class Lock      |
                               |  6. Spatial-Temporal Suppression             |
                               +----------------------+-----------------------+
                                                      | (Batch Event Insert / Queue)
                                                      v
+-----------------------+      +----------------------------------------------+
|  Web Dashboard UI     | <--- | FastAPI Backend (REST + WebSocket)           |
|  (Step 8 - Frontend)  | ---> |  - Camera & ROI/Two-Gate Config CRUD         |
+-----------------------+      |  - Aggregated Traffic Stats & CSV/Excel      |
                               +----------------------+-----------------------+
                                                      |
                                                      v
                               +----------------------------------------------+
                               | Database: SQLite (WAL) -> PostgreSQL/Timescale|
                               +----------------------------------------------+
```

### 5.2. Chi tiết 4 Cơ chế Cốt lõi của Engine Đếm

1. **Two-Gate Virtual Loop State Machine:**
   - Mỗi làn hoặc vùng đếm gồm **2 đa giác/đoạn thẳng song song (Gate A & Gate B)** cách nhau một khoảng an toàn (VD: 1.5–3 mét quy đổi theo phối cảnh camera).
   - Mỗi `track_id` mang trạng thái: `IDLE` → `ENTERED_A` (hoặc `ENTERED_B`) → `COUNTED_A_TO_B` (hoặc `COUNTED_B_TO_A`).
   - Nếu xe dừng ngay trên Gate A rồi lùi nhẹ hoặc tâm box rung lắc, trạng thái vẫn giữ ở `ENTERED_A` mà **không kích hoạt đếm** cho tới khi vượt hẳn qua Gate B.
   - Sau khi `COUNTED_*`, track chuyển sang trạng thái khóa không đếm lại trừ khi reset sau thời gian timeout dài ngoài vùng loop.

2. **Causal Online Class Smoothing & Class Lock:**
   - Trong suốt quá trình xe di chuyển trước khi hoàn thành đếm, lưu bộ đệm lịch sử dự đoán **chỉ trong quá khứ** `[t - W, t]` (causal — đảm bảo chạy y hệt ở live stream lẫn offline evaluation).
   - Tính điểm trọng số cho mỗi class: $S_c = \sum_{k=t-W}^{t} \text{conf}_k \cdot \sqrt{\text{area}_k} \cdot \gamma^{t-k}$ (ưu tiên frame gần hiện tại và lúc xe to rõ nhất).
   - Tại thời điểm kích hoạt đếm (hoặc qua Gate 1 với độ tin cậy cao), **khóa cứng `locked_class`** để bản ghi DB không bao giờ bị sửa ngược sau khi đã đẩy sự kiện.

3. **Spatial-Temporal Suppression (Chống Đếm Kép do ID-Switch):**
   - Trước khi ghi nhận lượt đếm mới cho `(camera_id, direction, locked_class)` tại tọa độ $(x, y)$, kiểm tra cache các sự kiện vừa đếm trong $\Delta t$ giây (VD: 0.8–1.5s tùy loại xe) trong bán kính không gian $R$ (tính theo tỉ lệ kích thước box). Nếu trùng khớp bất thường về vật lý (2 xe tải không thể đi qua cùng 1 vị trí tâm trong 0.3s), đánh dấu suppression và ghi log audit.

4. **Container-Trailer Merge Rule:**
   - Áp dụng trước bước tracking/counting hoặc trên cặp active tracks: nếu phát hiện 1 box `truck` (hoặc đầu kéo) và 1 box thùng dài liền kề có khoảng cách biên nhỏ, tỉ lệ kích thước hợp lý, và vector chuyển động $(\vec{v}_1, \vec{v}_2)$ cùng hướng + chênh lệch tốc độ $< \tau$, hợp nhất thành 1 bounding box bao ngoài với class `container_trailer`.

### 5.3. Thiết kế Database (SQLite WAL Dev → PostgreSQL / TimescaleDB Prod)

Các bảng chính trong `database/schema.sql`:
- **`cameras`**: `camera_id` (PK), `name`, `rtsp_url` (lưu an toàn/masked khi trả API), `location`, `fps_target`, `is_active`, `created_at`.
- **`counting_zones`**: `zone_id` (PK), `camera_id` (FK), `name`, `gate_a_coords` (JSON), `gate_b_coords` (JSON), `direction_label_ab`, `direction_label_ba`, `version`, `updated_at`.
- **`vehicle_crossings`** (Bảng sự kiện thô / Hypertable trên TimescaleDB):
  - `crossing_id` (UUID/BIGINT), `camera_id`, `zone_id`, `track_id`, `vehicle_class`, `direction` (`IN`/`OUT`), `confidence`, `crossed_at` (TIMESTAMPTZ UTC — chuẩn hóa từ Video PTS đối với file offline hoặc NTP/UTC clock đối với RTSP live), `frame_index`, `is_suppressed` (BOOLEAN).
  - **Ràng buộc khóa chính/duy nhất tổng hợp (Composite PK / Unique Constraint) bao gồm `crossed_at`:** `PRIMARY KEY (crossed_at, crossing_id)` và `UNIQUE (camera_id, zone_id, track_id, crossed_at)` — bắt buộc tuân thủ quy tắc phân vùng thời gian của TimescaleDB Hypertable (mọi unique index trên hypertable phải chứa cột partitioning `crossed_at`).
- **`traffic_aggregates_1m` / `15m`**: Bảng tổng hợp theo bucket thời gian (`bucket_start`, `camera_id`, `zone_id`, `vehicle_class`, `direction`, `total_count`) để dashboard load tức thì không quét bảng thô.
- **Tối ưu SQLite WAL:** Bật `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;` để Worker ghi song song với FastAPI đọc không bị lỗi `database is locked`.

### 5.4. Kiến trúc Code `src/vn_traffic/` & Notebooks (Zero Training-Serving Skew)

- **Nguyên tắc vàng:** Jupyter Notebooks (`notebooks/`) **KHÔNG** chứa logic xử lý ảnh, thuật toán đếm hay định nghĩa taxonomy riêng. Notebooks chỉ gọi các module chuẩn hóa trong `src/vn_traffic/`.
- Backend Worker (`backend/`) sử dụng **chính xác cùng các module** trong `src/vn_traffic/` (cùng phép resize/letterbox, cùng class mapping, cùng `TwoGateCounter`). Nhờ đó kết quả benchmark ở Step 6 hoàn toàn nhất quán với sản phẩm chạy thật ở Step 7–9.

---

## 6. Tổng hợp Phản biện Đa Tác tử (Multi-Agent Adversarial Review Summary)

Trước khi bắt đầu viết dòng code đầu tiên, kiến trúc đã được phản biện chéo (Adversarial Review) để phát hiện sớm và xử lý dứt điểm các rủi ro P0 / P1 / P2:

| Mức độ | Vấn đề phát hiện (Risk / Pitfall) | Giải pháp đã chốt trong Blueprint |
|---|---|---|
| **P0** | **YOLO26 dùng giấy phép AGPL-3.0** — nếu giao cho doanh nghiệp chạy closed-source sẽ vi phạm bản quyền hoặc phát sinh chi phí bất ngờ. | Chốt 3 ứng viên **Apache-2.0** (`RF-DETR`, `D-FINE`, `RT-DETRv2`) làm ứng viên Production chính; giữ `YOLO26` làm Speed Reference kèm cảnh báo pháp lý rõ ràng. |
| **P0** | **RTX 5060 Laptop (Blackwell `sm_120`) + Kaggle `P100` (`sm_60`) xung đột CUDA:** PyTorch cũ không chạy được Blackwell, còn PyTorch `cu128` bỏ hỗ trợ `P100`. | Local bắt buộc dùng **PyTorch `cu128`+**; trên Kaggle chỉ sử dụng **`T4 x2` (`sm_75`)**, cấm chọn `P100`. |
| **P0** | **Random Frame Split gây rò rỉ dữ liệu (Data Leakage):** Frame kề nhau trong 1 clip xuất hiện ở cả Train và Test làm mAP ảo. | Bắt buộc **Strict Camera/Clip Split** trong `data/manifests/`. |
| **P1** | **Single Virtual Line đếm lặp khi kẹt xe & Class Flickering.** | Áp dụng **Two-Gate Virtual Loop State Machine** + **Causal Online Class Smoothing & Class Lock** tại Gate 1. |
| **P1** | **Confirmation Bias khi dùng chính model benchmark để pre-label.** | Dùng tool/model độc lập để **blind pre-label** (X-AnyLabeling) + **100% QC thủ công** trên CVAT cho Golden GT. |
| **P1** | **TimescaleDB Hypertable lỗi schema** nếu Unique/PK không chứa cột phân vùng thời gian `crossed_at`. | Đưa `crossed_at` vào **Composite PK & Unique Constraint** ngay từ bước thiết kế schema. |
| **P1** | **Training-Serving Skew** giữa notebook thí nghiệm và backend triển khai. | Tập trung 100% logic vào `src/vn_traffic/`, notebook và backend đều import từ cùng 1 package. |
| **P2** | **Đo FPS bị lẫn video decode / vẽ overlay** hoặc không nhất quán `batch=1`; **RAM 16GB / VRAM 8GB OOM**. | Tách rõ **Detector-only latency (`batch=1`)** và **E2E FPS**; kiểm soát frame queue size & `num_workers`. |
| **P2** | **Chưa tách biệt Time Bucketing giữa Video offline (PTS) và Live RTSP (UTC).** | Chuẩn hóa timestamp qua helper chung: `PTS -> offset từ start_time` cho offline và `UTC NTP` cho live stream. |

---

## 7. Kế hoạch Triển khai 9 Bước, Review Gates & Checklist Bảo mật/QA

### 7.1. Lộ trình 9 Bước Chi tiết

1. **Step 1 — Research, Architecture Blueprint & Git Init (Hiện tại):** Hoàn thiện tài liệu kiến trúc, `.gitignore`, `README.md`, khởi tạo repo Git. → **Gate 1: User duyệt kiến trúc.**
2. **Step 2 — Environment & Core Package Scaffolding:** Cài đặt `.venv` (PyTorch `cu128`, `transformers`, `rfdetr`, `ultralytics`, `supervision`, `onnxruntime`), tạo `pyproject.toml`, skeleton `src/vn_traffic/`, `configs/taxonomy.yaml`, và test xác nhận CUDA `sm_120`. → **Gate 2: Smoke test GPU & pytest pass.**
3. **Step 3 — Data Sourcing, Normalization & 3-Tier Golden GT:** Tải & chuẩn hóa public datasets về 6 classes, xây dựng Golden GT (Tier A, Tier B, Tier C) + manifest split theo camera/clip. → **Gate 3: Audit thống kê phân bố nhãn & zero leakage.**
4. **Step 4 — Tracking & Two-Gate Counting Engine:** Xây dựng `sv.ByteTrack` wrapper, `TwoGateCounter`, `CausalClassSmoother`, `SpatialTemporalSuppressor`, `ContainerTrailerMerger`. → **Gate 4: Unit test & test giả lập kẹt xe/IDSW/container pass.**
5. **Step 5 — Multi-Model Training & Fine-Tuning:** Fine-tune `RF-DETR`, `D-FINE`, `RT-DETRv2`, `YOLO26` trên Local RTX 5060 / Kaggle `T4 x2` với logging thống nhất. → **Gate 5: Checkpoints sạch & không overfit.**
6. **Step 6 — Benchmark Toàn diện & Báo cáo Excel/Charts:** Chạy evaluation thống nhất trên Tier A/B/C + Latency `batch=1` (GPU PyTorch/TRT & CPU ONNX/OpenVINO), xuất `reports/benchmark_summary.xlsx` & biểu đồ Pareto. → **Gate 6: Chọn Production Champion.**
7. **Step 7 — Decoupled Worker, FastAPI Backend & Database:** Xây dựng SQLite WAL / PostgreSQL+TimescaleDB schema, Video Worker bất đồng bộ, API REST/WebSocket. → **Gate 7: End-to-end integration test.**
8. **Step 8 — Web Dashboard UI:** Xây dựng giao diện web (chỉ làm **sau khi** pipeline AI & Backend ổn định): vẽ Two-Gate ROI trực quan, xem live stream overlay, thống kê lưu lượng theo khung giờ/loại xe, xuất báo cáo. → **Gate 8: UX & Demo nghiệm thu.**
9. **Step 9 — Security, Stress-Test & Final QA:** Kiểm thử bảo mật, ổn định bộ nhớ dài hạn và rà soát toàn bộ chất lượng trước bàn giao. → **Gate 9: Production Sign-Off.**

### 7.2. Checklist Bảo mật & QA bắt buộc tại Step 9

- [ ] **Auth & RBAC:** Xác thực JWT/API Key cho các endpoint cấu hình camera, ROI/Gate và xuất dữ liệu; phân quyền Viewer vs Admin.
- [ ] **Chống Path Traversal & File Upload Attack:** Validate đường dẫn video/upload bằng `Path.resolve()` nằm trong thư mục sandbox cho phép; kiểm tra MIME/magic bytes file upload.
- [ ] **Chống SSRF qua RTSP/Webhook URL:** Whitelist protocol (`rtsp://`, `rtsps://`), chặn dải IP nội bộ metadata (`169.254.169.254`, `127.0.0.1` nếu không cấu hình cho phép).
- [ ] **Che giấu thông tin nhạy cảm (Secret Masking):** Mật khẩu RTSP (`rtsp://user:pass@ip`) không bao giờ được trả ra nguyên văn trong API response hay ghi vào log file.
- [ ] **Rate Limiting & Input Validation:** Validate Pydantic nghiêm ngặt cho tọa độ polygon/gate, giới hạn kích thước request và số lượng stream đồng thời.
- [ ] **Soak Test & Resource Guard (16GB RAM / 8GB VRAM):** Chạy liên tục tối thiểu 1–2 giờ kiểm tra không bị memory leak, frame queue không phình vô hạn khi camera lag, tự động reconnect RTSP khi mất tín hiệu.
- [ ] **Clean Benchmark & Test Suite:** Toàn bộ unit test, integration test và security test pass 100% trước khi đóng gói bàn giao.
