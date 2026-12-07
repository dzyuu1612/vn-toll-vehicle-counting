# Hướng dẫn Bước 3: Pipeline Dữ liệu Giao thông Việt Nam & Bộ Kiểm thử Golden Ground-Truth 3 Tầng

Tài liệu này hướng dẫn chi tiết cách thu thập, đặt thư mục, chuẩn hóa 6 lớp phương tiện Việt Nam (**VN-6**), chia tập không rò rỉ theo `camera_id / clip_id` và xây dựng bộ **Golden Ground-Truth 3 tầng** bằng **X-AnyLabeling** + **CVAT**.

---

## 1. Chuẩn nhãn thống nhất VN-6 (`configs/taxonomy_vn6.yaml`)

Mọi nguồn dữ liệu đầu vào đều được ánh xạ về đúng **6 lớp liên tục `0..5`**:

| ID | Tên chuẩn (`VN-6`) | Tên tiếng Việt | Quy tắc gộp đặc thù tại Việt Nam |
|---:|---|---|---|
| `0` | `motorbike` | Xe máy / Mô tô | Gồm xe số, xe ga, mô tô, `motor`, `tricycle` / `xe_ba_gac` |
| `1` | `bicycle` | Xe đạp / Xe đạp điện | Xe đạp truyền thống, xe đạp điện cỡ nhỏ |
| `2` | `car` | Ô tô con / Bán tải / Van | Sedan, SUV, MPV, `pickup`, `pickup_truck`, `van`, `work_van` |
| `3` | `bus` | Xe buýt / Xe khách | Xe buýt nội đô, xe khách, `coach`, `minibus` |
| `4` | `truck` | Xe tải | Xe tải nhẹ/nặng thân liền (`single_unit_truck`), xe ben, xe bồn |
| `5` | `container_trailer` | Xe đầu kéo / Container | `articulated_truck`, `dau_keo`, `trailer`, gộp **1 box duy nhất** |

> Các lớp người đi bộ (`person`, `pedestrian`, `people`, `others`) được ánh xạ về `null` (bỏ qua khi huấn luyện detector phương tiện).

---

## 2. Cấu trúc thư mục `data/raw/` & Cách tải 7 nguồn công khai

Xem cấu hình đầy đủ tại `configs/datasets_vn.yaml`:

```text
data/raw/
├── sample_videos/           # Tự động tải bởi supervision.assets (vehicles.mp4, vehicles-2.mp4)
├── roboflow_vn_traffic/     # vehicledetection-krgw0/viet-nam-traffic-26n6t
├── roboflow_vn_cantho/      # vehicle/vehicle-vietnam-cantho-2gxc8
├── roboflow_vn_mixed/       # traffic-workspace/vietnam-n2f8a
├── uit_vinadeves22/         # Tải thủ công từ https://uit-together.github.io/
├── mio_tcd_localization/    # MIO-TCD Localization (gt_train.csv + train/*.jpg)
├── ua_detrac/               # Kaggle: nguyentatthanh/ua-detrac-yolo
└── visdrone/                # Kaggle: visdrone/visdrone-dataset (khống chế <= 15%)
```

### 2.1. Tải Roboflow Universe (`ROBOFLOW_API_KEY`)
1. Tạo biến môi trường trong `.env` (không commit `.env` lên Git):
   ```bash
   ROBOFLOW_API_KEY=your_private_key_here
   ```
2. Chạy hàm chuẩn hóa tải an toàn (có kiểm tra chống Zip-Slip):
   ```python
   from vn_traffic.data import download_roboflow_dataset
   download_roboflow_dataset("vehicledetection-krgw0", "viet-nam-traffic-26n6t", 1, "data/raw/roboflow_vn_traffic")
   ```

### 2.2. Tải UIT-VinaDeveS22 (Local Drop-in)
- Truy cập cổng nghiên cứu UIT (`https://uit-together.github.io/`), đăng ký & tải bộ **UIT-VinaDeveS22**.
- Giải nén vào `data/raw/uit_vinadeves22/` theo cấu trúc YOLO (`images/`, `labels/`, `data.yaml` hoặc `classes.txt`) hoặc COCO JSON.

### 2.3. Tải MIO-TCD Localization (CHỈ dùng Localization, KHÔNG dùng Classification)
- **Lưu ý quan trọng:** Tuyệt đối chỉ lấy tập **Localization** (`gt_train.csv` dạng `image_id,class_name,x1,y1,x2,y2` + ảnh tương ứng), **không** dùng tập Classification (vì tập Classification chỉ là ảnh crop đơn lẻ, không có ngữ cảnh đa xe).
- Đặt vào `data/raw/mio_tcd_localization/` (`gt_train.csv` + `images/` hoặc `train/`).

### 2.4. Tải UA-DETRAC & VisDrone qua Kaggle CLI
Đảm bảo đã cấu hình `KAGGLE_API_TOKEN` hoặc `~/.kaggle/access_token` (hoặc `~/.kaggle/kaggle.json`), sau đó chạy:
```python
from vn_traffic.data import download_kaggle_dataset
download_kaggle_dataset("nguyentatthanh/ua-detrac-yolo", "data/raw/ua_detrac")
download_kaggle_dataset("visdrone/visdrone-dataset", "data/raw/visdrone")
```
- **Chính sách khống chế VisDrone (`max_ratio = 0.15`):** VisDrone chụp từ góc drone trên cao rất khác góc CCTV trạm thu phí. Pipeline luôn giữ tỷ lệ ảnh VisDrone `<= 15%` tổng tập và cắt theo **nguyên clip (`clip_id`)**.

---

## 3. Chia tập Zero-Leakage & Xuất Song Song YOLO + COCO

- **Cấm tuyệt đối** chia ngẫu nhiên từng frame (`random split`), vì frame `t` và `t+1` trong cùng một video giống nhau đến 99% -> gây ảo giác mAP cao giả tạo.
- Hàm `split_by_camera_clip()` khóa nhóm theo `(source_dataset, camera_id, clip_id)` với tỷ lệ `70% train / 15% val / 15% test`, ưu tiên rải đều các lớp hiếm (`container_trailer`, `bus`, `bicycle`).
- Hàm `assert_zero_leakage()` kiểm định cứng **0 giao cắt `(source_dataset, camera_id, clip_id)`** và **0 trùng mã băm `image_sha256`** giữa 3 tập.
- Xuất song song từ **cùng 1 bộ chia duy nhất**:
  - `data/processed/vn6_yolo/`: cho **YOLO26** (`images/{train,val,test}`, `labels/{train,val,test}`, `dataset.yaml`).
  - `data/processed/vn6_coco/`: cho **RF-DETR / D-FINE / RT-DETRv2** (`train/`, `valid/`, `test/` kèm `_annotations.coco.json`, tương thích 100% `rfdetr`).

---

## 4. Quy trình Gán nhãn Golden Ground-Truth 3 Tầng (Blind QC)

### Nguyên tắc chống thiên vị (Anti-Confirmation-Bias)
- **Cấm dùng 4 mô hình thi đấu (`rf_detr`, `d_fine`, `rt_detr_v2`, `yolo26`) để pre-label** cho bộ Golden GT.
- Chỉ được pre-label bằng mô hình độc lập (ví dụ GroundingDINO / Florence-2) hoặc gán nhãn thủ công hoàn toàn, sau đó **Blind QC** kiểm tra chéo.

### Công cụ khuyến nghị
1. **X-AnyLabeling** (Desktop, nhanh cho Tầng A Detection): xuất COCO JSON, kiểm tra kỹ quy tắc **1 box duy nhất** cho `container_trailer`.
2. **CVAT** (Web/Self-hosted, mạnh về nội suy track theo thời gian cho Tầng B & sự kiện qua vạch cho Tầng C):
   - **Tầng B (MOT Burst):** Clip dài 10–15s, **bắt buộc `FPS >= 15.0`**, xuất định dạng `MOTChallenge 1.1` (`frame,id,bb_left,bb_top,bb_width,bb_height,conf,class_id,visibility`).
   - **Tầng C (Long-Clip Counting):** Video 5–15 phút, ghi `events_gt.csv` theo `stream_pts_utc` (`pts_ms` đơn điệu) và tổng hợp `buckets_5m_gt.csv` theo từng block 5 phút.

### Checklist trước khi chạy Benchmark (Step 5–7)
- [ ] `validate_tier_a_detection()` PASS: `prelabel_model` hợp lệ, đủ 5 lát cắt (`day_clear`, `night_glare`, `rain_reflection`, `peak_congestion`, `high_speed`), mỗi lát cắt >= 20 ảnh.
- [ ] `validate_tier_b_mot_burst()` PASS: Mọi clip có `fps >= 15.0`, không trùng `(frame, id)`.
- [ ] `validate_tier_c_long_count()` PASS: `pts_ms` đơn điệu tăng và tổng `events_gt.csv` khớp 100% với `buckets_5m_gt.csv`.
