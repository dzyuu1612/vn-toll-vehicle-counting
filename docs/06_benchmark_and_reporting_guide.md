# Hướng Dẫn Đọc Chỉ Số Benchmark 3 Tầng & Trình Bày Báo Cáo Excel / Google Sheets (Step 6)

Tài liệu này giúp bạn **đọc hiểu toàn bộ chỉ số kỹ thuật/kinh doanh** từ Notebooks `05`–`06` và **mở/chia sẻ nhanh bộ báo cáo Excel & biểu đồ** khi thuyết trình trực tiếp với chú và ban quản lý.

---

## 1. Cách Đọc Nhanh Các Chỉ Số Quan Trọng (Từ Kỹ Thuật Tới Kinh Doanh)

### 1.1. Tầng A — Nhận Diện Tĩnh (`Detection — COCOeval`)
| Chỉ số | Ý nghĩa thực tế tại trạm thu phí | Mức tốt / Lưu ý |
|---|---|---|
| **mAP@50** | Độ chính xác phát hiện và phân loại đúng 6 nhóm xe (khớp khung >= 50%). | Càng gần `100%` càng ít bỏ sót / nhầm loại xe. |
| **mAP@50:95** | Trung bình chặt chẽ ở 10 ngưỡng IoU `0.50 → 0.95`. | Phản ánh độ ôm sát bounding box của đầu kéo/xe máy. |
| **Precision / Recall / F1** | Tại ngưỡng vận hành (`operating_conf = 0.25`): Precision = ít báo giả; Recall = ít sót xe; F1 = cân bằng cả hai. | Ở trạm thu phí không được sót xe (`Recall` cao) mà cũng không đếm khống (`Precision` cao). |
| **Ma trận nhầm lẫn 7×7** | Hàng = Nhãn thật (6 lớp VN + `background_fp_fn`), Cột = Dự đoán. | Đường chéo chính càng lớn càng tốt; chú ý ô `truck` ↔ `container_trailer` và `motorbike` ↔ `bicycle`. |

### 1.2. Tầng B — Theo Dõi Đa Đối Tượng (`Tracking MOT — TrackEval / CLEAR MOT`)
| Chỉ số | Ý nghĩa thực tế | Mức tốt / Lưu ý |
|---|---|---|
| **HOTA** (`√(DetA × AssA)`) | Chỉ số cân bằng giữa **phát hiện đúng (`DetA`)** và **giữ đúng ID xuyên suốt (`AssA`)**. | Chỉ số tổng hợp chuẩn mực nhất của TrackEval. |
| **IDF1 / IDP / IDR** | Độ bền nhận diện ID toàn cục suốt clip burst (>= 15 FPS). | Thấp hơn `MOTA` nghĩa là hay bị đứt/đổi ID giữa chừng. |
| **MOTA / MOTP** | `MOTA` trừ điểm bởi `FN + FP + IDSW`; `MOTP` là độ ôm IoU trung bình của các cặp khớp đúng. | `IDSW` (số lần nhảy ID) và `Fragmentations` (đứt quãng track) càng nhỏ (gần `0`) càng tốt. |

### 1.3. Tầng C — Đếm Xe Trạm Thu Phí (`Station Counting`)
| Chỉ số | Công thức & Ý nghĩa | Lưu ý đặc biệt |
|---|---|---|
| **Counting Acc %** | `max(0, 1 - WAPE) × 100%` — tỷ lệ đếm đúng tổng lưu lượng theo bucket 5 phút. | Đây là con số **dễ báo cáo nhất với chú** (mục tiêu thương mại `>= 95%`). |
| **MAE / RMSE** | Sai số tuyệt đối trung bình / căn bậc hai bình phương sai số trên mỗi bucket 5 phút × lớp × hướng. | `RMSE` lớn hơn nhiều so với `MAE` cho thấy có một số khung giờ đột biến bị lệch nặng. |
| **WAPE** | `Σ|pred - gt| / Σgt` — sai số có trọng số theo tổng lưu lượng (không bị thổi phồng bởi giờ vắng xe). | An toàn khi có nhiều bucket `0` xe ban đêm. |
| **sMAPE & MAPE(>0)** | `sMAPE` xử lý `0/0 → 0.0`; `MAPE(>0)` chỉ tính trên các bucket có xe thật (`gt_count > 0`). | Giúp đánh giá công bằng cả giờ cao điểm lẫn giờ vắng. |
| **Directional Error (`directional_confusion_pct`)** | Tỷ lệ xe bị đếm nhầm chiều (`inbound` ↔ `outbound`) khi tổng lưu lượng 2 chiều khớp nhau. | Kiểm chứng sức mạnh của **Two-Gate Virtual Loop** chống đi lùi/nhích vạch. |
| **5 Lát Cắt VN** | `Ngày rõ` (`day_clear`), `Đêm lóa đèn` (`night_glare`), `Mưa` (`rain_reflection`), `Ùn tắc` (`peak_congestion`), `Tốc độ cao` (`high_speed`). | Cho thấy rõ mô hình nào gãy khi trời mưa/đêm để chú duyệt ngân sách dữ liệu/GPU. |

### 1.4. Phần Cứng Thật (`Runtime & Hardware Latency`)
- **P95 Latency (ms)**: Độ trễ ở phân vị thứ 95 (95% số frame chạy nhanh hơn mức này) — quan trọng cho camera thời gian thực để tránh nghẽn buffer.
- **CPU ONNX Runtime vs OpenVINO**: Chạy thực tế trên CPU batch=1 (`intra_op_num_threads=4`). Lưu ý **RF-DETR bắt buộc ghim `INFERENCE_PRECISION_HINT="f32"`** trên OpenVINO để bảo toàn độ chính xác DINOv2.
- **E2E Pipeline FPS (`vehicles.mp4`)**: Tốc độ thực tế toàn chuỗi **Đọc video → Detect → Container Merge → ByteTrack → Causal Smoothing → Two-Gate Counter** (khác với FPS detector thuần túy).

---

## 2. Cách Mở & Chia Sẻ Báo Cáo Excel + Google Sheets Cho Chú

Sau khi chạy xong Notebook `06`, hệ thống xuất ra:
1. **Workbook Excel chuẩn thuyết trình**: `reports/exports/vn_toll_4model_benchmark_report.xlsx`
   - Gồm **7 Sheet** đầy đủ (`01_Tong_Quan_4_Models` → `07_License_And_ROI_Advisory`), header xanh navy, tô màu xanh lá cho **Apache-2.0 (An toàn thương mại miễn phí)** và vàng cho **AGPL-3.0 (Cần mua License Ultralytics)**, cùng **3 biểu đồ cột nhúng gốc** tại Sheet 01, 02, 04.
   - **Đưa lên Google Sheets giữ nguyên biểu đồ**: Vào Google Drive → `New` → `File upload` file `.xlsx` → mở bằng **Google Sheets** (3 biểu đồ `openpyxl.chart.BarChart` sẽ tự động hiển thị trực tiếp).
2. **Thư mục 7 CSV chuẩn Google Sheets**: `reports/exports/sheets_csv/`
   - Mã hóa `UTF-8-SIG` để mở bằng Excel hoặc import vào từng tab Google Sheets không bao giờ bị lỗi font tiếng Việt.
3. **6 Biểu đồ PNG 150 DPI**: `reports/figures/step6_01_*.png` → `step6_06_*.png` (sẵn sàng chèn vào slide PowerPoint/Google Slides).

---

## 3. Quy Trình Chạy Lại Khi Có Dữ Liệu Golden CCTV Thật & Trọng Số Full Training

Khi đã thu thập và gán nhãn xong bộ **Golden 3 Tầng thật** theo `data/golden/README_SCHEMA.md` (và huấn luyện full ở Step 5):
1. Đặt dữ liệu thật vào đúng 3 thư mục chuẩn:
   - `data/golden/tier_a_detection/` (`_annotations.coco.json`, `metadata.json`, `images/`)
   - `data/golden/tier_b_mot_burst/` (`clips_manifest.json` kèm đường dẫn `video_path` và file `*_gt.txt` >= 15 FPS)
   - `data/golden/tier_c_long_count/` (`events_gt.csv`, `buckets_5m_gt.csv` và các video `<video_id>.mp4` dài 5–15 phút)
2. Chạy lại Notebook `05_unified_4model_benchmark_cpu_gpu.ipynb` — Notebook sẽ tự chuyển `evaluation_mode` sang **`GOLDEN_REAL`** và nạp checkpoint fine-tuned VN-6 tốt nhất từ Step 5.
3. Chạy lại Notebook `06_metrics_charts_and_excel_report.ipynb` để cập nhật tự động toàn bộ 6 biểu đồ PNG, file Excel 7 sheet và 7 file CSV mới nhất.
