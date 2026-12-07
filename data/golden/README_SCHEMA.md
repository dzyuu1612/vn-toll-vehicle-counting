# Quy chuẩn Golden Ground-Truth 3 Tầng (VN-6 Toll & Traffic Benchmark)

Thư mục `data/golden/` lưu trữ bộ dữ liệu kiểm thử chuẩn vàng được gán nhãn theo quy trình **Blind QC** bằng **X-AnyLabeling** và **CVAT**.

> **Quy tắc bắt buộc (Anti-Confirmation-Bias):** Cấm sử dụng 4 mô hình thi đấu (`rf_detr`, `d_fine`, `rt_detr_v2`, `yolo26`) để pre-label cho bộ Golden GT.

## 1. Tầng A — `tier_a_detection/` (Đánh giá mAP50-95, Precision, Recall, Small-Motorbike AP)
- `metadata.json`: bắt buộc chứa `prelabel_model` (ví dụ `none_manual_blind_qc`).
- `_annotations.coco.json`: COCO JSON với đúng 6 category IDs liên tục `0..5`:
  `0: motorbike, 1: bicycle, 2: car, 3: bus, 4: truck, 5: container_trailer`.
- Phủ đủ **5 lát cắt giao thông Việt Nam**: `day_clear`, `night_glare`, `rain_reflection`, `peak_congestion`, `high_speed` (khuyến nghị `>= 20` ảnh/lát cắt).

## 2. Tầng B — `tier_b_mot_burst/` (Đánh giá ByteTrack HOTA / IDF1 / MOTA / IDSW)
- `clips_manifest.json`: danh sách clip ngắn 10–15s, **bắt buộc `fps >= 15.0`** để bộ lọc Kalman và `trackers.ByteTrackTracker` hoạt động đúng vật lý.
- File nhãn MOTChallenge 1.1 (`<clip_id>_gt.txt`): `frame,id,bb_left,bb_top,bb_width,bb_height,conf,class_id,visibility`. Không trùng `(frame, id)`.

## 3. Tầng C — `tier_c_long_count/` (Đánh giá đếm xe thực tế MAE / RMSE / WAPE / sMAPE)
- `events_gt.csv`: `video_id,pts_ms,track_id,class_name,direction,line_id,stratum` (`pts_ms` đơn điệu tăng theo `stream_pts_utc`).
- `buckets_5m_gt.csv`: `video_id,bucket_start_utc,direction,line_id,class_name,gt_count,stratum`. Tổng `gt_count` phải khớp 100% tổng sự kiện trong `events_gt.csv` theo từng `(video_id, direction, line_id, class_name)`.

*(Lưu ý: Các tập dry-run sinh tự động nằm tại `data/golden/dryrun_example/` và được `.gitignore` loại trừ khỏi Git.)*
