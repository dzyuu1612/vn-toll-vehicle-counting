# Step 4: Tracking (`ByteTrackTracker`), Two-Gate Virtual Loop & 4 Cơ Chế Chống Sai Số

Tài liệu này giải thích kiến trúc dùng chung trong `src/vn_traffic/detectors/` và `src/vn_traffic/tracking/` — phần lõi được dùng **100% giống nhau** giữa Notebook 03 (thử nghiệm offline) và FastAPI Video Worker ở Step 7 (**Zero Training-Serving Skew**).

---

## 1. Luồng xử lý 1 khung hình (`StationCountingPipeline.process_frame`)

```
Frame BGR
  │
  ▼
1. Unified Detector Adapter (YOLO26 / RF-DETR / D-FINE / RT-DETRv2)
  │  -> Chuẩn hóa nhãn về VN-6 (0..5) qua `map_coco_detections_to_vn6` (hoặc native 6-class ở Step 5)
  ▼
2. Container-Trailer Merge Rule (`merge_container_trailer_detections`)
  │  -> Union-Find (DSU) gộp đầu kéo (`truck`) + rơ-moóc (`container_trailer`) bị tách
  ▼
3. Multi-Object Tracking (`trackers.ByteTrackTracker` - Apache-2.0)
  │  -> Gán `tracker_id` ổn định qua các frame (lọc bỏ track chưa kích hoạt `tracker_id < 0`)
  ▼
4. Causal Online Class Smoother (`CausalClassSmoother`)
  │  -> Bỏ phiếu có trọng số trên cửa sổ quá khứ/hiện tại (`<= pts_ms`), khóa nhãn tại Entry Gate
  ▼
5. Two-Gate Virtual Loop State Machine (`TwoGateCounter`)
  │  -> Phát `CrossingEvent` (PTS / UTC) + gom nhóm 5 phút (`aggregate_5min_buckets`)
  ▼
6. HUD & Video Export (`sv.BoxAnnotator`, `sv.LabelAnnotator`, `sv.TraceAnnotator`)
```

---

## 2. Máy trạng thái Two-Gate Virtual Loop (`TwoGateCounter`)

Thay vì đếm bằng **1 vạch đơn** (rất dễ đếm lặp 5–10 lần khi xe dừng/nhích ở trạm thu phí), hệ thống đặt **2 cổng tuần tự** (`entry_line` và `exit_line`) và co giãn tọa độ theo tỷ lệ phân giải thực tế (`scale_line_to_frame`).

```mermaid
stateDiagram-v2
    [*] --> IDLE: Khởi tạo track tại anchor_bottom_center
    IDLE --> ENTERED_ENTRY: Cắt entry_line (ghi nhận entry_pts_ms + khóa nhãn)
    IDLE --> ENTERED_EXIT: Cắt exit_line (nếu bidirectional=true)
    IDLE --> COUNTED: Fast-vehicle jump guard (t_entry < t_exit hoặc t_exit < t_entry trong 1 frame)

    ENTERED_ENTRY --> ENTERED_ENTRY: Dao động lại qua entry_line (Stop-and-go jitter -> BỎ QUA)
    ENTERED_ENTRY --> IDLE: Quá thời gian chờ max_dwell_s (mặc định 60s)
    ENTERED_ENTRY --> COUNTED: Cắt exit_line -> Kiểm tra Spatial-Temporal Suppression -> Phát CrossingEvent (Inbound)

    ENTERED_EXIT --> ENTERED_EXIT: Dao động lại qua exit_line -> BỎ QUA
    ENTERED_EXIT --> IDLE: Quá max_dwell_s
    ENTERED_EXIT --> COUNTED: Cắt entry_line -> Kiểm tra Spatial-Temporal Suppression -> Phát CrossingEvent (Outbound)

    COUNTED --> COUNTED: Trạng thái kết thúc (không bao giờ đếm lặp dù xe đi lùi)
```

---

## 3. Bốn cơ chế chống sai số cốt lõi

| # | Cơ chế | Vấn đề giải quyết | Cách hoạt động trong code |
|---|---|---|---|
| **1** | **Two-Gate State Machine + Fast-Vehicle Jump Guard** | Xe kẹt phanh nhích qua lại trên vạch bị đếm lặp; hoặc xe lao quá nhanh nhảy qua cả 2 cổng trong 1 frame bị bỏ sót. | Chỉ chốt đếm khi vượt đủ `Entry -> Exit` (hoặc ngược lại). Nếu cắt cả 2 cổng trong 1 frame, so sánh tham số `t_entry` vs `t_exit` dọc đoạn `prev_anchor -> curr_anchor`. |
| **2** | **Spatial-Temporal Suppression** | Xe máy bị xe buýt che khuất rồi bật lên với `track_id` mới ngay sau khi vừa đếm ID cũ. | Nếu có sự kiện cùng `direction` xảy ra trong khoảng thời gian `<= 1.2s` và khoảng cách Euclidean `<= scaled_radius_px` (tự co giãn từ `48px @ 720p` theo `sqrt(area_ratio)`), sự kiện mới bị triệt tiêu (`suppressed_duplicates += 1`). Xe ở làn bên cạnh (xa hơn bán kính) vẫn được đếm bình thường. |
| **3** | **Causal Online Class Smoothing** | Nhãn detector bị nhấp nháy giữa `car` và `truck` qua từng frame. | `CausalClassSmoother` chỉ dùng quan sát `<= pts_ms` trong cửa sổ trượt `W=8` frame với trọng số `conf * (1 + 0.1 * log1p(area_px))`, **tuyệt đối không nhìn tương lai**, và **khóa cứng nhãn** ngay khi xe chạm Entry Gate (`lock_class_at_entry_gate=true`). |
| **4** | **Container-Trailer Merge Rule (DSU)** | Đầu kéo (`truck`) và thùng rơ-moóc (`container_trailer`) bị tách thành 2–3 box rời. | `merge_container_trailer_detections` dùng Union-Find hợp nhất các cặp có ít nhất 1 `container_trailer` (`id=5`) thỏa `IoU >= 0.20`, hoặc `containment >= 0.35`, hoặc gần chạm (`edge_gap <= 0.15 * min_diag` kèm chồng lấn trục vuông góc `>= 0.40`). Không gộp nhầm 2 xe tải thường (`4 + 4`). |

---

## 4. Đồng nhất Offline Notebook 03 ↔ FastAPI Worker (Step 7)

- **Cùng file cấu hình**: `configs/station_default.yaml` (validated bởi `StationConfig` trong `src/vn_traffic/config.py`).
- **Cùng lớp thực thi**: `StationCountingPipeline.process_frame(frame_bgr, frame_idx, pts_ms)` được Notebook 03 gọi qua `run_on_video(...)` và được FastAPI Worker ở Step 7 gọi trực tiếp trên từng frame luồng RTSP/upload video.
- **Cùng chuẩn thời gian**: Mọi sự kiện `CrossingEvent` và bảng tổng hợp `aggregate_5min_buckets` đều neo theo **PTS (Presentation Timestamp)** quy đổi sang **ISO-8601 UTC**, đảm bảo không lệch số liệu khi xử lý nhanh hơn hoặc chậm hơn realtime.
