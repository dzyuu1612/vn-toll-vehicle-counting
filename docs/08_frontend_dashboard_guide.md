# Hướng Dẫn Vận Hành Dashboard ITS Trạm Thu Phí VN-6 (Step 8)

Tài liệu hướng dẫn kiến trúc giao diện, khởi động 2 terminal đồng thời (FastAPI Backend + React/Vite Frontend) và quy trình thao tác 4 màn hình nghiệp vụ trên nền tảng **Swiss Industrial Print Light**.

---

## 1. Triết Lý Thiết Kế (Swiss Industrial Print / Precision ITS Telemetry)

- **Chế độ sáng chuyên dụng cho trung tâm điều hành (Light Mode Lock):**
  - Nền bản vẽ kỹ thuật `#F4F4F0` kết hợp lưới mảnh `1px solid #D4D3CC`, bề mặt panel `#FFFFFF` sắc nét (không dùng card nổi bóng mờ hay gradient tím/neon).
  - Chữ chính `#0E0F11` và chữ phụ `#52555A` đảm bảo độ tương phản WCAG AA (>= 4.5:1).
  - Màu nhấn vận hành duy nhất `#D92B2B` (Signal Vermilion) cho hành động chính và trạng thái LIVE.
  - Màu ngữ nghĩa khóa chặt theo miền nghiệp vụ:
    - `#0D7A5F` (Xanh lục kỹ thuật): Cổng vào (`Entry Gate`) và mô hình thương mại an toàn (`Apache-2.0`).
    - `#B45309` (Hổ phách cảnh báo): Cổng ra (`Exit Gate`) và mô hình tham chiếu cần lưu ý bản quyền (`AGPL-3.0`).
- **Bo góc đồng nhất:** Mọi input, nút bấm, badge và khung panel đều dùng bo góc `2px` (`rounded-[2px]`).
- **Typography Self-Hosted (`@fontsource`):**
  - `@fontsource/be-vietnam-pro` (400, 500, 600, 700) hỗ trợ đầy đủ dấu tiếng Việt.
  - `@fontsource-variable/jetbrains-mono` (`tabular-nums`) cho toàn bộ số đếm, tọa độ pixel, FPS, VRAM MB, Run ID và timestamp UTC.
- **Biểu tượng:** 100% `@phosphor-icons/react`.

---

## 2. Khởi Động Hệ Thống (2 Terminal)

### Terminal 1: FastAPI Backend + Isolated Inference Worker (Port `8000`)

```powershell
cd "d:\AI Detection"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Terminal 2: React 19 + Vite 6 Frontend (Port `5173`)

```powershell
cd "d:\AI Detection\frontend"
npm install
npm run dev
```

Mở trình duyệt tại `http://127.0.0.1:5173`. Proxy trong `frontend/vite.config.ts` tự động chuyển tiếp `/api/*` tới `http://127.0.0.1:8000` và `/ws/*` tới `ws://127.0.0.1:8000`.

---

## 3. Hướng Dẫn Sử Dụng 4 Màn Hình Nghiệp Vụ

### View 1: Giám Sát & Vạch 2 Cổng (`LiveStationView` + `TwoGateCanvas`)
1. **Hiệu chuẩn Vòng Từ Ảo Two-Gate (Entry / Exit):**
   - Khung bên trái hiển thị ảnh snapshot thực tế của camera (`GET /api/v1/cameras/{id}/snapshot`).
   - Kéo thả 4 điểm mút tròn `E1`, `E2` (Cổng Vào `#0D7A5F`) và `X1`, `X2` (Cổng Ra `#B45309`). Vùng đệm giữa hai cổng và mũi tên chỉ hướng tự động cập nhật theo tọa độ chuẩn `ref_width x ref_height`.
   - Bật/tắt chế độ `Chiều 2 hướng`, nhấn `Reset mặc định` nếu cần hoàn tác, hoặc nhấn **`Lưu Vạch 2 Cổng`** để ghi xuống SQLite qua `PUT /api/v1/cameras/{id}/lines`.
2. **Điều khiển Inference Worker & Telemetry WebSocket:**
   - Chọn camera (`cam_lane_01_oblique`), chọn mô hình (`D-FINE`, `RF-DETR`, `RT-DETRv2` Apache-2.0 hoặc `YOLO26` AGPL-3.0), chọn biến thể (`nano`/`small`), ngưỡng confidence (`0.15..0.50`) và giới hạn frame (hoặc để trống để chạy hết video).
   - Có thể nhấn **`Upload video MP4/AVI/MOV`** (`POST /api/v1/jobs/upload-video`) để kiểm thử video mới.
   - Nhấn **`Chạy Đếm AI`** (`POST /api/v1/jobs/start`) để khởi chạy tiến trình Worker tách biệt. Giao diện nhận telemetry `500ms/lần` qua `/ws/v1/cameras/{id}/live` gồm tiến độ frame, `detFPS`, `e2eFPS`, `VRAM (MB)`, bộ đếm `Chiều vào` / `Chiều ra` / `Tổng lượt` và bảng 6 nhóm phương tiện VN.
   - Nhấn **`Dừng Worker`** bất cứ lúc nào để gửi tín hiệu dừng êm (`POST /api/v1/jobs/{run_id}/stop`).

### View 2: Phân Tích Lưu Lượng (`AnalyticsView`)
- Lọc theo Camera và Phiên chạy (`ModelRun`).
- Xem 4 KPI tổng hợp (`Tổng lượt xe`, `Chiều vào`, `Chiều ra`, `Độ tin cậy TB`).
- Theo dõi 2 biểu đồ Recharts: phân bố 6 nhóm phương tiện VN theo hướng và lưu lượng theo cửa sổ 5 phút (`Stream PTS / UTC`).
- Tra cứu bảng sự kiện cắt vạch `CrossingEvent` phân trang (15 dòng/trang) và xuất file 1 chạm: **`Xuất Excel (.xlsx)`** hoặc **`Xuất CSV (Sheets)`**.

### View 3: Đối Chiếu 4 Mô Hình (`BenchmarkExplorerView`)
- Hiển thị trực tiếp dữ liệu thật từ `GET /api/v1/benchmarks/step6` và `GET /api/v1/benchmarks/step5`.
- Banner tư vấn pháp lý tách bạch 3 mô hình `Apache-2.0` (`D-FINE`, `RF-DETR`, `RT-DETRv2`) với mốc tốc độ `YOLO26 (AGPL-3.0)`.
- Biểu đồ so sánh FPS phần cứng thật (`GPU PyTorch RTX 5060` vs `CPU OpenVINO i7` vs `CPU ONNX Runtime`), biểu đồ `ONNX MB / Params M / Điểm thương mại (/100)`, cùng 2 bảng ma trận chi tiết Step 6 (kèm badge `evaluation_mode`) và Step 5 (4 mô hình x 3 cách train).

### View 4: Hệ Thống & Worker (`SystemHealthView`)
- Giám sát GPU CUDA VRAM, trạng thái `SQLite WAL`, tiến trình `Active Workers`, danh mục 4 mô hình từ `GET /api/v1/health`.
- Bảng Camera Registry hiển thị `stream_uri` đã che mật khẩu RTSP (`***`) và form thêm nhanh camera (`POST /api/v1/cameras`).
- Theo dõi lịch sử `ModelRun` và luồng log `SystemHealthLog`.
