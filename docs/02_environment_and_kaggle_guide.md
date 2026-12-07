# Hướng dẫn Cài đặt Môi trường Local (`RTX 5060 cu128`) & Kết nối Kaggle (`T4 x2`) qua VS Code

Tài liệu này giúp bạn thiết lập đồng bộ giữa **máy cá nhân (Local RTX 5060 Laptop 8GB)** và **Kaggle Cloud (`T4 x2`)** để huấn luyện/đánh giá 4 mô hình (`RF-DETR`, `D-FINE`, `RT-DETRv2`, `YOLO26`) hoàn toàn công bằng (`effective_batch_size = 16`, `seed = 42`, `epochs = 50`).

---

## 1. Cài đặt môi trường Local RTX 5060 (`sm_120`, `cu128`)

GPU NVIDIA RTX 5060 thuộc kiến trúc **Blackwell (`sm_120`)**, bắt buộc sử dụng PyTorch biên dịch với **CUDA 12.8 (`cu128`)** trở lên. Toàn bộ cấu hình index `pytorch-cu128` đã được khai báo sẵn trong `pyproject.toml`.

### Bước 1.1: Chạy script cài đặt tự động bằng `uv`
Mở PowerShell tại thư mục gốc dự án (`d:\AI Detection`) và chạy:

```powershell
# Nếu chưa có `uv`, cài đặt một dòng:
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Chạy script setup chuẩn (tạo .venv, cài cu128 + toàn bộ thư viện, đăng ký Jupyter kernel & chạy pytest):
.\scripts\setup_local_cu128.ps1
```

### Bước 1.2: Mở Notebook 00 trong VS Code
1. Mở file `notebooks/00_env_hardware_and_4model_smoke_test.ipynb` trong VS Code.
2. Ở góc trên bên phải của Notebook, bấm **Select Kernel** → **Python Environments...** → chọn **VN Toll Counting (Python 3.11 cu128)** (`.venv\Scripts\python.exe`).
3. Bấm **Run All** để kiểm tra (hệ thống sử dụng `supervision` MIT + `trackers.ByteTrackTracker` Apache-2.0):
   - PyTorch nhận đúng GPU `RTX 5060` (`sm_120`) và phép nhân ma trận CUDA (`matmul_kernel_test == PASS`).
   - 4 thư viện & kiến trúc mô hình (`rfdetr`, `transformers`, `ultralytics`, `trackers.ByteTrackTracker`) khởi tạo thành công.
   - Smoke-test Export ONNX → chạy thử suy luận trên **ONNX Runtime (CPU)** và **OpenVINO (CPU)** thành công.
   - File báo cáo được sinh tại `reports/step2_env_smoke_report.json`.

---

## 2. Kết nối Kaggle (`T4 x2`) với VS Code

> ⚠️ **QUY TẮC SỐNG CÒN:** Trên Kaggle, **luôn chọn `GPU T4 x2` (`sm_75`, 15GB × 2 VRAM)**.
> **TUYỆT ĐỐI KHÔNG chọn `GPU P100` (`sm_60`)** vì các kernel CUDA hiện đại trên stack 2025–2026 không còn tối ưu/tương thích cho `sm_60`.

Bạn có **3 cách** kết nối mượt mà với Kaggle ngay từ VS Code:

### Cách 1 (Khuyên dùng — Ổn định nhất): Kaggle API `kaggle.json` + CLI Push/Pull
Cách này cho phép bạn code và chỉnh sửa Notebook/Python trong VS Code như bình thường, rồi đẩy bản gọn nhẹ lên Kaggle chạy GPU `T4 x2` mà không mất công copy-paste:

1. **Lấy API Token trên Kaggle:**
   - Đăng nhập Kaggle → bấm Avatar góc trên phải → **Settings** → mục **API** → bấm **Create New Token**.
   - Lưu file tải về (`kaggle.json`) vào đường dẫn Windows:
     `C:\Users\<TenUserCuaBan>\.kaggle\kaggle.json`
   - *(Lưu ý: File `.gitignore` đã chặn `kaggle.json` để không bao giờ lỡ commit khóa bí mật lên GitHub).*
2. **Đóng gói mã nguồn sạch (không kèm weights/video nặng) bằng helper của dự án:**
   ```powershell
   uv run python scripts/kaggle_sync_helper.py --mode all
   ```
3. **Đẩy code dataset & notebook lên Kaggle từ Terminal của VS Code:**
   ```powershell
   # Lần đầu tạo dataset chứa src/vn_traffic + configs:
   kaggle datasets create -p "build/kaggle_bundle/code_dataset" --dir-mode zip
   # Các lần sau khi sửa code trong src/ hoặc configs/:
   kaggle datasets version -p "build/kaggle_bundle/code_dataset" -m "update core code" --dir-mode zip

   # Đẩy notebook lên Kaggle chạy:
   kaggle kernels push -p "build/kaggle_bundle/kernel"
   # Kiểm tra trạng thái & tải kết quả về máy:
   kaggle kernels status <username>/vn-toll-00-smoke-test
   kaggle kernels output <username>/vn-toll-00-smoke-test -p reports/kaggle_outputs
   ```
4. **Trong cell đầu tiên trên Kaggle Notebook**, cài nhẹ các gói tầng trên (KHÔNG cài đè `torch` có sẵn của Kaggle):
   ```bash
   pip install -q -r /kaggle/input/vn-toll-vehicle-counting-core/requirements-kaggle-t4.txt
   ```
   Notebook 00 sẽ tự động quét `/kaggle/input/*/src` để nạp `vn_traffic` dù bạn dùng bất kỳ dataset slug nào.
   *(Ngoài `kaggle.json`, `env_check` cũng hỗ trợ `KAGGLE_API_TOKEN` hoặc `~/.kaggle/access_token`).*

### Cách 2: Mở trực tiếp Kaggle bằng Kaggle VS Code Extension / GitHub Sync
- Trên Kaggle Notebook, bạn có thể bật **File → Link to GitHub** trỏ tới repo `vn-toll-vehicle-counting` để mỗi lần bạn commit từ VS Code, Kaggle kéo trực tiếp file `.ipynb` mới nhất về chạy trên `T4 x2`.

### Cách 3: Remote Jupyter Tunnel (Tương tác trực tiếp trên VS Code khi cần debug)
- Khi cần chạy từng cell trực tiếp từ VS Code trên GPU Kaggle, có thể khởi tạo tunnel (như Cloudflare Quick Tunnel / ngrok) từ Kaggle Notebook trỏ ra cổng Jupyter, rồi chọn **Select Kernel → Existing Jupyter Server** trong VS Code.
- *(Khuyên dùng Cách 1 cho training batch ổn định vì phiên Kaggle dễ ngắt kết nối nếu idle).*

---

## 3. Liên kết & Đẩy mã nguồn lên GitHub (`dzyuu1612/vn-toll-vehicle-counting`)

Repository Git đã được khởi tạo tại `d:\AI Detection`. Sau khi kiểm tra kỹ không có file nặng hay key bí mật (`git status`), bạn liên kết remote và push lên GitHub:

```powershell
# Tạo repo trống tên `vn-toll-vehicle-counting` trên GitHub của dzyuu1612 trước, sau đó chạy:
git remote add origin https://github.com/dzyuu1612/vn-toll-vehicle-counting.git
git branch -M main
git add .
git status   # Đảm bảo KHÔNG có .venv/, kaggle.json, *.pt, *.mp4 trong danh sách commit
git commit -m "chore(step2): scaffold vn-toll-vehicle-counting configs, core package, and smoke tests"
git push -u origin main
```
