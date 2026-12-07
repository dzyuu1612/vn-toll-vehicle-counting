# Step 5: Hướng Dẫn Huấn Luyện 4 Mô Hình Theo **3 Cách Train (Multi-Seed, Multi-LR, Multi-Threshold)**

Tài liệu này giải thích chi tiết 3 **Training Recipes** (`configs/training_recipes.yaml`), cách đọc 4 loại biểu đồ đánh giá, và quy trình 1-lệnh để chạy toàn phần trên cả **Local RTX 5060 (`cu128`, `BF16`)** lẫn **Kaggle `T4 x2` (`FP16`)** rồi gộp kết quả đối chiếu trong `04e`.

---

## 1. Bất Biến Công Bằng (`Hardware Parity Invariant`)

Mọi lượt huấn luyện của cả 4 họ mô hình (`RF-DETR`, `D-FINE`, `RT-DETRv2`, `YOLO26`) trên mọi môi trường đều giữ chính xác:

$$\text{effective\_batch\_size} = \text{micro\_batch\_size} \times \text{grad\_accum\_steps} \times \text{active\_gpus} = 16$$

- **Trên Local RTX 5060 (8GB VRAM)**: Khi **Cách 2** tăng độ phân giải lên `768×768`, `resolve_recipe_training_plan()` tự động giảm một nửa `micro_batch_size` (xuống tối thiểu `1`) và nhân đôi `grad_accum_steps` để **tránh OOM mà vẫn giữ đúng `effective_batch_size = 16`**.
- **Trên Ultralytics YOLO26**: Truyền `batch = ultralytics_global_batch` và `nbs = 16` (Nominal Batch Size) vì Ultralytics hiểu `batch` là tổng batch toàn cục trên các GPU.

---

## 2. Chi Tiết 3 Cách Train (`configs/training_recipes.yaml`)

| Thuộc tính | Cách 1: Baseline Balanced | Cách 2: VN Dense & Small-Object | Cách 3: Fast Regularized Edge |
| :--- | :--- | :--- | :--- |
| **ID** | `recipe_a_baseline_balanced` | `recipe_b_small_obj_vn_dense` | `recipe_c_fast_regularized_edge` |
| **Mục tiêu chính** | Cân bằng chuẩn P / R / tốc độ | Tối ưu **xe máy nhỏ & Đêm/Mưa** | Chống Overfit & kiểm định **Đa Seed** |
| **Độ phân giải** | `640` | `768` (`high_res_max=960` tham chiếu) | `640` (YOLO/HF) / **`512`** (`rf_detr` nhẹ) |
| **Seeds (Smoke / Full)** | `[42]` / `[42, 123]` | `[42]` / `[42, 2026]` | **`[7, 42]`** / **`[7, 42, 999]`** |
| **DETR LR / Backbone** | `1e-4` / `1e-5` | `5e-5` / `5e-6` | `1.5e-4` / `1.5e-5` |
| **DETR Warmup / WD / EMA** | `3 ep` / `1e-4` / `0.993` | `5 ep` / `2e-4` / `0.995` | `2 ep` / `5e-4` / `0.999` |
| **DETR DropPath / Freeze** | `0.0` / `0 ep` | `0.05` / `0 ep` | `0.10` / **`3 ep` đóng băng backbone** |
| **YOLO LR0 / Mosaic / MixUp** | `0.01` / `0.8` / `0.0` | `0.005` / `1.0` / `0.10` | `0.012` / `1.0` / `0.15` (`freeze=10`) |
| **Quét Ngưỡng `conf_sweep`** | `[0.20, 0.25, 0.30, 0.35, 0.40]` | **`[0.15, 0.20, 0.25, 0.30, 0.35]`** | **`[0.25, 0.30, 0.35, 0.45, 0.50]`** |

---

## 3. Cách Đọc 4 Biểu Đồ Trong Dashboard & `04e`

1. **Biểu đồ 01 — Hội Tụ Loss (`step5_01_loss_and_lr_comparison.png`)**:
   - Đường liền (`Train Loss`) và đường đứt (`Val Loss`) cùng giảm đều là tín hiệu học tốt. Nếu `Train Loss` giảm sâu nhưng `Val Loss` ngóc lên là dấu hiệu **overfitting** (thường được **Cách 3** khắc phục nhờ `weight_decay` cao, `freeze_backbone_epochs`, và `EMA 0.999`).
2. **Biểu đồ 02 — Quét Đa Ngưỡng P/R/F1 (`step5_02_threshold_prf1_curves.png`)**:
   - Đường đứt (`Recall`) cao ở bên trái (`conf` thấp, đặc trưng của **Cách 2** để không bỏ sót xe máy nhỏ ở xa).
   - Đường chấm (`Precision`) cao ở bên phải (`conf` cao, đặc trưng của **Cách 3** để tránh đếm nhầm bóng/đèn pha).
   - Ngôi sao `★` chỉ thẳng điểm **F1 tối ưu trên tập `val`** — đây là ngưỡng `best_conf` sẽ mang sang Step 6 đánh giá trên **Golden Ground-Truth** (không nhìn tập `test` trong lúc chọn ngưỡng).
3. **Biểu đồ 03 — Đa Seed & Phần Cứng (`step5_03_multiseed_and_hardware_stability.png`)**:
   - Bên trái: Cột `Best Val F1` kèm thanh sai số `± std` (cách 3 có ít nhất 2 seed ngay ở `smoke` và 3 seed ở `full`). Thanh sai số càng ngắn → công thức train càng ổn định.
   - Bên phải: Đối chiếu thời gian & Peak VRAM giữa **Local RTX 5060** và **Kaggle T4 x2** (hiện `"Pending Kaggle Run"` cho đến khi chép kết quả Kaggle về `runs/step5_training/`).
4. **Biểu đồ 04 — Ma Trận Quyết Định 4×3 (`step5_04_4model_x_3recipe_heatmap.png`)**:
   - Gom toàn bộ `Best Val F1`, `Best Conf`, và `Peak VRAM (MB)` lên 1 bảng màu để chọn nhanh ứng viên **Apache-2.0** tốt nhất vs mô hình tham chiếu tốc độ `YOLO26` (`AGPL-3.0`).

---

## 4. Quy Trình 1-Lệnh Chạy Toàn Phần (Local RTX 5060 & Kaggle `T4 x2`)

### A. Chạy trên Local RTX 5060 (`cu128`, `BF16`)

Chế độ kiểm định nhanh (`smoke`, 2 epochs):
```powershell
$env:VN_TRAFFIC_TRAIN_MODE = "smoke"
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04a_train_rf_detr.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04b_train_dfine.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04c_train_rtdetrv2.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04d_train_yolo26.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04e_training_recipes_visual_comparison.ipynb
```

Chạy toàn phần 50 epochs đa seed (`full`):
```powershell
$env:VN_TRAFFIC_TRAIN_MODE = "full"
# Chạy lần lượt 04a -> 04d rồi tổng hợp bằng 04e
```

### B. Chạy song song trên Kaggle `T4 x2` (`FP16`) & gộp kết quả về Local

1. **Đóng gói mã nguồn (`src/vn_traffic`, `configs`) thành Kaggle Dataset**:
```powershell
uv run python scripts/kaggle_sync_helper.py --mode dataset --dataset-slug vn-toll-vehicle-counting-core
kaggle datasets version -p build/kaggle_bundle/code_dataset -m "Step 5 training recipes" --dir-mode zip
```
2. **Đóng gói & đẩy từng Notebook (`04a`–`04d`) lên Kaggle GPU `T4 x2` (tuyệt đối tránh `P100`)**:
```powershell
uv run python scripts/kaggle_sync_helper.py --mode kernel --notebook notebooks/04a_train_rf_detr.ipynb --kernel-slug vn-toll-04a-rfdetr
kaggle kernels push -p build/kaggle_bundle/kernel
```
*(Đặt biến môi trường `VN_TRAFFIC_TRAIN_MODE=full` trong cell đầu hoặc Secrets nếu chạy 50 epoch, và gắn thêm Kaggle Dataset chứa `data/processed/vn6_coco` + `vn6_yolo`.)*
3. **Kéo kết quả từ Kaggle về máy Local & chạy lại `04e`**:
```powershell
kaggle kernels output <username>/vn-toll-04a-rfdetr -p build/kaggle_out/04a
# Copy thư mục runs/step5_training/* từ build/kaggle_out/04a/runs/step5_training/ vào runs/step5_training/
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04e_training_recipes_visual_comparison.ipynb
```
Khi có đủ file `run_summary.json` gắn `hardware_profile = "kaggle_t4x2"`, Notebook `04e` và Biểu đồ `step5_03` sẽ tự động vẽ cột so sánh **Local RTX 5060 vs Kaggle T4 x2** cạnh nhau!
