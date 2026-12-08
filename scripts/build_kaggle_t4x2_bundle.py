"""Sinh bộ đóng gói Kaggle T4 x2 (sm_75, FP16, Effective Batch = 16) sẵn sàng đẩy CLI.

Tái sử dụng `prepare_dataset_bundle` và `prepare_kernel_bundle` từ
`scripts/kaggle_sync_helper.py` để đảm bảo không trùng lặp logic lọc secret
và kiểm tra biên thư mục dự án (`ensure_inside_root`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

for candidate_path in (str(SRC_DIR), str(SCRIPT_DIR)):
    if candidate_path not in sys.path:
        sys.path.insert(0, candidate_path)

from kaggle_sync_helper import (  # noqa: E402
    IGNORE_PATTERNS,
    ensure_inside_root,
    prepare_dataset_bundle,
    prepare_kernel_bundle,
)

from vn_traffic.config import get_project_root  # noqa: E402

DEFAULT_KAGGLE_USERNAME = "dzyuu1612"
DEFAULT_DATASET_SLUG = "vn-toll-vehicle-counting-code"
DEFAULT_OUTPUT_DIR = "build/kaggle_t4x2_bundle"

DATASET_EXTRA_SCRIPTS: tuple[str, ...] = (
    "scripts/prepare_pilot_vn6_dataset.py",
    "scripts/run_phase2_deep_training.py",
    "scripts/sync_pilot_weights.py",
)

KAGGLE_KERNEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("00_env_smoke", "notebooks/00_env_hardware_and_4model_smoke_test.ipynb", "vn-toll-00-env-smoke"),
    ("04a_rf_detr", "notebooks/04a_train_rf_detr.ipynb", "vn-toll-04a-rf-detr"),
    ("04b_d_fine", "notebooks/04b_train_dfine.ipynb", "vn-toll-04b-d-fine"),
    ("04c_rt_detr_v2", "notebooks/04c_train_rtdetrv2.ipynb", "vn-toll-04c-rt-detr-v2"),
    ("04d_yolo26", "notebooks/04d_train_yolo26.ipynb", "vn-toll-04d-yolo26"),
    ("04e_compare", "notebooks/04e_training_recipes_visual_comparison.ipynb", "vn-toll-04e-compare"),
    ("05_benchmark", "notebooks/05_unified_4model_benchmark_cpu_gpu.ipynb", "vn-toll-05-benchmark"),
    ("06_excel_report", "notebooks/06_metrics_charts_and_excel_report.ipynb", "vn-toll-06-excel-report"),
)

FORBIDDEN_SECRET_NAMES: frozenset[str] = frozenset({".env", "kaggle.json", "access_token"})
FORBIDDEN_SECRET_SUFFIXES: frozenset[str] = frozenset({".key", ".pem"})


def _copy_extra_dataset_scripts(
    project_root: Path,
    dataset_dir: Path,
    script_rel_paths: tuple[str, ...],
) -> list[Path]:
    """Sao chép các script Phase 2 vào `dataset/scripts/` với kiểm tra path & IGNORE_PATTERNS."""
    copied: list[Path] = []
    for rel_str in script_rel_paths:
        src_file = ensure_inside_root(project_root / rel_str, project_root, "dataset script")
        if not src_file.is_file():
            raise FileNotFoundError(f"Không tìm thấy script cần đóng gói: {src_file}")
        if src_file.name in IGNORE_PATTERNS(str(src_file.parent), [src_file.name]):
            raise ValueError(f"File bị chặn bởi IGNORE_PATTERNS: {src_file.name}")

        dst_file = ensure_inside_root(dataset_dir / rel_str, dataset_dir, "dataset target script")
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        copied.append(dst_file)
    return copied


def _render_readme_kaggle_push(username: str, dataset_slug: str) -> str:
    """Sinh hướng dẫn 4 bước đẩy dataset và 8 kernel lên Kaggle T4 x2 (30-50 epochs)."""
    dataset_ref = f"{username}/{dataset_slug}"
    kernel_push_lines = "\n".join(
        f'kaggle kernels push -p "build/kaggle_t4x2_bundle/kernels/{folder}"'
        for folder, _, _ in KAGGLE_KERNEL_SPECS
    )
    return f"""# Hướng Dẫn Đẩy & Chạy Huấn Luyện Production `30–50` Epochs Trên Kaggle `T4 x2`

> **Phần cứng bắt buộc:** `GPU T4 x2` (`sm_75`, `15GB x 2 VRAM`, `FP16`, `Effective Batch Size = 16`).  
> **TUYỆT ĐỐI TRÁNH:** `GPU P100` (`sm_60`) vì không tương thích stack PyTorch / kernel hiện đại.

---

## Bước 1 — Xác thực Kaggle CLI (1 lần duy nhất)

Đặt token Kaggle tại `%USERPROFILE%\\.kaggle\\kaggle.json` (Windows) hoặc `~/.kaggle/kaggle.json` (Linux/macOS), hoặc export `KAGGLE_USERNAME` + `KAGGLE_KEY` / `KAGGLE_API_TOKEN`.

```powershell
kaggle --version
```

---

## Bước 2 — Đẩy Code Dataset Lên Kaggle (`{dataset_ref}`)

Bundle sạch chỉ chứa `src/vn_traffic/`, `configs/`, `scripts/{{prepare_pilot_vn6_dataset,run_phase2_deep_training,sync_pilot_weights}}.py`, `requirements-kaggle-t4.txt`, và `pyproject.toml` (0 secret, 0 trọng số nặng).

```powershell
# Lần đầu tạo dataset trên Kaggle:
kaggle datasets create -p "build/kaggle_t4x2_bundle/dataset" --dir-mode zip

# Các lần cập nhật mã nguồn / configs tiếp theo:
kaggle datasets version -p "build/kaggle_t4x2_bundle/dataset" -m "sync phase2 vn-toll core code" --dir-mode zip
```

---

## Bước 3 — Push 8 Kaggle Kernels & Bật Chế Độ Full Training (`30–50` Epochs)

Mỗi kernel trong `build/kaggle_t4x2_bundle/kernels/*/` đã cài sẵn:
- `enable_gpu: true`, `enable_internet: true`, `is_private: true`
- `dataset_sources: ["{dataset_ref}"]`

```powershell
# Đẩy tuần tự (bắt đầu từ 00_env_smoke để kiểm tra môi trường T4 x2):
{kernel_push_lines}
```

### Cấu hình chạy `30–50` Epochs (`SMOKE_MODE=False`) trên Kaggle T4 x2

1. Trong Kaggle Notebook Settings, chọn **Accelerator = `GPU T4 x2`**.
2. Để chạy toàn bộ `50` epochs trên các notebook `04a`–`04d`, đặt biến môi trường ngay cell đầu tiên trước khi chạy:
   ```python
   import os
   os.environ["VN_TRAFFIC_TRAIN_MODE"] = "full"  # ép SMOKE_MODE=False (epochs=50, full_seeds)
   ```
3. Hoặc chạy trực tiếp script Phase 2 trên Kaggle Terminal / Notebook Cell với profile `kaggle_t4x2` (`Effective Batch Size = 16`):
   ```bash
   pip install -q -r /kaggle/input/{dataset_slug}/requirements-kaggle-t4.txt
   python /kaggle/input/{dataset_slug}/scripts/prepare_pilot_vn6_dataset.py
   # Huấn luyện 30-50 epochs (--epochs 30-50 / chỉnh Phase2RunSpec hoặc SMOKE_MODE=False):
   python /kaggle/input/{dataset_slug}/scripts/run_phase2_deep_training.py --hardware-profile kaggle_t4x2
   python /kaggle/input/{dataset_slug}/scripts/sync_pilot_weights.py
   ```
   *(Lưu ý: với `30–50` epochs theo `configs/hardware_profiles.yaml` (`epochs: 50`, `SMOKE_MODE=False`), có thể chạy `epochs=30` cho bản pilot nhanh hoặc `epochs=50` cho bản Production cuối bằng `VN_TRAFFIC_TRAIN_MODE=full` trên `04a`–`04d`).*

---

## Bước 4 — Theo Dõi & Kéo Trọng Số / Báo Cáo Về Local

```powershell
# Kiểm tra trạng thái từng kernel:
kaggle kernels status {username}/vn-toll-04c-rt-detr-v2
kaggle kernels status {username}/vn-toll-04a-rf-detr
kaggle kernels status {username}/vn-toll-04b-d-fine
kaggle kernels status {username}/vn-toll-04d-yolo26

# Tải output (checkpoints, JSON reports, biểu đồ, Excel 7-sheet) về máy:
kaggle kernels output {username}/vn-toll-04c-rt-detr-v2 -p reports/kaggle_outputs/04c_rt_detr_v2
kaggle kernels output {username}/vn-toll-06-excel-report -p reports/kaggle_outputs/06_excel_report

# Sau khi chép checkpoint về runs/step5_training/, đồng bộ lại weights/pilot_vn6/manifest.json:
uv run python scripts/sync_pilot_weights.py
```
"""


def verify_bundle_clean_and_valid(
    out_root: Path,
    expected_dataset_ref: str,
) -> dict[str, Any]:
    """Xác minh toàn bộ JSON metadata hợp lệ và KHÔNG có secret file trong bundle."""
    secret_hits: list[str] = []
    for item in out_root.rglob("*"):
        if not item.is_file():
            continue
        name = item.name
        if (
            name in FORBIDDEN_SECRET_NAMES
            or name.startswith(".env.")
            or item.suffix.lower() in FORBIDDEN_SECRET_SUFFIXES
        ):
            secret_hits.append(item.relative_to(out_root).as_posix())

    if secret_hits:
        raise RuntimeError(f"Phát hiện file nhạy cảm trong bundle: {secret_hits}")

    ds_meta_path = out_root / "dataset" / "dataset-metadata.json"
    ds_meta = json.loads(ds_meta_path.read_text(encoding="utf-8"))
    if ds_meta.get("id") != expected_dataset_ref:
        raise RuntimeError(
            f"dataset-metadata.json id='{ds_meta.get('id')}' != '{expected_dataset_ref}'"
        )

    verified_kernels: list[str] = []
    for folder, src_nb_rel, _ in KAGGLE_KERNEL_SPECS:
        k_dir = out_root / "kernels" / folder
        meta_path = k_dir / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta.get("enable_gpu") is True, f"{meta_path}: enable_gpu != True"
        assert meta.get("enable_internet") is True, f"{meta_path}: enable_internet != True"
        assert meta.get("is_private") is True, f"{meta_path}: is_private != True"
        assert meta.get("dataset_sources") == [expected_dataset_ref], (
            f"{meta_path}: dataset_sources={meta.get('dataset_sources')}"
        )
        nb_file = k_dir / Path(src_nb_rel).name
        if not nb_file.is_file():
            raise FileNotFoundError(f"Thiếu notebook trong kernel bundle: {nb_file}")
        verified_kernels.append(folder)

    return {
        "dataset_id": ds_meta["id"],
        "kernels_verified": verified_kernels,
        "secret_hits": secret_hits,
    }


def build_kaggle_t4x2_bundle(
    project_root: Path,
    output_dir: Path,
    username: str = DEFAULT_KAGGLE_USERNAME,
    dataset_slug: str = DEFAULT_DATASET_SLUG,
) -> dict[str, Any]:
    """Tạo toàn bộ staging bundle `build/kaggle_t4x2_bundle/` cho Kaggle T4 x2."""
    safe_root = project_root.resolve()
    safe_out = ensure_inside_root(output_dir, safe_root, "kaggle_t4x2_bundle output_dir")

    dataset_dir = safe_out / "dataset"
    prepare_dataset_bundle(
        project_root=safe_root,
        bundle_dir=dataset_dir,
        username=username,
        dataset_slug=dataset_slug,
    )
    copied_scripts = _copy_extra_dataset_scripts(safe_root, dataset_dir, DATASET_EXTRA_SCRIPTS)

    kernels_root = safe_out / "kernels"
    kernels_root.mkdir(parents=True, exist_ok=True)
    built_kernels: list[Path] = []
    for folder, nb_rel, kernel_slug in KAGGLE_KERNEL_SPECS:
        k_dir = prepare_kernel_bundle(
            project_root=safe_root,
            kernel_dir=kernels_root / folder,
            notebook_rel_path=nb_rel,
            username=username,
            dataset_slug=dataset_slug,
            kernel_slug=kernel_slug,
        )
        built_kernels.append(k_dir)

    readme_path = safe_out / "README_KAGGLE_PUSH.md"
    readme_path.write_text(
        _render_readme_kaggle_push(username=username, dataset_slug=dataset_slug),
        encoding="utf-8",
    )

    verification = verify_bundle_clean_and_valid(
        out_root=safe_out,
        expected_dataset_ref=f"{username}/{dataset_slug}",
    )
    return {
        "output_dir": str(safe_out),
        "dataset_dir": str(dataset_dir),
        "copied_scripts": [p.relative_to(dataset_dir).as_posix() for p in copied_scripts],
        "kernels": [p.name for p in built_kernels],
        "readme_path": str(readme_path),
        "verification": verification,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sinh staging bundle Kaggle T4 x2 (dataset + 8 kernels + README_KAGGLE_PUSH.md)."
    )
    parser.add_argument(
        "--username",
        default=DEFAULT_KAGGLE_USERNAME,
        help=f"Kaggle username (mặc định: {DEFAULT_KAGGLE_USERNAME})",
    )
    parser.add_argument(
        "--dataset-slug",
        default=DEFAULT_DATASET_SLUG,
        help=f"Kaggle dataset slug (mặc định: {DEFAULT_DATASET_SLUG})",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Thư mục đầu ra tương đối (mặc định: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()

    root = get_project_root().resolve()
    summary = build_kaggle_t4x2_bundle(
        project_root=root,
        output_dir=root / args.output_dir,
        username=args.username.strip(),
        dataset_slug=args.dataset_slug.strip(),
    )
    print(f"[OK] Kaggle T4 x2 bundle: {summary['output_dir']}")
    print(f"     Dataset ID : {summary['verification']['dataset_id']}")
    print(f"     Extra files: {', '.join(summary['copied_scripts'])}")
    print(f"     Kernels ({len(summary['kernels'])}): {', '.join(summary['kernels'])}")
    print(f"     Push guide : {summary['readme_path']}")
    print(f"     Secrets    : {len(summary['verification']['secret_hits'])} found (CLEAN)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
