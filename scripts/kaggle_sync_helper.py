"""Trợ lý đóng gói mã nguồn gọn nhẹ để đồng bộ từ VS Code lên Kaggle (T4 x2).

Script này KHÔNG bao gồm trọng số nặng (*.pt, *.onnx), video hay data/raw/.
Nó tạo ra 2 thư mục sạch sẵn sàng đẩy lên Kaggle qua Kaggle CLI:
1. `<output_dir>/code_dataset/`: chứa `src/vn_traffic/`, `configs/`, `requirements-kaggle-t4.txt`
   và file `dataset-metadata.json`.
2. `<output_dir>/kernel/`: chứa bản sao notebook đích và file `kernel-metadata.json`
   đã bật GPU (`enable_gpu: true`) kèm gắn dataset mã nguồn ở trên.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from vn_traffic.config import get_project_root

IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".env",
    ".env.*",
    "kaggle.json",
    "access_token",
    "*.key",
    "*.pem",
    "*.sqlite*",
    "*.db",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.engine",
    "*.mp4",
    "*.avi",
    "*.mkv",
)


def ensure_inside_root(path: Path, project_root: Path, label: str) -> Path:
    """Bảo đảm đường dẫn đích/nguồn nằm chặt bên trong `project_root` trước khi xóa/chép."""
    resolved_root = project_root.resolve()
    resolved_path = path.resolve()
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise ValueError(
            f"Từ chối thao tác: {label} ('{resolved_path}') phải nằm bên trong thư mục dự án '{resolved_root}'."
        )
    return resolved_path


def resolve_kaggle_username(cli_username: str | None) -> str:
    """Lấy Kaggle username từ tham số CLI, biến môi trường, hoặc `~/.kaggle/kaggle.json`."""
    if cli_username:
        return cli_username.strip()

    env_user = os.environ.get("KAGGLE_USERNAME")
    if env_user:
        return env_user.strip()

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        data = json.loads(kaggle_json.read_text(encoding="utf-8"))
        if data.get("username"):
            return str(data["username"]).strip()

    return "your-kaggle-username"


def prepare_dataset_bundle(
    project_root: Path,
    bundle_dir: Path,
    username: str,
    dataset_slug: str,
) -> Path:
    """Đóng gói `src/vn_traffic`, `configs`, `requirements-kaggle-t4.txt` thành Kaggle Dataset."""
    safe_root = project_root.resolve()
    safe_bundle_dir = ensure_inside_root(bundle_dir, safe_root, "output bundle_dir")

    if safe_bundle_dir.exists():
        shutil.rmtree(safe_bundle_dir)
    safe_bundle_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(safe_root / "src" / "vn_traffic", safe_bundle_dir / "src" / "vn_traffic", ignore=IGNORE_PATTERNS)
    shutil.copytree(safe_root / "configs", safe_bundle_dir / "configs", ignore=IGNORE_PATTERNS)
    shutil.copy2(safe_root / "requirements-kaggle-t4.txt", safe_bundle_dir / "requirements-kaggle-t4.txt")
    shutil.copy2(safe_root / "pyproject.toml", safe_bundle_dir / "pyproject.toml")

    metadata = {
        "title": "VN Toll Vehicle Counting Core Code",
        "id": f"{username}/{dataset_slug}",
        "licenses": [{"name": "Apache-2.0"}],
    }
    (safe_bundle_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return safe_bundle_dir


def prepare_kernel_bundle(
    project_root: Path,
    kernel_dir: Path,
    notebook_rel_path: str,
    username: str,
    dataset_slug: str,
    kernel_slug: str,
) -> Path:
    """Đóng gói Notebook và sinh `kernel-metadata.json` chạy trên Kaggle GPU (tránh P100)."""
    safe_root = project_root.resolve()
    safe_kernel_dir = ensure_inside_root(kernel_dir, safe_root, "output kernel_dir")
    src_nb = ensure_inside_root(safe_root / notebook_rel_path, safe_root, "notebook")
    if not src_nb.is_file():
        raise FileNotFoundError(f"Không tìm thấy notebook: {src_nb}")

    if safe_kernel_dir.exists():
        shutil.rmtree(safe_kernel_dir)
    safe_kernel_dir.mkdir(parents=True, exist_ok=True)

    dst_nb = safe_kernel_dir / src_nb.name
    shutil.copy2(src_nb, dst_nb)

    aligned_title = " ".join(
        part.capitalize() if not part.isdigit() else part
        for part in kernel_slug.split("-")
        if part
    ) or kernel_slug

    metadata = {
        "id": f"{username}/{kernel_slug}",
        "title": aligned_title,
        "code_file": src_nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [f"{username}/{dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (safe_kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return safe_kernel_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuẩn bị bundle Kaggle Dataset & Kernel gọn nhẹ từ workspace VS Code."
    )
    parser.add_argument("--username", default=None, help="Kaggle username (mặc định đọc từ kaggle.json)")
    parser.add_argument("--dataset-slug", default="vn-toll-vehicle-counting-core", help="Slug Kaggle dataset mã nguồn")
    parser.add_argument("--kernel-slug", default="vn-toll-00-smoke-test", help="Slug Kaggle kernel")
    parser.add_argument(
        "--notebook",
        default="notebooks/00_env_hardware_and_4model_smoke_test.ipynb",
        help="Đường dẫn tương đối tới file .ipynb muốn đẩy lên Kaggle",
    )
    parser.add_argument(
        "--output-dir",
        default="build/kaggle_bundle",
        help="Thư mục xuất bundle tạm (đã gitignored)",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "dataset", "kernel"],
        default="all",
        help="Chọn thành phần cần đóng gói",
    )
    args = parser.parse_args()

    root = get_project_root().resolve()
    username = resolve_kaggle_username(args.username)
    out_root = ensure_inside_root(root / args.output_dir, root, "--output-dir")
    ensure_inside_root(root / args.notebook, root, "--notebook")

    print(f"Project root : {root}")
    print(f"Kaggle user  : {username}")

    if args.mode in ("all", "dataset"):
        ds_dir = prepare_dataset_bundle(
            project_root=root,
            bundle_dir=out_root / "code_dataset",
            username=username,
            dataset_slug=args.dataset_slug,
        )
        print(f"[OK] Dataset bundle: {ds_dir}")
        print(f"     -> Tao lan dau : kaggle datasets create -p \"{ds_dir}\" --dir-mode zip")
        print(f"     -> Cap nhat moi : kaggle datasets version -p \"{ds_dir}\" -m \"sync src & configs\" --dir-mode zip")

    if args.mode in ("all", "kernel"):
        kn_dir = prepare_kernel_bundle(
            project_root=root,
            kernel_dir=out_root / "kernel",
            notebook_rel_path=args.notebook,
            username=username,
            dataset_slug=args.dataset_slug,
            kernel_slug=args.kernel_slug,
        )
        print(f"[OK] Kernel bundle : {kn_dir}")
        print(f"     -> Push notebook : kaggle kernels push -p \"{kn_dir}\"")
        print("     -> LUU Y KAGGLE UI: Trong Kernel Settings, hay chon Accelerator = 'GPU T4 x2' (TUYET DOI TRANH P100).")


if __name__ == "__main__":
    main()
