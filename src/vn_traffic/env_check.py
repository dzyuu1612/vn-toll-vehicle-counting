"""Công cụ chẩn đoán môi trường, phần cứng CUDA (`sm_120`/`sm_75`), và smoke-test export.

Module này được gọi trực tiếp trong Notebook 00 và bộ unit test Step 2 để xác minh:
1. Python, CPU, RAM và PyTorch CUDA + khả năng chạy thực tế nhân ma trận GPU (matmul test).
2. Sự sẵn sàng của 4 họ mô hình (`rfdetr`, `transformers`, `ultralytics`, `supervision`) và runtime.
3. Kết nối Kaggle API (`~/.kaggle/kaggle.json` hoặc biến môi trường).
4. Chu trình PyTorch -> ONNX -> ONNX Runtime (CPU) -> OpenVINO (CPU) hoạt động thông suốt.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any


def _get_total_ram_gb() -> float | None:
    """Đọc tổng dung lượng RAM hệ thống (GB) không phụ thuộc gói ngoài."""
    try:
        import psutil  # type: ignore[import-not-found]

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except ImportError:
        pass

    if sys.platform.startswith("win"):
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = _MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):  # type: ignore[attr-defined]
            return round(mem.ullTotalPhys / (1024**3), 2)
    elif Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024**2), 2)
    return None


def check_system_and_python() -> dict[str, Any]:
    """Kiểm tra phiên bản Python, OS, số luồng CPU và dung lượng RAM."""
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_cores_logical": os.cpu_count(),
        "ram_total_gb": _get_total_ram_gb(),
    }


def check_torch_and_cuda() -> dict[str, Any]:
    """Kiểm tra PyTorch, CUDA version, Compute Capability và chạy thực nghiệm matmul GPU."""
    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_version": None,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "matmul_kernel_test": "SKIPPED",
        "warnings": [],
    }

    try:
        import torch
    except ImportError as exc:
        info["error"] = f"Chưa cài PyTorch: {exc}"
        return info

    info["torch_installed"] = True
    info["torch_version"] = torch.__version__
    info["cuda_version"] = torch.version.cuda
    info["cuda_available"] = bool(torch.cuda.is_available())

    if not torch.cuda.is_available():
        info["warnings"].append("torch.cuda.is_available() == False; đang chạy trên CPU.")
        return info

    device_count = torch.cuda.device_count()
    info["device_count"] = device_count
    for idx in range(device_count):
        props = torch.cuda.get_device_properties(idx)
        cap = (props.major, props.minor)
        vram_gb = round(props.total_memory / (1024**3), 2)
        info["devices"].append(
            {
                "index": idx,
                "name": props.name,
                "compute_capability": f"sm_{props.major}{props.minor}",
                "capability_tuple": list(cap),
                "vram_gb": vram_gb,
            }
        )
        if cap == (6, 0):
            info["warnings"].append(
                "CẢNH BÁO: Phát hiện GPU P100 (sm_60). Hãy đổi sang Kaggle T4 x2 (sm_75)!"
            )

    # Chạy phép nhân ma trận thật trên GPU để bắt lỗi thiếu kernel sm_120 (RTX 5060 Blackwell)
    try:
        a = torch.randn((128, 128), device="cuda", dtype=torch.float32)
        b = torch.randn((128, 128), device="cuda", dtype=torch.float32)
        c = a @ b
        torch.cuda.synchronize()
        checksum = float(c.sum().item())
        info["matmul_kernel_test"] = "PASS"
        info["matmul_checksum"] = round(checksum, 4)
    except Exception as exc:  # noqa: BLE001
        info["matmul_kernel_test"] = "FAIL"
        info["matmul_error"] = str(exc)

    return info


def check_packages(
    package_names: tuple[str, ...] = (
        "ultralytics",
        "rfdetr",
        "transformers",
        "supervision",
        "trackers",
        "onnxruntime",
        "openvino",
        "tensorrt",
        "pydantic",
        "yaml",
    ),
) -> dict[str, dict[str, Any]]:
    """Kiểm tra import và phiên bản các thư viện lõi (bao gồm optional `tensorrt`)."""
    results: dict[str, dict[str, Any]] = {}
    dist_aliases = {"yaml": "PyYAML"}

    for pkg in package_names:
        entry: dict[str, Any] = {"installed": False, "version": None, "error": None}
        try:
            mod = importlib.import_module(pkg)
            entry["installed"] = True
            dist_name = dist_aliases.get(pkg, pkg)
            try:
                entry["version"] = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                entry["version"] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            entry["error"] = str(exc)
        results[pkg] = entry
    return results


def check_kaggle_credentials() -> dict[str, Any]:
    """Kiểm tra chứng thực Kaggle API (cả chuẩn legacy lẫn `KAGGLE_API_TOKEN`/`access_token`)."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    access_token_file = kaggle_dir / "access_token"

    has_kaggle_json = kaggle_json.is_file()
    has_access_token_file = access_token_file.is_file()
    has_legacy_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    has_api_token_env = bool(os.environ.get("KAGGLE_API_TOKEN"))

    return {
        "configured": any(
            (has_kaggle_json, has_access_token_file, has_legacy_env, has_api_token_env)
        ),
        "kaggle_json_exists": has_kaggle_json,
        "kaggle_json_path": str(kaggle_json),
        "access_token_exists": has_access_token_file,
        "access_token_path": str(access_token_file),
        "legacy_env_vars_set": has_legacy_env,
        "api_token_env_set": has_api_token_env,
        "running_on_kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")),
    }


def check_4model_and_tracker_apis(tracker_cfg: Any | None = None) -> dict[str, dict[str, Any]]:
    """Kiểm chứng offline kiến trúc 4 họ mô hình + `trackers.ByteTrackTracker` (không tải weights).

    Đảm bảo không có false-green: mỗi mô hình đều phải import và khởi tạo cấu trúc
    mạng/cấu hình thật, còn tracker phải chạy `.update(sv.Detections)` thành công.
    """
    results: dict[str, dict[str, Any]] = {}

    # 1. RF-DETR
    try:
        from rfdetr import RFDETRNano, RFDETRSmall  # noqa: F401
        from rfdetr.config import RFDETRNanoConfig

        cfg = RFDETRNanoConfig(resolution=640, num_classes=6)
        results["rf_detr"] = {
            "status": "PASS",
            "config_class": type(cfg).__name__,
            "resolution": cfg.resolution,
            "num_classes": cfg.num_classes,
        }
    except Exception as exc:  # noqa: BLE001
        results["rf_detr"] = {"status": "FAIL", "error": str(exc)}

    # 2. D-FINE (HuggingFace transformers)
    try:
        from transformers import DFineConfig, DFineForObjectDetection

        cfg = DFineConfig(num_labels=6)
        model = DFineForObjectDetection(cfg)
        results["d_fine"] = {
            "status": "PASS",
            "model_class": type(model).__name__,
            "num_labels": model.config.num_labels,
        }
    except Exception as exc:  # noqa: BLE001
        results["d_fine"] = {"status": "FAIL", "error": str(exc)}

    # 3. RT-DETRv2 (HuggingFace transformers)
    try:
        from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection

        cfg = RTDetrV2Config(num_labels=6)
        model = RTDetrV2ForObjectDetection(cfg)
        results["rt_detr_v2"] = {
            "status": "PASS",
            "model_class": type(model).__name__,
            "num_labels": model.config.num_labels,
        }
    except Exception as exc:  # noqa: BLE001
        results["rt_detr_v2"] = {"status": "FAIL", "error": str(exc)}

    # 4. YOLO26 (Ultralytics YAML architecture)
    try:
        from ultralytics import YOLO

        model = YOLO("yolo26n.yaml")
        results["yolo26"] = {
            "status": "PASS",
            "model_class": type(model.model).__name__,
            "task": model.task,
        }
    except Exception as exc:  # noqa: BLE001
        results["yolo26"] = {"status": "FAIL", "error": str(exc)}

    # 5. ByteTrackTracker (Roboflow `trackers`, Apache-2.0) + supervision.Detections
    try:
        import numpy as np
        import supervision as sv
        from trackers import ByteTrackTracker

        kwargs = (
            tracker_cfg.to_bytetrack_kwargs()
            if tracker_cfg is not None and hasattr(tracker_cfg, "to_bytetrack_kwargs")
            else {
                "lost_track_buffer": 30,
                "frame_rate": 25.0,
                "track_activation_threshold": 0.25,
                "minimum_consecutive_frames": 2,
                "minimum_iou_threshold": 0.20,
                "high_conf_det_threshold": 0.50,
            }
        )
        tracker = ByteTrackTracker(**kwargs)
        dummy_det = sv.Detections(
            xyxy=np.array([[100.0, 100.0, 220.0, 220.0]], dtype=np.float32),
            confidence=np.array([0.90], dtype=np.float32),
            class_id=np.array([0], dtype=int),
        )
        tracked = tracker.update(dummy_det)
        assert isinstance(tracked, sv.Detections)
        assert tracked.tracker_id is not None
        results["tracker"] = {
            "status": "PASS",
            "tracker_class": type(tracker).__name__,
            "supervision_version": sv.__version__,
            "output_len": len(tracked),
        }
    except Exception as exc:  # noqa: BLE001
        results["tracker"] = {"status": "FAIL", "error": str(exc)}

    return results


def run_onnx_openvino_smoke_test(tmp_dir: str | Path) -> dict[str, Any]:
    """Chạy kiểm chứng end-to-end: PyTorch -> ONNX -> ONNX Runtime (CPU) -> OpenVINO (CPU).

    Sử dụng một mạng CNN gọn nhẹ mô phỏng input ảnh `(1, 3, 256, 256)` và xuất vector
    6 lớp để kiểm tra khả năng xuất đồ thị và suy luận CPU không phụ thuộc tải weights lớn.
    """
    import numpy as np
    import torch
    import torch.nn as nn

    work_dir = Path(tmp_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = work_dir / "smoke_vn6_dummy.onnx"

    class _DummyVN6DetectorHead(nn.Module):
        def __init__(self, num_classes: int = 6) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(8, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    torch.manual_seed(42)
    model = _DummyVN6DetectorHead(num_classes=6).eval()
    dummy_input = torch.randn((1, 3, 256, 256), dtype=torch.float32)

    with torch.no_grad():
        pt_out = model(dummy_input).cpu().numpy()

    # 1. Export ONNX (ưu tiên opset 17; truyền dynamo=False nếu PyTorch >= 2.6 hỗ trợ tham số này)
    export_kwargs: dict[str, Any] = {
        "input_names": ["images"],
        "output_names": ["logits"],
        "opset_version": 17,
    }
    try:
        torch.onnx.export(model, dummy_input, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(onnx_path), **export_kwargs)

    report: dict[str, Any] = {
        "onnx_exported": onnx_path.is_file(),
        "onnx_size_bytes": onnx_path.stat().st_size if onnx_path.is_file() else 0,
        "output_shape": list(pt_out.shape),
        "onnxruntime_cpu": {"status": "SKIPPED"},
        "openvino_cpu": {"status": "SKIPPED"},
    }

    input_np = dummy_input.cpu().numpy().astype(np.float32)

    # 2. Suy luận kiểm chứng trên ONNX Runtime (CPUExecutionProvider)
    try:
        import onnxruntime as ort

        t0 = time.perf_counter()
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["logits"], {"images": input_np})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        report["onnxruntime_cpu"] = {
            "status": "PASS",
            "latency_ms": round(latency_ms, 3),
            "max_abs_diff_vs_pytorch": round(max_diff, 7),
        }
    except Exception as exc:  # noqa: BLE001
        report["onnxruntime_cpu"] = {"status": "FAIL", "error": str(exc)}

    # 3. Suy luận kiểm chứng trên OpenVINO (CPU)
    try:
        import openvino as ov

        t0 = time.perf_counter()
        core = ov.Core()
        ov_model = core.read_model(str(onnx_path))
        compiled = core.compile_model(ov_model, device_name="CPU")
        ov_out = next(iter(compiled({"images": input_np}).values()))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        max_diff = float(np.max(np.abs(pt_out - ov_out)))
        report["openvino_cpu"] = {
            "status": "PASS",
            "latency_ms": round(latency_ms, 3),
            "max_abs_diff_vs_pytorch": round(max_diff, 7),
        }
    except Exception as exc:  # noqa: BLE001
        report["openvino_cpu"] = {"status": "FAIL", "error": str(exc)}

    return report


def run_full_env_diagnostics(
    tmp_dir: str | Path | None = None,
    include_model_apis: bool = False,
) -> dict[str, Any]:
    """Chạy toàn bộ chẩn đoán môi trường Step 2 và trả về dictionary báo cáo chuẩn."""
    from vn_traffic.config import detect_hardware_profile

    report: dict[str, Any] = {
        "detected_profile": detect_hardware_profile(),
        "system": check_system_and_python(),
        "pytorch_cuda": check_torch_and_cuda(),
        "packages": check_packages(),
        "kaggle_credentials": check_kaggle_credentials(),
    }
    if include_model_apis:
        report["model_api_smoke"] = check_4model_and_tracker_apis()
    if tmp_dir is not None:
        report["onnx_openvino_smoke"] = run_onnx_openvino_smoke_test(tmp_dir)
    return report
