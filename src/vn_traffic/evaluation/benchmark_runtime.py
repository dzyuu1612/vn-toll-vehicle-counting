"""Bộ đo hiệu năng phần cứng thật GPU PyTorch / ONNX Export / CPU ONNX Runtime / CPU OpenVINO / E2E Video.

Hỗ trợ cả 4 mô hình (`rf_detr`, `d_fine`, `rt_detr_v2`, `yolo26`):
- GPU PyTorch (`batch=1`, `torch.cuda.synchronize()`, đo Mean/P50/P95 ms, FPS, Peak VRAM MB).
- Export ONNX thực (`opset=17`, `batch=1`, `imgsz=640`) vào `weights/onnx_exports/`.
- CPU ONNX Runtime (`CPUExecutionProvider`, `intra_op_num_threads=4`, Mean/P50/P95 ms, FPS).
- CPU OpenVINO (`CPU`, ghim `INFERENCE_PRECISION_HINT="f32"` cho `rf_detr` theo `models_4way.yaml`).
- TensorRT GPU probe an toàn (không crash nếu chưa cài `tensorrt`).
- Live E2E Video Pipeline FPS (`StationCountingPipeline.run_on_video`).
- `compute_company_scorecard`: Bảng điểm trọng số phục vụ quyết định triển khai thương mại cho chú.
"""

from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import openvino as ov
import torch

from vn_traffic.config import ProjectConfigs, StationConfig, load_all_configs
from vn_traffic.detectors.adapters import create_detector, resolve_device
from vn_traffic.detectors.base import BaseDetector
from vn_traffic.tracking.pipeline import StationCountingPipeline
from vn_traffic.training.common import resolve_work_dir


def _count_params_millions(detector: BaseDetector, model_key: str) -> float:
    """Đếm chính xác số triệu tham số (`Params M`) từ module PyTorch gốc của từng họ mô hình."""
    module: torch.nn.Module | None = None
    if model_key == "yolo26":
        module = getattr(getattr(detector, "_model", None), "model", None)
    elif model_key == "rf_detr":
        ctx = getattr(getattr(detector, "_model", None), "model", None)
        module = getattr(ctx, "model", None)
    else:
        module = getattr(detector, "_model", None)

    if not isinstance(module, torch.nn.Module):
        return 0.0
    total = sum(p.numel() for p in module.parameters())
    return round(float(total) / 1e6, 2)


def _summarize_latencies_ms(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def _load_benchmark_frame(sample_video_path: Path | None, imgsz: int) -> np.ndarray:
    """Lấy 1 frame thật từ video mẫu (nếu có) hoặc tạo frame BGR chuẩn để benchmark batch=1."""
    if sample_video_path is not None and Path(sample_video_path).is_file():
        cap = cv2.VideoCapture(str(sample_video_path))
        if cap.isOpened():
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                return frame
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)


def _probe_tensorrt_status() -> str:
    """Kiểm tra TensorRT an toàn mà không yêu cầu GPU/TensorRT wheel phải được cài sẵn."""
    spec = importlib.util.find_spec("tensorrt")
    if spec is None:
        return "NOT_INSTALLED (install tensorrt extra on deployment target)"
    try:
        ver = importlib.metadata.version("tensorrt")
        return f"AVAILABLE (v{ver})"
    except importlib.metadata.PackageNotFoundError:
        return "AVAILABLE"


def _export_detector_to_onnx(
    detector: BaseDetector,
    model_key: str,
    variant: str,
    imgsz: int,
    onnx_dir: Path,
) -> Path:
    """Xuất mô hình thật sang ONNX `opset=17`, `batch=1`, kích thước `(imgsz, imgsz)`."""
    onnx_dir.mkdir(parents=True, exist_ok=True)
    target_path = onnx_dir / f"{model_key}_{variant}_{imgsz}.onnx"

    if model_key == "rf_detr":
        exported = detector._model.export(
            output_dir=str(onnx_dir),
            opset_version=17,
            shape=(imgsz, imgsz),
            batch_size=1,
            format="onnx",
            output_name=target_path.name,
            verbose=False,
        )
        exported_path = Path(exported)
        if exported_path.resolve() != target_path.resolve():
            shutil.move(str(exported_path), str(target_path))
        return target_path

    if model_key == "yolo26":
        exported = detector._model.export(
            format="onnx",
            imgsz=imgsz,
            opset=17,
            simplify=False,
            batch=1,
        )
        exported_path = Path(exported)
        if not exported_path.is_file():
            raise FileNotFoundError(f"Ultralytics export không tạo file tại: {exported_path}")
        if exported_path.resolve() != target_path.resolve():
            shutil.move(str(exported_path), str(target_path))
        return target_path

    if model_key in {"d_fine", "rt_detr_v2"}:
        hf_model = detector._model
        orig_device = next(hf_model.parameters()).device
        hf_model_cpu = hf_model.to("cpu").eval()
        dummy = torch.randn(1, 3, imgsz, imgsz, dtype=torch.float32)
        try:
            with torch.inference_mode():
                torch.onnx.export(
                    hf_model_cpu,
                    (dummy,),
                    str(target_path),
                    opset_version=17,
                    dynamo=False,
                    input_names=["pixel_values"],
                    output_names=["logits", "pred_boxes"],
                )
        finally:
            hf_model.to(orig_device)
        return target_path

    raise ValueError(f"Chưa hỗ trợ ONNX export cho model_key='{model_key}'.")


def _benchmark_cpu_onnxruntime(
    onnx_path: Path,
    intra_threads: int,
    inter_threads: int,
    warmup: int,
    iters: int,
    imgsz: int,
) -> dict[str, float]:
    """Đo độ trễ suy luận CPU batch=1 trên ONNX Runtime (`CPUExecutionProvider`)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(intra_threads))
    so.inter_op_num_threads = max(1, int(inter_threads))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    inp = sess.get_inputs()[0]
    shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in inp.shape]
    if len(shape) == 4 and (shape[2] == 1 or shape[3] == 1):
        shape = [1, 3, imgsz, imgsz]
    dummy = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
    feed = {inp.name: dummy}

    for _ in range(max(1, warmup)):
        sess.run(None, feed)

    latencies_ms: list[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        sess.run(None, feed)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return _summarize_latencies_ms(latencies_ms)


def _benchmark_cpu_openvino(
    onnx_path: Path,
    model_key: str,
    openvino_precision: str,
    warmup: int,
    iters: int,
    imgsz: int,
) -> dict[str, Any]:
    """Đo độ trễ suy luận CPU batch=1 trên OpenVINO (ghim `f32` cho `rf_detr`)."""
    core = ov.Core()
    ov_config: dict[str, str] = {}
    precision_hint = "default"
    if model_key == "rf_detr" or openvino_precision.strip().lower() in {"f32", "fp32", "float32"}:
        ov_config["INFERENCE_PRECISION_HINT"] = "f32"
        precision_hint = "f32"

    compiled = core.compile_model(str(onnx_path), "CPU", config=ov_config)
    infer_req = compiled.create_infer_request()
    inp_port = compiled.input(0)
    partial = inp_port.get_partial_shape()
    shape = [int(d.get_length()) if d.is_static else s for d, s in zip(partial, [1, 3, imgsz, imgsz], strict=False)]
    dummy = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)

    for _ in range(max(1, warmup)):
        infer_req.infer({0: dummy})

    latencies_ms: list[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        infer_req.infer({0: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = _summarize_latencies_ms(latencies_ms)
    stats["precision_hint"] = precision_hint
    return stats


def benchmark_single_model_runtime(
    model_key: str,
    variant: str = "nano",
    imgsz: int = 640,
    weights_override: str | None = None,
    coco_to_vn6: bool = True,
    onnx_dir: Path | None = None,
    gpu_warmup: int = 5,
    gpu_iters: int = 25,
    cpu_warmup: int = 3,
    cpu_iters: int = 10,
    sample_video_path: Path | None = None,
    e2e_frames: int = 60,
    station_cfg: StationConfig | None = None,
    configs: ProjectConfigs | None = None,
) -> dict[str, Any]:
    """Benchmark trọn gói 1 mô hình: Params, GPU PyTorch, ONNX Export, CPU ORT, CPU OpenVINO, TRT & E2E Video."""
    cfg = configs or load_all_configs()
    key = model_key.strip().lower()
    if key not in cfg.models.models:
        raise ValueError(f"model_key='{model_key}' không hợp lệ: {sorted(cfg.models.models)}")

    spec = cfg.models.models[key]
    station = station_cfg or cfg.station
    cpu_spec = cfg.hardware.cpu_inference_i7
    resolved_onnx_dir = (
        Path(onnx_dir)
        if onnx_dir is not None
        else (resolve_work_dir(cfg.root_dir) / "weights" / "onnx_exports")
    )
    resolved_onnx_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device("auto")
    detector: BaseDetector | None = None
    try:
        detector = create_detector(
            model_key=key,
            variant=variant,
            weights=weights_override,
            device=device,
            imgsz=imgsz,
            coco_to_vn6=coco_to_vn6,
            taxonomy=cfg.taxonomy,
            models_cfg=cfg.models,
        )
        params_m = _count_params_millions(detector, key)
        sample_frame = _load_benchmark_frame(sample_video_path, imgsz=imgsz)

        # 1) GPU PyTorch Latency & Peak VRAM (batch=1)
        gpu_result: dict[str, Any]
        if torch.cuda.is_available() and device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(max(1, gpu_warmup)):
                detector.predict(sample_frame, conf_threshold=0.25)
            torch.cuda.synchronize()

            gpu_latencies_ms: list[float] = []
            for _ in range(max(1, gpu_iters)):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                detector.predict(sample_frame, conf_threshold=0.25)
                torch.cuda.synchronize()
                gpu_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            gpu_stats = _summarize_latencies_ms(gpu_latencies_ms)
            gpu_result = {
                "status": "OK",
                "device_name": torch.cuda.get_device_name(0),
                "mean_ms": gpu_stats["mean_ms"],
                "p50_ms": gpu_stats["p50_ms"],
                "p95_ms": gpu_stats["p95_ms"],
                "fps": gpu_stats["fps"],
                "peak_vram_mb": round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2),
            }
        else:
            gpu_result = {
                "status": "UNAVAILABLE",
                "device_name": "CPU_ONLY",
                "mean_ms": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "fps": 0.0,
                "peak_vram_mb": 0.0,
            }

        # 2) Live E2E Video Pipeline FPS (trên thiết bị hiện tại trước khi đụng trạng thái export)
        e2e_result: dict[str, Any]
        if sample_video_path is not None and Path(sample_video_path).is_file() and e2e_frames > 0:
            pipeline = StationCountingPipeline(
                detector=detector,
                station_cfg=station,
                taxonomy=cfg.taxonomy,
            )
            vid_out = pipeline.run_on_video(
                video_path=sample_video_path,
                output_video_path=None,
                max_frames=e2e_frames,
                conf_threshold=0.25,
                show_progress=False,
            )
            e2e_result = {
                "status": "OK",
                "frames_processed": int(vid_out["total_frames_processed"]),
                "e2e_detector_fps": float(vid_out["avg_detector_fps"]),
                "e2e_pipeline_fps": float(vid_out["avg_e2e_fps"]),
                "elapsed_s": float(vid_out["elapsed_s"]),
                "total_counts": dict(vid_out["total_counts"]),
            }
        else:
            e2e_result = {
                "status": "SKIPPED",
                "frames_processed": 0,
                "e2e_detector_fps": 0.0,
                "e2e_pipeline_fps": 0.0,
                "elapsed_s": 0.0,
                "total_counts": {},
            }

        # 3) Real ONNX Export + CPU ONNX Runtime + CPU OpenVINO
        onnx_export_status = "OK"
        onnx_size_mb = 0.0
        onnx_path_str = ""
        cpu_ort_stats: dict[str, Any] = {
            "cpu_ort_mean_ms": 0.0,
            "cpu_ort_p50_ms": 0.0,
            "cpu_ort_p95_ms": 0.0,
            "cpu_ort_fps": 0.0,
        }
        cpu_ov_stats: dict[str, Any] = {
            "cpu_openvino_mean_ms": 0.0,
            "cpu_openvino_p50_ms": 0.0,
            "cpu_openvino_p95_ms": 0.0,
            "cpu_openvino_fps": 0.0,
            "cpu_openvino_precision_hint": spec.export.openvino_precision,
        }

        try:
            onnx_path = _export_detector_to_onnx(
                detector=detector,
                model_key=key,
                variant=variant,
                imgsz=imgsz,
                onnx_dir=resolved_onnx_dir,
            )
            onnx_path_str = str(onnx_path)
            onnx_size_mb = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2)

            ort_res = _benchmark_cpu_onnxruntime(
                onnx_path=onnx_path,
                intra_threads=cpu_spec.intra_op_num_threads,
                inter_threads=cpu_spec.inter_op_num_threads,
                warmup=cpu_warmup,
                iters=cpu_iters,
                imgsz=imgsz,
            )
            cpu_ort_stats = {
                "cpu_ort_mean_ms": ort_res["mean_ms"],
                "cpu_ort_p50_ms": ort_res["p50_ms"],
                "cpu_ort_p95_ms": ort_res["p95_ms"],
                "cpu_ort_fps": ort_res["fps"],
            }

            ov_res = _benchmark_cpu_openvino(
                onnx_path=onnx_path,
                model_key=key,
                openvino_precision=spec.export.openvino_precision,
                warmup=cpu_warmup,
                iters=cpu_iters,
                imgsz=imgsz,
            )
            cpu_ov_stats = {
                "cpu_openvino_mean_ms": ov_res["mean_ms"],
                "cpu_openvino_p50_ms": ov_res["p50_ms"],
                "cpu_openvino_p95_ms": ov_res["p95_ms"],
                "cpu_openvino_fps": ov_res["fps"],
                "cpu_openvino_precision_hint": ov_res["precision_hint"],
            }
        except Exception as exc:
            onnx_export_status = f"FAILED: {type(exc).__name__}: {exc}"
    finally:
        if detector is not None:
            del detector
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "model_key": key,
        "display_name": spec.display_name,
        "family": spec.family,
        "variant": variant,
        "imgsz": int(imgsz),
        "license": spec.license,
        "commercial_safe": bool(spec.commercial_safe),
        "params_m": params_m,
        "onnx_export_status": onnx_export_status,
        "onnx_path": onnx_path_str,
        "onnx_size_mb": onnx_size_mb,
        "gpu_pytorch": gpu_result,
        "gpu_fps": float(gpu_result["fps"]),
        "gpu_mean_ms": float(gpu_result["mean_ms"]),
        "gpu_p95_ms": float(gpu_result["p95_ms"]),
        "peak_vram_mb": float(gpu_result["peak_vram_mb"]),
        **cpu_ort_stats,
        **cpu_ov_stats,
        "cpu_intra_op_threads": int(cpu_spec.intra_op_num_threads),
        "tensorrt_probe": _probe_tensorrt_status(),
        "e2e_video": e2e_result,
        "e2e_detector_fps": float(e2e_result["e2e_detector_fps"]),
        "e2e_pipeline_fps": float(e2e_result["e2e_pipeline_fps"]),
    }


def compute_company_scorecard(model_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tính bảng điểm trọng số (Accuracy 35%, Counting 25%, Speed 25%, License 15%) & gắn hạng khuyến nghị."""
    if not model_records:
        return []

    def _get_nested(rec: dict[str, Any], section: str, field: str, fallback: float = 0.0) -> float:
        if field in rec and rec[field] is not None:
            return float(rec[field])
        sec = rec.get(section) or {}
        return float(sec.get(field, fallback) or fallback)

    gpu_fps_vals = [_get_nested(r, "runtime", "gpu_fps") for r in model_records]
    cpu_best_vals = [
        max(
            _get_nested(r, "runtime", "cpu_ort_fps"),
            _get_nested(r, "runtime", "cpu_openvino_fps"),
        )
        for r in model_records
    ]
    max_gpu_fps = max(gpu_fps_vals) if gpu_fps_vals else 0.0
    max_cpu_fps = max(cpu_best_vals) if cpu_best_vals else 0.0

    scored: list[dict[str, Any]] = []
    for rec, gpu_fps, cpu_best_fps in zip(model_records, gpu_fps_vals, cpu_best_vals, strict=False):
        map_50 = _get_nested(rec, "tier_a_detection", "map_50")
        f1 = _get_nested(rec, "tier_a_detection", "f1")
        hota = _get_nested(rec, "tier_b_mot", "hota")
        counting_acc = _get_nested(rec, "tier_c_counting", "counting_accuracy_pct")
        commercial_safe = bool(rec.get("commercial_safe", False))

        # 1) Accuracy (0..100, weight 35%)
        acc_raw = max(0.0, min(100.0, (0.50 * map_50 + 0.25 * f1 + 0.25 * hota) * 100.0))
        # 2) Counting (0..100, weight 25%)
        cnt_raw = max(0.0, min(100.0, counting_acc))
        # 3) Speed GPU/CPU normalized (0..100, weight 25%)
        cpu_norm = (cpu_best_fps / max_cpu_fps * 100.0) if max_cpu_fps > 0.0 else 0.0
        if max_gpu_fps > 0.0:
            gpu_norm = gpu_fps / max_gpu_fps * 100.0
            spd_raw = 0.50 * gpu_norm + 0.50 * cpu_norm
        else:
            spd_raw = cpu_norm
        # 4) Commercial-License Safety (0 or 100, weight 15%)
        lic_raw = 100.0 if commercial_safe else 0.0

        w_acc = round(0.35 * acc_raw, 2)
        w_cnt = round(0.25 * cnt_raw, 2)
        w_spd = round(0.25 * spd_raw, 2)
        w_lic = round(0.15 * lic_raw, 2)
        total_score = round(w_acc + w_cnt + w_spd + w_lic, 2)

        scored.append(
            {
                "model_key": rec["model_key"],
                "display_name": rec.get("display_name", rec["model_key"]),
                "license": rec.get("license", "Unknown"),
                "commercial_safe": commercial_safe,
                "map_50": round(map_50, 4),
                "f1": round(f1, 4),
                "hota": round(hota, 4),
                "counting_accuracy_pct": round(cnt_raw, 2),
                "gpu_fps": round(gpu_fps, 2),
                "cpu_best_fps": round(cpu_best_fps, 2),
                "accuracy_score_100": round(acc_raw, 2),
                "counting_score_100": round(cnt_raw, 2),
                "speed_score_100": round(spd_raw, 2),
                "license_score_100": round(lic_raw, 2),
                "weighted_accuracy": w_acc,
                "weighted_counting": w_cnt,
                "weighted_speed": w_spd,
                "weighted_license": w_lic,
                "total_score": total_score,
                "recommendation_tier": "",
            }
        )

    scored.sort(key=lambda r: (-r["total_score"], -int(r["commercial_safe"]), -r["accuracy_score_100"]))

    commercial_rank = 0
    for idx, row in enumerate(scored, start=1):
        row["rank"] = idx
        if not row["commercial_safe"]:
            row["recommendation_tier"] = "Mốc tốc độ (Cần mua License Ultralytics)"
        else:
            commercial_rank += 1
            if commercial_rank == 1:
                row["recommendation_tier"] = "Khuyến nghị Production #1 (GPU)"
            elif commercial_rank == 2:
                row["recommendation_tier"] = "Khuyến nghị Production (Cân bằng CPU/GPU)"
            else:
                row["recommendation_tier"] = "Baseline công nghiệp (Apache-2.0)"

    return scored
