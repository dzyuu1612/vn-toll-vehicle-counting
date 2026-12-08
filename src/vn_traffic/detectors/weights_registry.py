"""Registry & Sync helper cho trọng số VN-6 đã fine-tune (`weights/pilot_vn6/`)."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vn_traffic.config import get_project_root, load_all_configs

PILOT_MODEL_KEYS: tuple[str, ...] = ("d_fine", "rt_detr_v2", "rf_detr", "yolo26")
PILOT_WEIGHTS_REL_DIR = Path("weights") / "pilot_vn6"
MANIFEST_FILENAME = "manifest.json"
HF_REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
)


def _is_valid_checkpoint(model_key: str, candidate: Path) -> bool:
    """Kiểm tra checkpoint tồn tại đúng cấu trúc file/thư mục cho từng họ mô hình."""
    if model_key == "yolo26":
        return candidate.is_file() and candidate.suffix.lower() == ".pt"
    if model_key == "rf_detr":
        return candidate.is_file() and candidate.suffix.lower() == ".pth"
    if model_key in {"d_fine", "rt_detr_v2"}:
        return candidate.is_dir() and all(
            (candidate / fname).is_file() for fname in HF_REQUIRED_FILES
        )
    return candidate.exists()


def _resolve_source_checkpoint(
    model_key: str,
    summary: dict[str, Any],
    run_dir: Path,
    project_root: Path,
) -> Path | None:
    """Tìm checkpoint hợp lệ trên đĩa từ `run_summary.json` hoặc cấu trúc thư mục run."""
    candidates: list[Path] = []
    raw_ckpt = summary.get("checkpoint_path")
    if isinstance(raw_ckpt, str) and raw_ckpt.strip():
        ckpt_path = Path(raw_ckpt.strip())
        candidates.append(ckpt_path if ckpt_path.is_absolute() else (project_root / ckpt_path))

    if model_key == "yolo26":
        candidates.append(run_dir / "ultralytics_run" / "train" / "weights" / "best.pt")
    elif model_key == "rf_detr":
        candidates.extend(
            [
                run_dir / "checkpoint_best_total.pth",
                run_dir / "checkpoint_best_ema.pth",
            ]
        )
    elif model_key in {"d_fine", "rt_detr_v2"}:
        candidates.append(run_dir / "checkpoint")

    for cand in candidates:
        if _is_valid_checkpoint(model_key, cand):
            return cand.resolve()
    return None


def _load_step6_metrics(project_root: Path) -> dict[str, dict[str, float | None]]:
    """Đọc `golden_map50`, `gpu_fps`, `cpu_best_fps` từ `reports/step6_benchmark_results.json`."""
    report_path = project_root / "reports" / "step6_benchmark_results.json"
    if not report_path.is_file():
        return {}

    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    metrics: dict[str, dict[str, float | None]] = {}
    for item in payload.get("models", []):
        key = str(item.get("model_key", "")).strip()
        if not key:
            continue
        tier_a = item.get("tier_a_detection") or {}
        runtime = item.get("runtime") or {}
        gpu_fps = runtime.get("gpu_fps")
        if gpu_fps is None and isinstance(runtime.get("gpu_pytorch"), dict):
            gpu_fps = runtime["gpu_pytorch"].get("fps")

        ov_fps = runtime.get("cpu_openvino_fps")
        ort_fps = runtime.get("cpu_ort_fps")
        cpu_candidates = [float(v) for v in (ov_fps, ort_fps) if isinstance(v, (int, float))]
        cpu_best_fps = max(cpu_candidates) if cpu_candidates else None

        metrics[key] = {
            "golden_map50": (
                float(tier_a["map_50"]) if isinstance(tier_a.get("map_50"), (int, float)) else None
            ),
            "gpu_fps": float(gpu_fps) if isinstance(gpu_fps, (int, float)) else None,
            "cpu_best_fps": cpu_best_fps,
        }

    for sc in payload.get("scorecard", []):
        key = str(sc.get("model_key", "")).strip()
        if not key:
            continue
        entry = metrics.setdefault(key, {"golden_map50": None, "gpu_fps": None, "cpu_best_fps": None})
        if entry["golden_map50"] is None and isinstance(sc.get("map_50"), (int, float)):
            entry["golden_map50"] = float(sc["map_50"])
        if entry["gpu_fps"] is None and isinstance(sc.get("gpu_fps"), (int, float)):
            entry["gpu_fps"] = float(sc["gpu_fps"])
        if entry["cpu_best_fps"] is None and isinstance(sc.get("cpu_best_fps"), (int, float)):
            entry["cpu_best_fps"] = float(sc["cpu_best_fps"])

    return metrics


def _copy_winning_checkpoint(
    model_key: str,
    src_path: Path,
    pilot_root: Path,
    project_root: Path,
) -> str:
    """Copy checkpoint thắng cuộc vào `weights/pilot_vn6/<model_key>/` và trả POSIX relative path."""
    model_dir = pilot_root / model_key
    model_dir.mkdir(parents=True, exist_ok=True)

    if model_key == "yolo26":
        dst = model_dir / "best.pt"
        shutil.copy2(src_path, dst)
        return dst.relative_to(project_root).as_posix()

    if model_key == "rf_detr":
        dst = model_dir / "checkpoint_best.pth"
        shutil.copy2(src_path, dst)
        return dst.relative_to(project_root).as_posix()

    if model_key in {"d_fine", "rt_detr_v2"}:
        dst_dir = model_dir / "checkpoint"
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_path, dst_dir)
        return dst_dir.relative_to(project_root).as_posix()

    raise ValueError(f"Không hỗ trợ model_key='{model_key}' trong pilot registry.")


def sync_pilot_weights(project_root: Path | None = None) -> list[dict[str, Any]]:
    """Quét `runs/step5_training`, chọn checkpoint `best_f1` cao nhất và đồng bộ vào `weights/pilot_vn6/`."""
    root = Path(project_root).resolve() if project_root is not None else get_project_root()
    step5_root = root / "runs" / "step5_training"
    pilot_root = root / PILOT_WEIGHTS_REL_DIR
    pilot_root.mkdir(parents=True, exist_ok=True)

    models_cfg = load_all_configs(root).models.models
    step6_metrics = _load_step6_metrics(root)
    registered: list[dict[str, Any]] = []

    for model_key in PILOT_MODEL_KEYS:
        model_runs_dir = step5_root / model_key
        if not model_runs_dir.is_dir():
            continue

        best_candidate: tuple[float, dict[str, Any], Path] | None = None
        for summary_file in sorted(model_runs_dir.glob("*/run_summary.json")):
            try:
                summary = json.loads(summary_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            raw_f1 = summary.get("best_f1")
            if not isinstance(raw_f1, (int, float)):
                continue

            src_ckpt = _resolve_source_checkpoint(
                model_key=model_key,
                summary=summary,
                run_dir=summary_file.parent,
                project_root=root,
            )
            if src_ckpt is None:
                continue

            f1_val = float(raw_f1)
            if best_candidate is None or f1_val > best_candidate[0]:
                best_candidate = (f1_val, summary, src_ckpt)

        if best_candidate is None:
            continue

        val_f1, summary, src_ckpt = best_candidate
        rel_weights_path = _copy_winning_checkpoint(
            model_key=model_key,
            src_path=src_ckpt,
            pilot_root=pilot_root,
            project_root=root,
        )

        spec = models_cfg.get(model_key)
        s6 = step6_metrics.get(model_key, {})

        entry: dict[str, Any] = {
            "model_key": model_key,
            "display_name": str(
                summary.get("display_name") or (spec.display_name if spec else model_key)
            ),
            "license": str(summary.get("license") or (spec.license if spec else "Unknown")),
            "commercial_safe": bool(
                summary.get(
                    "commercial_safe",
                    spec.commercial_safe if spec else False,
                )
            ),
            "recipe_id": str(summary.get("recipe_id", "")),
            "epochs": int(summary.get("epochs", 0) or 0),
            "val_f1": round(val_f1, 6),
            "val_precision": round(float(summary.get("best_precision") or 0.0), 6),
            "val_recall": round(float(summary.get("best_recall") or 0.0), 6),
            "best_conf": float(summary.get("best_conf") or 0.25),
            "golden_map50": s6.get("golden_map50"),
            "cpu_best_fps": s6.get("cpu_best_fps"),
            "gpu_fps": s6.get("gpu_fps"),
            "coco_to_vn6": False,
            "weights_path": rel_weights_path,
            "source_run_id": str(summary.get("run_id", "")),
            "available": True,
        }
        registered.append(entry)

    manifest_path = pilot_root / MANIFEST_FILENAME
    manifest_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "weights": registered,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return registered


def load_registered_weights(project_root: Path) -> list[dict[str, Any]]:
    """Đọc `weights/pilot_vn6/manifest.json` và xác minh từng đường dẫn thực tế tồn tại trên đĩa."""
    root = Path(project_root).resolve()
    weights_root = (root / "weights").resolve()
    manifest_path = root / PILOT_WEIGHTS_REL_DIR / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return []

    try:
        raw_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    entries = raw_data.get("weights", []) if isinstance(raw_data, dict) else raw_data
    if not isinstance(entries, list):
        return []

    verified: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        model_key = str(item.get("model_key", "")).strip()
        raw_rel = str(item.get("weights_path", "")).strip()
        if not model_key or not raw_rel:
            continue
        rel_path = Path(raw_rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            continue

        resolved_target = (root / rel_path).resolve()
        if not resolved_target.is_relative_to(weights_root):
            continue
        if not _is_valid_checkpoint(model_key, resolved_target):
            continue

        normalized = dict(item)
        normalized["weights_path"] = rel_path.as_posix()
        normalized["coco_to_vn6"] = bool(item.get("coco_to_vn6", False))
        normalized["available"] = True
        verified.append(normalized)

    return verified
