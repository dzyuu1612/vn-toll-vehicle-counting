"""Runner huấn luyện **YOLO26** (`ultralytics==8.4.229`, AGPL-3.0 Speed Reference).

Đảm bảo công bằng tuyệt đối với 3 mô hình Apache-2.0:
- Dùng `batch=ultralytics_global_batch` và `nbs=16` để Ultralytics tự tích lũy gradient đạt `effective_batch_size=16`.
- Trọng số nền đặt gọn trong `<work_dir>/weights/yolo26n.pt` (không làm rác thư mục gốc/notebooks).
- Quét ngưỡng `conf_sweep` trên cùng tập `vn6_coco/valid/_annotations.coco.json` để so sánh 1-1.
"""

from __future__ import annotations

import gc
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from vn_traffic.config import ProjectConfigs, TrainingRecipesConfig, load_all_configs
from vn_traffic.detectors.adapters import YOLO26Detector
from vn_traffic.training.common import (
    get_peak_vram_mb,
    reset_peak_vram_stats,
    resolve_recipe_training_plan,
    resolve_work_dir,
    save_run_artifacts,
    seed_everything,
)
from vn_traffic.training.threshold_eval import run_val_threshold_sweep


def _resolve_base_weights(checkpoint_id: str, project_root: Path, work_dir: Path) -> Path:
    """Đặt trọng số gốc `yolo26n.pt` trong `<work_dir>/weights/` (tái sử dụng bản local nếu có)."""
    weights_dir = work_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = weights_dir / Path(checkpoint_id).name
    if target.is_file():
        return target
    local_candidate = project_root / "weights" / Path(checkpoint_id).name
    if local_candidate.is_file() and local_candidate.resolve() != target.resolve():
        shutil.copy2(local_candidate, target)
        return target
    return target


def _ensure_portable_dataset_yaml(dataset_yolo_dir: Path, run_dir: Path) -> Path:
    """Bảo đảm `dataset.yaml` trỏ đúng đường dẫn tuyệt đối hiện tại (hữu ích khi chuyển Local <-> Kaggle)."""
    src_yaml = Path(dataset_yolo_dir) / "dataset.yaml"
    if not src_yaml.is_file():
        raise FileNotFoundError(f"Không tìm thấy YOLO dataset.yaml tại: {src_yaml}")
    data = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
    resolved_dir = str(Path(dataset_yolo_dir).resolve())
    if str(data.get("path", "")) == resolved_dir:
        return src_yaml
    data["path"] = resolved_dir
    out_yaml = run_dir / "dataset_resolved.yaml"
    out_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_yaml


def _parse_ultralytics_results_csv(results_csv: Path) -> list[dict[str, Any]]:
    """Chuyển `results.csv` của Ultralytics thành schema lịch sử epoch thống nhất."""
    if not results_csv.is_file() or results_csv.stat().st_size == 0:
        return []
    df = pd.read_csv(results_csv)
    df.columns = [str(c).strip() for c in df.columns]

    history: list[dict[str, Any]] = []
    prev_t = 0.0
    for idx, row in df.iterrows():
        ep = int(row["epoch"]) if "epoch" in df.columns else (idx + 1)
        train_loss = sum(
            float(row[c])
            for c in ("train/box_loss", "train/cls_loss", "train/dfl_loss")
            if c in df.columns and pd.notna(row[c])
        )
        val_loss = sum(
            float(row[c])
            for c in ("val/box_loss", "val/cls_loss", "val/dfl_loss")
            if c in df.columns and pd.notna(row[c])
        )
        lr_val = float(row["lr/pg0"]) if "lr/pg0" in df.columns and pd.notna(row["lr/pg0"]) else 0.0
        cum_t = float(row["time"]) if "time" in df.columns and pd.notna(row["time"]) else 0.0
        ep_t = max(0.0, cum_t - prev_t) if cum_t > 0.0 else 0.0
        prev_t = cum_t if cum_t > 0.0 else prev_t

        history.append(
            {
                "epoch": ep,
                "train_loss": round(train_loss, 6),
                "eval_loss": round(val_loss, 6),
                "lr": lr_val,
                "epoch_time_s": round(ep_t, 3),
                "peak_vram_mb": 0.0,
            }
        )
    return history


def train_yolo26_detector(
    recipe_id: str,
    seed: int,
    dataset_yolo_dir: Path,
    val_coco_json: Path,
    val_images_dir: Path,
    hardware_profile: str | None = None,
    smoke_mode: bool = True,
    actual_num_gpus: int | None = None,
    variant: str = "nano",
    max_val_images: int | None = None,
    configs: ProjectConfigs | None = None,
    recipes_cfg: TrainingRecipesConfig | None = None,
    work_dir: Path | None = None,
    epochs_override: int | None = None,
    execution_mode_override: str | None = None,
) -> dict[str, Any]:
    """Huấn luyện **YOLO26** cho 1 `(recipe_id, seed)` & xuất đầy đủ artifact Step 5."""
    from ultralytics import YOLO

    cfg = configs or load_all_configs()
    resolved_work = (work_dir or resolve_work_dir(cfg.root_dir)).resolve()
    plan = resolve_recipe_training_plan(
        model_key="yolo26",
        recipe_id=recipe_id,
        seed=seed,
        hardware_profile=hardware_profile,
        smoke_mode=smoke_mode,
        actual_num_gpus=actual_num_gpus,
        variant=variant,
        configs=cfg,
        recipes_cfg=recipes_cfg,
        work_dir=resolved_work,
        epochs_override=epochs_override,
        execution_mode_override=execution_mode_override,
    )
    seed_everything(plan["seed"])

    run_dir = Path(plan["output_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    yolo_project = run_dir / "ultralytics_run"

    base_weights = _resolve_base_weights(plan["checkpoint_id"], cfg.root_dir, resolved_work)
    data_yaml = _ensure_portable_dataset_yaml(Path(dataset_yolo_dir), run_dir)

    yolo_cfg = plan["yolo_family"]
    if torch.cuda.is_available():
        gpu_count = min(int(plan["active_gpus"]), torch.cuda.device_count())
        train_device: Any = list(range(gpu_count)) if gpu_count > 1 else 0
    else:
        train_device = "cpu"

    train_out = yolo_project / "train"
    existing_last = train_out / "weights" / "last.pt"
    reset_peak_vram_stats()
    t0 = time.perf_counter()
    if existing_last.is_file():
        yolo = YOLO(str(existing_last))
        yolo.train(resume=True)
    else:
        yolo = YOLO(str(base_weights))
        yolo.train(
            data=str(data_yaml),
            epochs=int(plan["epochs"]),
            imgsz=int(plan["imgsz"]),
            batch=int(plan["ultralytics_global_batch"]),
            nbs=int(plan["ultralytics_nominal_batch_size"]),
            lr0=float(yolo_cfg["lr0"]),
            lrf=float(yolo_cfg["lrf"]),
            weight_decay=float(yolo_cfg["weight_decay"]),
            warmup_epochs=float(yolo_cfg["warmup_epochs"]),
            cos_lr=bool(yolo_cfg["cos_lr"]),
            freeze=int(yolo_cfg["freeze_layers"]),
            mosaic=float(yolo_cfg["mosaic"]),
            mixup=float(yolo_cfg["mixup"]),
            hsv_h=float(yolo_cfg["hsv_h"]),
            hsv_s=float(yolo_cfg["hsv_s"]),
            hsv_v=float(yolo_cfg["hsv_v"]),
            seed=int(plan["seed"]),
            workers=int(plan["num_workers"]),
            device=train_device,
            amp=True,
            exist_ok=True,
            project=str(yolo_project),
            name="train",
            verbose=False,
            plots=False,
        )
    train_time_s = round(time.perf_counter() - t0, 3)
    peak_vram_mb = get_peak_vram_mb()
    epoch_history = _parse_ultralytics_results_csv(train_out / "results.csv")
    for rec in epoch_history:
        rec["peak_vram_mb"] = peak_vram_mb

    best_pt = train_out / "weights" / "best.pt"
    last_pt = train_out / "weights" / "last.pt"
    ckpt_path = best_pt if best_pt.is_file() else last_pt
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"YOLO26 không tạo checkpoint best.pt/last.pt tại {train_out}")

    del yolo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    detector = YOLO26Detector(
        weights=str(ckpt_path),
        imgsz=int(plan["imgsz"]),
        coco_to_vn6=False,
        taxonomy=cfg.taxonomy,
    )
    id2label = {int(k): str(v) for k, v in cfg.taxonomy.id_to_name.items()}
    sweep_rows, best_row = run_val_threshold_sweep(
        detector=detector,
        val_coco_json=Path(val_coco_json),
        val_images_dir=Path(val_images_dir),
        conf_thresholds=plan["conf_sweep"],
        class_names=id2label,
        max_images=max_val_images,
    )

    final_train_loss = epoch_history[-1].get("train_loss") if epoch_history else None
    val_losses = [r["eval_loss"] for r in epoch_history if "eval_loss" in r]
    best_val_loss = float(min(val_losses)) if val_losses else None

    summary = {
        **plan,
        "status": "completed",
        "training_backend": "ultralytics",
        "train_time_s": train_time_s,
        "peak_vram_mb": peak_vram_mb,
        "final_train_loss": final_train_loss,
        "best_val_loss": best_val_loss,
        "best_conf": float(best_row["conf"]),
        "best_precision": float(best_row["precision"]),
        "best_recall": float(best_row["recall"]),
        "best_f1": float(best_row["f1"]),
        "best_macro_f1": float(best_row["macro_f1"]),
        "best_per_class_f1": best_row["per_class_f1"],
        "val_ms_per_image": best_row["val_ms_per_image"],
        "val_throughput_img_s": best_row["val_throughput_img_s"],
        "checkpoint_path": str(ckpt_path),
    }
    save_run_artifacts(run_dir, summary, epoch_history, sweep_rows)
    del detector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
