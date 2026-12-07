"""Pilot Fine-Tuning trên toàn bộ 3,442 ảnh thật VN-6 (4 Models × 3 Recipes, Local RTX 5060 8GB).

Đặc điểm vận hành:
- Hoàn toàn idempotent/resumable: bỏ qua cặp `(model_key, recipe_id, seed)` nếu `run_summary.json`
  đã tồn tại với `execution_mode == "pilot"` và `best_f1 > 0` (trừ khi truyền `--force`).
- Giữ nguyên Hardware Parity `effective_batch_size == 16` (`micro_batch * grad_accum * gpus == 16`)
  với `bf16` trên `local_rtx5060_cu128`.
- Giải phóng VRAM (`gc.collect(); torch.cuda.empty_cache()`) và nghỉ làm mát GPU 5 giây giữa các run.
- Tự động cập nhật 4 dashboard từng mô hình (`reports/figures/step5_<model>_dashboard.png`) sau khi xong.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vn_traffic.config import (  # noqa: E402
    load_all_configs,
    load_training_recipes_config,
)
from vn_traffic.training import (  # noqa: E402
    collect_all_run_summaries,
    plot_model_recipe_dashboard,
    resolve_recipe_training_plan,
    train_hf_detector,
    train_rfdetr_detector,
    train_yolo26_detector,
)


@dataclass(frozen=True)
class PilotRunSpec:
    """Đặc tả 1 lượt chạy Pilot trong ma trận 4 Models × 3 Recipes."""

    model_key: str
    recipe_id: str
    epochs: int
    seed: int = 42


PILOT_RUN_SPECS: tuple[PilotRunSpec, ...] = (
    # 1. YOLO26 (AGPL-3.0 Speed Ref) — ALL 3 RECIPES
    PilotRunSpec("yolo26", "recipe_a_baseline_balanced", epochs=15, seed=42),
    PilotRunSpec("yolo26", "recipe_b_small_obj_vn_dense", epochs=12, seed=42),
    PilotRunSpec("yolo26", "recipe_c_fast_regularized_edge", epochs=12, seed=42),
    # 2. D-FINE (Apache-2.0 #1 Edge/CPU Commercial Champion) — ALL 3 RECIPES
    PilotRunSpec("d_fine", "recipe_a_baseline_balanced", epochs=8, seed=42),
    PilotRunSpec("d_fine", "recipe_b_small_obj_vn_dense", epochs=6, seed=42),
    PilotRunSpec("d_fine", "recipe_c_fast_regularized_edge", epochs=6, seed=42),
    # 3. RT-DETRv2 (Apache-2.0 Industrial Baseline) — 2 RECIPES
    PilotRunSpec("rt_detr_v2", "recipe_a_baseline_balanced", epochs=6, seed=42),
    PilotRunSpec("rt_detr_v2", "recipe_c_fast_regularized_edge", epochs=6, seed=42),
    # 4. RF-DETR (Apache-2.0 #1 GPU DINOv2 Commercial Champion) — 2 RECIPES
    PilotRunSpec("rf_detr", "recipe_a_baseline_balanced", epochs=3, seed=42),
    PilotRunSpec("rf_detr", "recipe_c_fast_regularized_edge", epochs=3, seed=42),
)


def _cuda_cleanup_and_cooldown(cooldown_s: float) -> None:
    """Thu hồi bộ nhớ Python/CUDA và cho GPU hạ nhiệt giữa các lượt chạy."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if cooldown_s > 0.0:
        time.sleep(cooldown_s)


def _should_skip_completed(summary_path: Path, force: bool) -> dict[str, Any] | None:
    """Trả về summary hiện có nếu run đã hoàn tất Pilot hợp lệ (`best_f1 > 0`)."""
    if force or not summary_path.is_file():
        return None
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        str(payload.get("execution_mode")) == "pilot"
        and str(payload.get("status")) == "completed"
        and float(payload.get("best_f1", 0.0) or 0.0) > 0.0
    ):
        ckpt = Path(str(payload.get("checkpoint_path", "")))
        if ckpt.exists():
            return payload
    return None


def _run_single_spec(
    spec: PilotRunSpec,
    *,
    dataset_yolo_dir: Path,
    dataset_coco_dir: Path,
    val_coco_json: Path,
    val_images_dir: Path,
    hardware_profile: str,
    configs: Any,
    recipes_cfg: Any,
) -> dict[str, Any]:
    """Thực thi 1 Pilot run cho mô hình tương ứng."""
    if spec.model_key == "yolo26":
        return train_yolo26_detector(
            recipe_id=spec.recipe_id,
            seed=spec.seed,
            dataset_yolo_dir=dataset_yolo_dir,
            val_coco_json=val_coco_json,
            val_images_dir=val_images_dir,
            hardware_profile=hardware_profile,
            smoke_mode=False,
            configs=configs,
            recipes_cfg=recipes_cfg,
            work_dir=PROJECT_ROOT,
            epochs_override=spec.epochs,
            execution_mode_override="pilot",
        )
    if spec.model_key in {"d_fine", "rt_detr_v2"}:
        return train_hf_detector(
            model_key=spec.model_key,
            recipe_id=spec.recipe_id,
            seed=spec.seed,
            dataset_coco_dir=dataset_coco_dir,
            hardware_profile=hardware_profile,
            smoke_mode=False,
            configs=configs,
            recipes_cfg=recipes_cfg,
            work_dir=PROJECT_ROOT,
            epochs_override=spec.epochs,
            execution_mode_override="pilot",
        )
    if spec.model_key == "rf_detr":
        return train_rfdetr_detector(
            recipe_id=spec.recipe_id,
            seed=spec.seed,
            dataset_coco_dir=dataset_coco_dir,
            hardware_profile=hardware_profile,
            smoke_mode=False,
            configs=configs,
            recipes_cfg=recipes_cfg,
            work_dir=PROJECT_ROOT,
            epochs_override=spec.epochs,
            execution_mode_override="pilot",
        )
    raise ValueError(f"Unsupported model_key: {spec.model_key}")


def _refresh_model_dashboards() -> None:
    """Vẽ lại 4 dashboard từng mô hình từ `runs/step5_training/`."""
    runs_root = PROJECT_ROOT / "runs" / "step5_training"
    runs_df, histories, sweeps = collect_all_run_summaries(runs_root)
    if runs_df.empty:
        return
    if "execution_mode" in runs_df.columns and "pilot" in set(runs_df["execution_mode"]):
        pilot_df = runs_df[runs_df["execution_mode"] == "pilot"].copy()
    else:
        pilot_df = runs_df

    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for m_key in ("yolo26", "d_fine", "rt_detr_v2", "rf_detr"):
        if m_key not in set(pilot_df["model_key"]):
            continue
        out_png = fig_dir / f"step5_{m_key}_dashboard.png"
        plot_model_recipe_dashboard(m_key, histories, sweeps, pilot_df, out_png)
        print(f"Updated dashboard: {out_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VN-6 Pilot Fine-Tuning across 4 models & 3 recipes on RTX 5060."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolo26", "d_fine", "rt_detr_v2", "rf_detr"],
        choices=["yolo26", "d_fine", "rt_detr_v2", "rf_detr"],
        help="Subset of model keys to run (default: all 4).",
    )
    parser.add_argument(
        "--hardware-profile",
        default="local_rtx5060_cu128",
        help="Hardware profile key from configs/hardware_profiles.yaml.",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=5.0,
        help="GPU thermal cooldown in seconds between runs (default: 5.0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if valid pilot run_summary.json already exists.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Only regenerate the 4 per-model dashboards without training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.plots_only:
        _refresh_model_dashboards()
        return

    configs = load_all_configs(PROJECT_ROOT)
    recipes_cfg = load_training_recipes_config(PROJECT_ROOT)

    dataset_yolo_dir = PROJECT_ROOT / "data" / "processed" / "vn6_yolo"
    dataset_coco_dir = PROJECT_ROOT / "data" / "processed" / "vn6_coco"
    val_coco_json = dataset_coco_dir / "valid" / "_annotations.coco.json"
    val_images_dir = dataset_coco_dir / "valid"

    selected_models = set(args.models)
    specs = [s for s in PILOT_RUN_SPECS if s.model_key in selected_models]
    print(
        f"Starting VN-6 Pilot Fine-Tuning: {len(specs)} runs | "
        f"CUDA={torch.cuda.is_available()} | "
        f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for idx, spec in enumerate(specs, start=1):
        plan = resolve_recipe_training_plan(
            model_key=spec.model_key,
            recipe_id=spec.recipe_id,
            seed=spec.seed,
            hardware_profile=args.hardware_profile,
            smoke_mode=False,
            configs=configs,
            recipes_cfg=recipes_cfg,
            work_dir=PROJECT_ROOT,
            epochs_override=spec.epochs,
            execution_mode_override="pilot",
        )
        run_dir = Path(plan["output_dir"])
        summary_path = run_dir / "run_summary.json"

        existing = _should_skip_completed(summary_path, force=args.force)
        if existing is not None:
            print(
                f"[{idx}/{len(specs)}] SKIP (completed): {plan['run_id']} | "
                f"F1={existing['best_f1']:.4f} | time={existing['train_time_s']}s",
                flush=True,
            )
            results.append(existing)
            continue

        print(
            f"\n[{idx}/{len(specs)}] RUN {plan['run_id']} | imgsz={plan['imgsz']} | "
            f"epochs={plan['epochs']} | micro_bs={plan['micro_batch_size']} x "
            f"accum={plan['grad_accum_steps']} = eff_bs={plan['effective_batch_size']} | "
            f"precision={plan['precision']}",
            flush=True,
        )
        summary = _run_single_spec(
            spec,
            dataset_yolo_dir=dataset_yolo_dir,
            dataset_coco_dir=dataset_coco_dir,
            val_coco_json=val_coco_json,
            val_images_dir=val_images_dir,
            hardware_profile=args.hardware_profile,
            configs=configs,
            recipes_cfg=recipes_cfg,
        )
        sec_per_ep = float(summary["train_time_s"]) / max(1, int(summary["epochs"]))
        print(
            f"[{idx}/{len(specs)}] DONE {summary['run_id']} | "
            f"time={summary['train_time_s']:.1f}s ({sec_per_ep:.1f}s/ep) | "
            f"VRAM={summary['peak_vram_mb']:.0f}MB | conf={summary['best_conf']:.2f} | "
            f"P={summary['best_precision']:.4f} R={summary['best_recall']:.4f} "
            f"F1={summary['best_f1']:.4f} | ckpt={summary['checkpoint_path']}",
            flush=True,
        )
        results.append(summary)

        if idx < len(specs):
            print(f"Cooling down GPU for {args.cooldown:.1f}s ...", flush=True)
            _cuda_cleanup_and_cooldown(args.cooldown)
        else:
            _cuda_cleanup_and_cooldown(0.0)

    total_min = (time.perf_counter() - t_all) / 60.0
    print(f"\nAll {len(results)} pilot runs finished in {total_min:.2f} min.", flush=True)
    _refresh_model_dashboards()


if __name__ == "__main__":
    main()
