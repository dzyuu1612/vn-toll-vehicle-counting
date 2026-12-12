"""Phase 3 Deep Fine-Tuning trên bộ dữ liệu thật 8,401 ảnh / 80,406 hộp nhãn VN-6 (RTX 5060 8GB).

Đặc điểm vận hành:
- Mở rộng nguồn dữ liệu giao thông đường phố châu Á (`kaggle_road_vehicles`, 3,004 ảnh thật),
  hạ tỷ lệ góc drone `VisDrone` xuống `8.33%` và bổ sung mạnh 3 lớp yếu (`motorbike`, `bicycle`, `truck`).
- Hoàn toàn idempotent/resumable theo `(model_key, recipe_id, seed)` với `execution_mode == "phase3_8k_deep"`.
- Tùy chọn `--archive-phase2`: di chuyển (không xóa) các run `phase2_deep` cũ sang `runs/archive_phase2_deep/`.
- Giữ nguyên Hardware Parity `effective_batch_size == 16` (`bf16` trên RTX 5060 `cu128`).
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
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

PHASE3_EXECUTION_MODE = "phase3_8k_deep"


@dataclass(frozen=True)
class Phase3RunSpec:
    """Đặc tả 1 lượt chạy Phase 3 Deep Training trên bộ 8,401 ảnh VN-6."""

    model_key: str
    recipe_id: str
    epochs: int
    seed: int = 42


PHASE3_RUN_SPECS: tuple[Phase3RunSpec, ...] = (
    # Bộ 8,401 ảnh thật (5,881 train = +56.3% số ảnh/epoch so với Pha 2):
    # Cả 4 mô hình đều học sâu hơn Pha 2 từ +17% đến +56% số bước cập nhật (optimizer steps)!
    # 1. YOLO26n (AGPL-3.0 Speed Ref) — Recipe C Freeze, 640px, 16 epochs (~5,888 steps, +39% vs Pha 2)
    Phase3RunSpec("yolo26", "recipe_c_fast_regularized_edge", epochs=16, seed=42),
    # 2. RF-DETR Nano (Apache-2.0 DINOv2 GPU) — Recipe A 640px, 4 epochs (~1,472 steps, +56% vs Pha 2)
    Phase3RunSpec("rf_detr", "recipe_a_baseline_balanced", epochs=4, seed=42),
    # 3. RT-DETRv2 R18vd (Apache-2.0 #1 Accuracy) — Recipe C Freeze, 640px, 8 epochs (~2,944 steps, +25% vs Pha 2)
    Phase3RunSpec("rt_detr_v2", "recipe_c_fast_regularized_edge", epochs=8, seed=42),
    # 4. D-FINE Nano (Apache-2.0 #1 Edge 61 FPS CPU) — Recipe C Freeze, 640px, 9 epochs (~3,312 steps, +17% vs Pha 2)
    Phase3RunSpec("d_fine", "recipe_c_fast_regularized_edge", epochs=9, seed=42),
)


def _cuda_cleanup_and_cooldown(cooldown_s: float) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if cooldown_s > 0.0:
        time.sleep(cooldown_s)


def _archive_previous_runs(project_root: Path) -> list[Path]:
    """Di chuyển (không xóa) các run `phase2_deep` cũ sang `runs/archive_phase2_deep/`."""
    src_root = project_root / "runs" / "step5_training"
    dst_root = project_root / "runs" / "archive_phase2_deep"
    moved: list[Path] = []
    if not src_root.is_dir():
        return moved

    for model_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
        for run_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            if run_dir.name.endswith(f"__{PHASE3_EXECUTION_MODE}"):
                continue
            target_parent = dst_root / model_dir.name
            target_parent.mkdir(parents=True, exist_ok=True)
            target_dir = target_parent / run_dir.name
            if target_dir.exists():
                shutil.rmtree(target_dir)
            shutil.move(str(run_dir), str(target_dir))
            moved.append(target_dir)
    return moved


def _should_skip_completed(summary_path: Path, force: bool) -> dict[str, Any] | None:
    if force or not summary_path.is_file():
        return None
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        str(payload.get("execution_mode")) == PHASE3_EXECUTION_MODE
        and str(payload.get("status")) == "completed"
        and float(payload.get("best_f1", 0.0) or 0.0) > 0.0
    ):
        ckpt = Path(str(payload.get("checkpoint_path", "")))
        if ckpt.exists():
            return payload
    return None


def _run_single_spec(
    spec: Phase3RunSpec,
    *,
    dataset_yolo_dir: Path,
    dataset_coco_dir: Path,
    val_coco_json: Path,
    val_images_dir: Path,
    hardware_profile: str,
    configs: Any,
    recipes_cfg: Any,
) -> dict[str, Any]:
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
            execution_mode_override=PHASE3_EXECUTION_MODE,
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
            execution_mode_override=PHASE3_EXECUTION_MODE,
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
            execution_mode_override=PHASE3_EXECUTION_MODE,
        )
    raise ValueError(f"Unsupported model_key: {spec.model_key}")


def _refresh_model_dashboards() -> None:
    runs_root = PROJECT_ROOT / "runs" / "step5_training"
    runs_df, histories, sweeps = collect_all_run_summaries(runs_root)
    if runs_df.empty:
        return
    if "execution_mode" in runs_df.columns and PHASE3_EXECUTION_MODE in set(
        runs_df["execution_mode"]
    ):
        active_df = runs_df[runs_df["execution_mode"] == PHASE3_EXECUTION_MODE].copy()
    else:
        active_df = runs_df

    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for m_key in ("yolo26", "d_fine", "rt_detr_v2", "rf_detr"):
        if m_key not in set(active_df["model_key"]):
            continue
        out_png = fig_dir / f"step5_{m_key}_dashboard.png"
        plot_model_recipe_dashboard(m_key, histories, sweeps, active_df, out_png)
        print(f"Updated dashboard: {out_png}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VN-6 Phase 3 Deep Training across 4 models on 8,401 real images (RTX 5060)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolo26", "rt_detr_v2", "d_fine", "rf_detr"],
        choices=["yolo26", "d_fine", "rt_detr_v2", "rf_detr"],
    )
    parser.add_argument("--hardware-profile", default="local_rtx5060_cu128")
    parser.add_argument("--cooldown", type=float, default=6.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--archive-phase2", action="store_true")
    parser.add_argument("--plots-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.archive_phase2:
        archived = _archive_previous_runs(PROJECT_ROOT)
        print(
            f"Archived {len(archived)} previous runs into "
            f"{PROJECT_ROOT / 'runs' / 'archive_phase2_deep'}",
            flush=True,
        )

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
    specs = [s for s in PHASE3_RUN_SPECS if s.model_key in selected_models]
    print(
        f"Starting VN-6 Phase 3 Deep Training ({PHASE3_EXECUTION_MODE}): {len(specs)} runs | "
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
            execution_mode_override=PHASE3_EXECUTION_MODE,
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
    print(f"\nAll {len(results)} Phase 3 Deep runs finished in {total_min:.2f} min.", flush=True)
    _refresh_model_dashboards()


if __name__ == "__main__":
    main()
