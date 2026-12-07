"""Tiện ích huấn luyện dùng chung cho Step 5: Seed, Hardware Parity Plan & Artifact I/O.

Mọi runner (RF-DETR, D-FINE, RT-DETRv2, YOLO26) đều phải đi qua
`resolve_recipe_training_plan()` để bảo đảm bất biến công bằng:
    micro_batch_size * grad_accum_steps * active_gpus == 16
và xuất đúng 3 artifact chuẩn (`run_summary.json`, `epoch_history.csv`, `threshold_sweep.csv`)
để Notebook `04e` tổng hợp tự động cho cả Local RTX 5060 lẫn Kaggle T4 x2.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from vn_traffic.config import (
    ProjectConfigs,
    TrainingRecipesConfig,
    detect_hardware_profile,
    get_project_root,
    load_all_configs,
    load_training_recipes_config,
)


def seed_everything(seed: int) -> None:
    """Khóa seed đồng bộ cho Python, NumPy và PyTorch (CPU + CUDA) để tái lập thí nghiệm."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def resolve_work_dir(project_root: Path | None = None) -> Path:
    """Tách `WORK_DIR` khỏi `PROJECT_ROOT` (dùng `/kaggle/working` trên Kaggle, local tại root)."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return Path("/kaggle/working")
    return (project_root or get_project_root()).resolve()


def reset_peak_vram_stats() -> None:
    """Đặt lại bộ đếm Peak VRAM CUDA trước mỗi run/epoch (an toàn khi chạy CPU)."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_mb() -> float:
    """Đọc Peak VRAM đã cấp phát (MB) trên CUDA device hiện tại (trả về 0.0 trên CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)


def _select_compatible_micro_batch(
    base_micro: int,
    active_gpus: int,
    target_effective: int,
) -> tuple[int, int]:
    """Tìm `micro_batch <= base_micro` lớn nhất chia hết `target_effective` khi nhân `active_gpus`."""
    for candidate in range(max(1, base_micro), 0, -1):
        step_batch = candidate * active_gpus
        if target_effective % step_batch == 0:
            return candidate, target_effective // step_batch
    raise ValueError(
        f"Không thể giữ parity effective_batch_size={target_effective} với "
        f"base_micro={base_micro} và active_gpus={active_gpus}."
    )


def resolve_recipe_training_plan(
    model_key: str,
    recipe_id: str,
    seed: int,
    hardware_profile: str | None = None,
    smoke_mode: bool = True,
    actual_num_gpus: int | None = None,
    variant: str = "nano",
    configs: ProjectConfigs | None = None,
    recipes_cfg: TrainingRecipesConfig | None = None,
    work_dir: Path | None = None,
    epochs_override: int | None = None,
    execution_mode_override: str | None = None,
) -> dict[str, Any]:
    """Tổng hợp kế hoạch huấn luyện chi tiết cho 1 cặp `(model_key, recipe_id, seed)`.

    Tự động xử lý:
    - Khi độ phân giải cao (`imgsz >= 768`) trên GPU 8GB (`vram_gb_per_gpu <= 8`),
      giảm một nửa `micro_batch_size` (tối thiểu 1) và nhân đôi `grad_accum_steps` để
      vẫn bảo toàn tuyệt đối `effective_batch_size == 16` mà không bị OOM.
    - Sinh `ultralytics_global_batch` và `ultralytics_nominal_batch_size=16` (`nbs=16`).
    """
    cfg = configs or load_all_configs()
    recipes = recipes_cfg or load_training_recipes_config(cfg.root_dir)

    m_key = model_key.strip().lower()
    if m_key not in cfg.models.models:
        raise ValueError(f"model_key='{model_key}' không hợp lệ: {sorted(cfg.models.models)}")
    if recipe_id not in recipes.recipes:
        raise ValueError(f"recipe_id='{recipe_id}' không hợp lệ: {sorted(recipes.recipes)}")

    model_spec = cfg.models.models[m_key]
    if variant not in model_spec.variants:
        raise ValueError(f"Biến thể '{variant}' không tồn tại cho '{m_key}'.")
    variant_spec = model_spec.variants[variant]
    recipe = recipes.recipes[recipe_id]

    active_profile = hardware_profile or detect_hardware_profile()
    if active_profile not in cfg.hardware.profiles:
        active_profile = "local_rtx5060_cu128"
    profile = cfg.hardware.profiles[active_profile]

    fair = cfg.hardware.fair_training_spec
    target_eff = fair.effective_batch_size
    active_gpus = actual_num_gpus if actual_num_gpus is not None else profile.num_gpus
    if active_gpus <= 0:
        raise ValueError(f"actual_num_gpus phải > 0, nhận được: {active_gpus}")

    resolved_imgsz = recipe.rfdetr_resolution if m_key == "rf_detr" else recipe.imgsz
    base_micro = profile.per_model_batch[m_key].micro_batch_size
    adjusted_micro = (
        max(1, base_micro // 2)
        if (profile.vram_gb_per_gpu <= 8 and resolved_imgsz >= 768)
        else base_micro
    )
    micro_batch, grad_accum = _select_compatible_micro_batch(
        adjusted_micro, active_gpus, target_eff
    )
    effective_batch = micro_batch * grad_accum * active_gpus
    if effective_batch != target_eff:
        raise AssertionError(
            f"Vi phạm Hardware Parity: {effective_batch} != {target_eff} ({m_key}, {recipe_id})"
        )

    if execution_mode_override is not None:
        execution_mode = execution_mode_override.strip()
        if not execution_mode:
            raise ValueError("execution_mode_override không được rỗng.")
        effective_smoke_mode = execution_mode == "smoke"
    else:
        execution_mode = "smoke" if smoke_mode else "full"
        effective_smoke_mode = bool(smoke_mode)

    if epochs_override is not None:
        epochs = int(epochs_override)
        if epochs <= 0:
            raise ValueError(f"epochs_override phải > 0, nhận được: {epochs}")
    else:
        epochs = fair.smoke_epochs if effective_smoke_mode else fair.epochs

    lr = recipe.yolo_family.lr0 if m_key == "yolo26" else recipe.detr_family.lr
    lr_backbone = None if m_key == "yolo26" else recipe.detr_family.lr_backbone

    base_work = (work_dir or resolve_work_dir(cfg.root_dir)).resolve()
    run_id = f"{m_key}__{recipe_id}__seed{seed}__{active_profile}__{execution_mode}"
    output_dir = base_work / "runs" / "step5_training" / m_key / run_id

    env_workers = os.environ.get("VN_TRAFFIC_NUM_WORKERS")
    resolved_workers = (
        int(env_workers)
        if env_workers is not None and env_workers.strip() != ""
        else (0 if os.name == "nt" else profile.num_workers)
    )

    return {
        "run_id": run_id,
        "model_key": m_key,
        "display_name": model_spec.display_name,
        "family": model_spec.family,
        "variant": variant,
        "checkpoint_id": variant_spec.checkpoint_id,
        "license": model_spec.license,
        "commercial_safe": model_spec.commercial_safe,
        "recipe_id": recipe_id,
        "recipe_title": recipe.vi_title,
        "seed": int(seed),
        "execution_mode": execution_mode,
        "smoke_mode": effective_smoke_mode,
        "hardware_profile": active_profile,
        "environment": profile.environment,
        "gpu_name": profile.gpu_name,
        "vram_gb_per_gpu": profile.vram_gb_per_gpu,
        "active_gpus": active_gpus,
        "precision": profile.precision,
        "num_workers": resolved_workers,
        "imgsz": resolved_imgsz,
        "epochs": epochs,
        "micro_batch_size": micro_batch,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": effective_batch,
        "ultralytics_global_batch": micro_batch * active_gpus,
        "ultralytics_nominal_batch_size": target_eff,
        "lr": lr,
        "lr_backbone": lr_backbone,
        "conf_sweep": list(recipe.conf_sweep),
        "seeds_for_mode": list(recipe.smoke_seeds if effective_smoke_mode else recipe.full_seeds),
        "detr_family": recipe.detr_family.model_dump(),
        "yolo_family": recipe.yolo_family.model_dump(),
        "output_dir": str(output_dir),
    }


def save_run_artifacts(
    run_dir: Path,
    summary: dict[str, Any],
    epoch_history: list[dict[str, Any]] | pd.DataFrame,
    threshold_sweep: list[dict[str, Any]] | pd.DataFrame,
) -> dict[str, Path]:
    """Lưu đồng bộ 3 artifact chuẩn của mỗi lượt train vào `run_dir`."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "run_summary.json"
    history_path = out_dir / "epoch_history.csv"
    sweep_path = out_dir / "threshold_sweep.csv"

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    hist_df = (
        epoch_history.copy()
        if isinstance(epoch_history, pd.DataFrame)
        else pd.DataFrame(epoch_history)
    )
    hist_df.to_csv(history_path, index=False, encoding="utf-8")

    sweep_df = (
        threshold_sweep.copy()
        if isinstance(threshold_sweep, pd.DataFrame)
        else pd.DataFrame(threshold_sweep)
    )
    sweep_df.to_csv(sweep_path, index=False, encoding="utf-8")

    return {
        "run_summary": summary_path,
        "epoch_history": history_path,
        "threshold_sweep": sweep_path,
    }


def collect_all_run_summaries(
    runs_root: Path,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Quét đệ quy toàn bộ `run_summary.json` dưới `runs_root` (hỗ trợ gộp cả Local + Kaggle).

    Trả về:
        - `runs_df`: Bảng tổng hợp mỗi hàng là 1 run (`run_id`, `model_key`, `recipe_id`,
          `seed`, `hardware_profile`, `best_f1`, `best_conf`, `precision`, `recall`, ...).
        - `histories`: `dict[run_id, DataFrame]` đọc từ `epoch_history.csv`.
        - `sweeps`: `dict[run_id, DataFrame]` đọc từ `threshold_sweep.csv`.
    """
    root = Path(runs_root)
    if not root.exists():
        return pd.DataFrame(), {}, {}

    rows: list[dict[str, Any]] = []
    histories: dict[str, pd.DataFrame] = {}
    sweeps: dict[str, pd.DataFrame] = {}

    for summary_file in sorted(root.rglob("run_summary.json")):
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
        run_id = str(payload.get("run_id") or summary_file.parent.name)
        payload["run_id"] = run_id
        payload["run_dir"] = str(summary_file.parent)
        rows.append(payload)

        hist_file = summary_file.parent / "epoch_history.csv"
        if hist_file.is_file() and hist_file.stat().st_size > 0:
            histories[run_id] = pd.read_csv(hist_file)

        sweep_file = summary_file.parent / "threshold_sweep.csv"
        if sweep_file.is_file() and sweep_file.stat().st_size > 0:
            sweeps[run_id] = pd.read_csv(sweep_file)

    runs_df = pd.DataFrame(rows)
    if not runs_df.empty and {"model_key", "recipe_id", "seed"}.issubset(runs_df.columns):
        runs_df = runs_df.sort_values(
            ["model_key", "recipe_id", "hardware_profile", "seed"]
            if "hardware_profile" in runs_df.columns
            else ["model_key", "recipe_id", "seed"]
        ).reset_index(drop=True)
    return runs_df, histories, sweeps
