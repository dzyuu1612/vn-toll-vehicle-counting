"""Gói huấn luyện thống nhất Step 5: 3 Training Recipes × 4 Mô hình (Local & Kaggle)."""

from vn_traffic.training.common import (
    collect_all_run_summaries,
    get_peak_vram_mb,
    reset_peak_vram_stats,
    resolve_recipe_training_plan,
    resolve_work_dir,
    save_run_artifacts,
    seed_everything,
)
from vn_traffic.training.hf_trainer import (
    CocoHFDetectionDataset,
    make_hf_detection_collate_fn,
    train_hf_detector,
)
from vn_traffic.training.plots import (
    plot_cross_model_recipe_overview,
    plot_model_recipe_dashboard,
)
from vn_traffic.training.rfdetr_trainer import (
    filter_rfdetr_train_kwargs,
    train_rfdetr_detector,
)
from vn_traffic.training.threshold_eval import (
    evaluate_predictions_at_thresholds,
    load_coco_gt_by_image,
    run_val_threshold_sweep,
    select_best_threshold,
)
from vn_traffic.training.yolo26_trainer import train_yolo26_detector

__all__ = [
    "CocoHFDetectionDataset",
    "collect_all_run_summaries",
    "evaluate_predictions_at_thresholds",
    "filter_rfdetr_train_kwargs",
    "get_peak_vram_mb",
    "load_coco_gt_by_image",
    "make_hf_detection_collate_fn",
    "plot_cross_model_recipe_overview",
    "plot_model_recipe_dashboard",
    "reset_peak_vram_stats",
    "resolve_recipe_training_plan",
    "resolve_work_dir",
    "run_val_threshold_sweep",
    "save_run_artifacts",
    "seed_everything",
    "select_best_threshold",
    "train_hf_detector",
    "train_rfdetr_detector",
    "train_yolo26_detector",
]
