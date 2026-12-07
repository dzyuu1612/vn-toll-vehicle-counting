"""Unit tests cho Step 5: 3 Training Recipes, Hardware Parity=16, Threshold Sweep, HF Dataset & Plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
import torch
from PIL import Image

from vn_traffic.config import (
    TrainingRecipesConfig,
    get_project_root,
    load_all_configs,
    load_training_recipes_config,
)
from vn_traffic.detectors.base import BaseDetector
from vn_traffic.training.common import (
    collect_all_run_summaries,
    resolve_recipe_training_plan,
    save_run_artifacts,
    seed_everything,
)
from vn_traffic.training.hf_trainer import (
    CocoHFDetectionDataset,
    make_hf_detection_collate_fn,
)
from vn_traffic.training.plots import (
    plot_cross_model_recipe_overview,
    plot_model_recipe_dashboard,
)
from vn_traffic.training.rfdetr_trainer import filter_rfdetr_train_kwargs
from vn_traffic.training.threshold_eval import (
    evaluate_predictions_at_thresholds,
    load_coco_gt_by_image,
    run_val_threshold_sweep,
    select_best_threshold,
)


@pytest.fixture(scope="module")
def project_configs():
    return load_all_configs(get_project_root())


@pytest.fixture(scope="module")
def recipes_cfg():
    return load_training_recipes_config(get_project_root())


def test_training_recipes_yaml_valid_and_div32(recipes_cfg: TrainingRecipesConfig) -> None:
    """Xác minh đúng 3 recipes, `rfdetr_resolution % 32 == 0` và `smoke_seeds` đa seed ở Cách 3."""
    assert set(recipes_cfg.recipes.keys()) == {
        "recipe_a_baseline_balanced",
        "recipe_b_small_obj_vn_dense",
        "recipe_c_fast_regularized_edge",
    }
    r_a = recipes_cfg.recipes["recipe_a_baseline_balanced"]
    r_b = recipes_cfg.recipes["recipe_b_small_obj_vn_dense"]
    r_c = recipes_cfg.recipes["recipe_c_fast_regularized_edge"]

    assert r_a.rfdetr_resolution == 640
    assert r_b.rfdetr_resolution == 768
    assert r_b.high_res_max == 960
    assert r_c.rfdetr_resolution == 512
    assert r_c.smoke_seeds == [7, 42]
    assert r_c.full_seeds == [7, 42, 999]
    assert len(r_c.smoke_seeds) >= 2

    # Kiểm tra validator từ chối resolution không chia hết cho 32
    bad_payload = recipes_cfg.model_dump()
    bad_payload["recipes"]["recipe_a_baseline_balanced"]["rfdetr_resolution"] = 650
    with pytest.raises(ValueError, match="chia hết cho 32"):
        TrainingRecipesConfig.model_validate(bad_payload)


def test_hardware_parity_16_all_models_recipes_profiles_and_1gpu_fallback(
    project_configs, recipes_cfg, tmp_path: Path
) -> None:
    """Bất biến `micro_batch_size * grad_accum_steps * active_gpus == 16` cho mọi tổ hợp."""
    models = ("rf_detr", "d_fine", "rt_detr_v2", "yolo26")
    recipes = (
        "recipe_a_baseline_balanced",
        "recipe_b_small_obj_vn_dense",
        "recipe_c_fast_regularized_edge",
    )
    hw_cases = [
        ("local_rtx5060_cu128", None),
        ("kaggle_t4x2", None),
        ("kaggle_t4x2", 1),
    ]

    for m_key in models:
        for r_id in recipes:
            for hp, num_gpus in hw_cases:
                plan = resolve_recipe_training_plan(
                    model_key=m_key,
                    recipe_id=r_id,
                    seed=42,
                    hardware_profile=hp,
                    smoke_mode=True,
                    actual_num_gpus=num_gpus,
                    configs=project_configs,
                    recipes_cfg=recipes_cfg,
                    work_dir=tmp_path,
                )
                assert (
                    plan["micro_batch_size"] * plan["grad_accum_steps"] * plan["active_gpus"]
                    == 16
                )
                assert plan["effective_batch_size"] == 16
                assert plan["ultralytics_nominal_batch_size"] == 16
                assert plan["ultralytics_global_batch"] == (
                    plan["micro_batch_size"] * plan["active_gpus"]
                )

    # Kiểm tra riêng high-res Recipe B (768) trên RTX 5060 (8GB) phải hạ micro-batch & tăng accum
    plan_rf_a = resolve_recipe_training_plan(
        "rf_detr", "recipe_a_baseline_balanced", 42, "local_rtx5060_cu128",
        configs=project_configs, recipes_cfg=recipes_cfg, work_dir=tmp_path,
    )
    plan_rf_b = resolve_recipe_training_plan(
        "rf_detr", "recipe_b_small_obj_vn_dense", 42, "local_rtx5060_cu128",
        configs=project_configs, recipes_cfg=recipes_cfg, work_dir=tmp_path,
    )
    assert plan_rf_a["micro_batch_size"] == 2 and plan_rf_a["grad_accum_steps"] == 8
    assert plan_rf_b["micro_batch_size"] == 1 and plan_rf_b["grad_accum_steps"] == 16

    # Kiểm tra chế độ Pilot (`epochs_override` + `execution_mode_override="pilot"`)
    pilot_plan = resolve_recipe_training_plan(
        model_key="d_fine",
        recipe_id="recipe_a_baseline_balanced",
        seed=42,
        hardware_profile="local_rtx5060_cu128",
        smoke_mode=False,
        configs=project_configs,
        recipes_cfg=recipes_cfg,
        work_dir=tmp_path,
        epochs_override=12,
        execution_mode_override="pilot",
    )
    assert pilot_plan["epochs"] == 12
    assert pilot_plan["execution_mode"] == "pilot"
    assert pilot_plan["smoke_mode"] is False
    assert pilot_plan["effective_batch_size"] == 16
    assert pilot_plan["run_id"] == "d_fine__recipe_a_baseline_balanced__seed42__local_rtx5060_cu128__pilot"


def test_threshold_eval_exact_math_and_best_selection(tmp_path: Path) -> None:
    """Kiểm tra khớp hộp greedy IoU=0.50, tính P/R/F1/Macro-F1 và chọn ngưỡng tối ưu."""
    class_names = {0: "motorbike", 2: "car"}
    gt_by_image = {
        "img1.jpg": (
            np.array([[10, 10, 50, 50], [100, 100, 160, 160]], dtype=np.float32),
            np.array([0, 2], dtype=np.int64),
        ),
        "img2.jpg": (
            np.array([[20, 20, 60, 60]], dtype=np.float32),
            np.array([0], dtype=np.int64),
        ),
    }
    # img1: motorbike khớp (0.85), duplicate motorbike (0.40 -> FP!), car khớp (0.60)
    # img2: motorbike khớp (0.30)
    preds_by_image = {
        "img1.jpg": (
            np.array(
                [[10, 10, 50, 50], [11, 11, 51, 51], [100, 100, 160, 160]],
                dtype=np.float32,
            ),
            np.array([0.85, 0.40, 0.60], dtype=np.float32),
            np.array([0, 0, 2], dtype=np.int64),
        ),
        "img2.jpg": (
            np.array([[20, 20, 60, 60]], dtype=np.float32),
            np.array([0.30], dtype=np.float32),
            np.array([0], dtype=np.int64),
        ),
    }

    rows = evaluate_predictions_at_thresholds(
        gt_by_image=gt_by_image,
        preds_by_image=preds_by_image,
        conf_thresholds=[0.25, 0.35, 0.50],
        class_names=class_names,
        iou_threshold=0.50,
    )
    assert [r["conf"] for r in rows] == [0.25, 0.35, 0.50]

    # Ở conf=0.25: TP=3 (m1, car, m2), FP=1 (dup m1), FN=0 -> P=3/4=0.75, R=1.0, F1=2*0.75*1/1.75
    r025 = rows[0]
    assert (r025["tp"], r025["fp"], r025["fn"]) == (3, 1, 0)
    assert r025["precision"] == pytest.approx(0.75, abs=1e-5)
    assert r025["recall"] == pytest.approx(1.0, abs=1e-5)

    # Ở conf=0.35: dup m1 (0.40) vẫn giữ, m2 (0.30) bị lọc -> TP=2, FP=1, FN=1 -> P=2/3, R=2/3
    r035 = rows[1]
    assert (r035["tp"], r035["fp"], r035["fn"]) == (2, 1, 1)

    # Ở conf=0.50: dup (0.40) & m2 (0.30) đều bị lọc -> TP=2, FP=0, FN=1 -> P=1.0, R=2/3, F1=0.8
    r050 = rows[2]
    assert (r050["tp"], r050["fp"], r050["fn"]) == (2, 0, 1)
    assert r050["f1"] == pytest.approx(0.8, abs=1e-5)

    best = select_best_threshold(rows)
    assert best["conf"] == 0.25  # F1 = 0.857143 > 0.80

    # Test load_coco_gt_by_image + run_val_threshold_sweep bằng mock detector
    val_dir = tmp_path / "coco_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 200), color=(30, 60, 90)).save(val_dir / "v1.jpg")
    coco_json = val_dir / "_annotations.coco.json"
    coco_json.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "v1.jpg", "width": 200, "height": 200}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 40, 40], "area": 1600, "iscrowd": 0}
                ],
                "categories": [{"id": 0, "name": "motorbike"}],
            }
        ),
        encoding="utf-8",
    )

    class _MockDetector(BaseDetector):
        model_key = "mock"
        class_names = {0: "motorbike"}

        def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
            return sv.Detections(
                xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
                confidence=np.array([0.75], dtype=np.float32),
                class_id=np.array([0], dtype=np.int64),
            )

    paths, loaded_gt = load_coco_gt_by_image(coco_json, val_dir)
    assert "v1.jpg" in paths and len(loaded_gt["v1.jpg"][0]) == 1
    sweep_rows, best_row = run_val_threshold_sweep(
        detector=_MockDetector(),
        val_coco_json=coco_json,
        val_images_dir=val_dir,
        conf_thresholds=[0.2, 0.5],
        class_names={0: "motorbike"},
    )
    assert len(sweep_rows) == 2
    assert best_row["f1"] == pytest.approx(1.0)
    assert best_row["conf"] == 0.2


def test_coco_hf_dataset_and_collate_all_aug_profiles(tmp_path: Path) -> None:
    """Kiểm tra CocoHFDetectionDataset trên cả 3 aug_profile và `make_hf_detection_collate_fn`."""
    img_dir = tmp_path / "hf_train"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        Image.new("RGB", (120, 90), color=(40 + i * 20, 80, 120)).save(img_dir / f"im{i}.jpg")
    coco_json = img_dir / "_annotations.coco.json"
    coco_json.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "im0.jpg", "width": 120, "height": 90},
                    {"id": 2, "file_name": "im1.jpg", "width": 120, "height": 90},
                ],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 0, "bbox": [10, 15, 30, 20], "area": 600, "iscrowd": 0},
                    {"id": 11, "image_id": 2, "category_id": 2, "bbox": [20, 25, 40, 30], "area": 1200, "iscrowd": 0},
                ],
            }
        ),
        encoding="utf-8",
    )

    class _FakeImageProcessor:
        def __call__(self, images, annotations=None, return_tensors="pt"):
            arr = np.asarray(images, dtype=np.float32).transpose(2, 0, 1) / 255.0
            t = torch.from_numpy(arr).unsqueeze(0)
            lbl = {
                "class_labels": torch.tensor([a["category_id"] for a in annotations["annotations"]], dtype=torch.long),
                "boxes": torch.tensor([a["bbox"] for a in annotations["annotations"]], dtype=torch.float32),
            }
            return {"pixel_values": t, "labels": [lbl]}

    proc = _FakeImageProcessor()
    collate = make_hf_detection_collate_fn()
    for aug in ("standard", "vn_night_rain_dense", "strong_regularized"):
        ds = CocoHFDetectionDataset(
            coco_json_path=coco_json,
            images_dir=img_dir,
            image_processor=proc,
            is_train=True,
            aug_profile=aug,
            seed=42,
        )
        assert len(ds) == 2
        batch = collate([ds[0], ds[1]])
        assert batch["pixel_values"].shape == (2, 3, 90, 120)
        assert len(batch["labels"]) == 2
        for box in batch["labels"][0]["boxes"]:
            assert box[0] >= 0.0 and box[2] > 0.0


def test_filter_rfdetr_train_kwargs_validates_against_trainconfig() -> None:
    """Mọi kwarg hợp lệ từ TrainConfig được giữ lại; tham số lạ bị loại sạch."""
    filtered = filter_rfdetr_train_kwargs(
        {
            "dataset_dir": "data/processed/vn6_coco",
            "epochs": 2,
            "lr": 1e-4,
            "resolution": 640,
            "compute_val_loss": True,
            "tensorboard": False,
            "wandb": False,
            "progress_bar": None,
            "run_test": False,
            "non_existent_bogus_kwarg": 123,
        }
    )
    assert "non_existent_bogus_kwarg" not in filtered
    assert filtered["resolution"] == 640
    assert filtered["epochs"] == 2
    assert filtered["compute_val_loss"] is True
    assert "progress_bar" in filtered and filtered["progress_bar"] is None


def test_collect_summaries_and_plots_rendering(tmp_path: Path) -> None:
    """Kiểm tra save_run_artifacts, collect_all_run_summaries và xuất đủ PNG từ plots.py."""
    seed_everything(42)
    runs_root = tmp_path / "runs" / "step5_training"
    models = ("rf_detr", "d_fine", "rt_detr_v2", "yolo26")
    recipes = {
        "recipe_a_baseline_balanced": ([42], [0.20, 0.25, 0.30, 0.35, 0.40]),
        "recipe_b_small_obj_vn_dense": ([42], [0.15, 0.20, 0.25, 0.30, 0.35]),
        "recipe_c_fast_regularized_edge": ([7, 42], [0.25, 0.30, 0.35, 0.45, 0.50]),
    }

    for m_idx, m_key in enumerate(models):
        for r_idx, (r_id, (seeds, confs)) in enumerate(recipes.items()):
            for seed in seeds:
                run_id = f"{m_key}__{r_id}__seed{seed}__local_rtx5060_cu128__smoke"
                run_dir = runs_root / m_key / run_id
                base_f1 = 0.70 + 0.03 * m_idx + 0.02 * r_idx + (0.01 if seed == 42 else 0.0)
                best_conf = confs[2]
                summary = {
                    "run_id": run_id,
                    "model_key": m_key,
                    "display_name": m_key.upper(),
                    "license": "AGPL-3.0" if m_key == "yolo26" else "Apache-2.0",
                    "commercial_safe": m_key != "yolo26",
                    "recipe_id": r_id,
                    "seed": seed,
                    "hardware_profile": "local_rtx5060_cu128",
                    "execution_mode": "smoke",
                    "imgsz": 768 if "small_obj" in r_id else 640,
                    "effective_batch_size": 16,
                    "lr": 1e-4,
                    "best_conf": best_conf,
                    "best_precision": round(base_f1 + 0.03, 4),
                    "best_recall": round(base_f1 - 0.02, 4),
                    "best_f1": round(base_f1, 4),
                    "best_macro_f1": round(base_f1 - 0.03, 4),
                    "train_time_s": 12.5 + m_idx * 3.0 + r_idx * 2.0,
                    "peak_vram_mb": 1400.0 + m_idx * 250.0 + r_idx * 400.0,
                }
                history = [
                    {
                        "epoch": 1,
                        "train_loss": 2.4 - 0.1 * m_idx,
                        "eval_loss": 2.2 - 0.1 * m_idx,
                        "lr": 1e-4,
                        "epoch_time_s": 6.0,
                        "peak_vram_mb": summary["peak_vram_mb"],
                    },
                    {
                        "epoch": 2,
                        "train_loss": 1.6 - 0.1 * m_idx,
                        "eval_loss": 1.5 - 0.1 * m_idx,
                        "lr": 5e-5,
                        "epoch_time_s": 6.5,
                        "peak_vram_mb": summary["peak_vram_mb"],
                    },
                ]
                sweep = [
                    {
                        "conf": c,
                        "precision": min(0.99, 0.60 + c * 0.7),
                        "recall": max(0.20, 0.95 - c * 0.6),
                        "f1": round(base_f1 if c == best_conf else base_f1 - abs(c - best_conf) * 0.4, 4),
                        "macro_f1": round(base_f1 - 0.04, 4),
                    }
                    for c in confs
                ]
                save_run_artifacts(run_dir, summary, history, sweep)

    runs_df, histories, sweeps = collect_all_run_summaries(runs_root)
    assert len(runs_df) == 16  # 4 models * (1 + 1 + 2 seeds)
    assert len(histories) == 16
    assert len(sweeps) == 16

    dash_path = tmp_path / "figs" / "dash_rf_detr.png"
    plot_model_recipe_dashboard("rf_detr", histories, sweeps, runs_df, dash_path)
    assert dash_path.is_file() and dash_path.stat().st_size > 10_000

    overview_paths = plot_cross_model_recipe_overview(
        runs_df=runs_df,
        all_histories=histories,
        all_sweeps=sweeps,
        save_dir=tmp_path / "figs",
    )
    assert set(overview_paths.keys()) == {
        "loss_and_lr",
        "threshold_prf1",
        "multiseed_and_hardware",
        "heatmap",
    }
    for p in overview_paths.values():
        assert p.is_file() and p.stat().st_size > 10_000

    # Kiểm tra bảo vệ all-NaN f1 trong plots.py không gây ValueError
    nan_sweeps = {k: v.assign(f1=np.nan) for k, v in sweeps.items()}
    nan_dash = tmp_path / "figs" / "dash_nan.png"
    plot_model_recipe_dashboard("rf_detr", histories, nan_sweeps, runs_df, nan_dash)
    assert nan_dash.is_file() and nan_dash.stat().st_size > 10_000
