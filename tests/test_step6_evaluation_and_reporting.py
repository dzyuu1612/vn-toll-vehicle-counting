"""Unit tests cho Step 6: Detection (COCOeval), MOT (HOTA/MOTA/IDF1), Counting, Scorecard, 6 Charts & Excel/CSV."""

from __future__ import annotations

import json
import math
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from vn_traffic.config import get_project_root, load_all_configs
from vn_traffic.evaluation import (
    compute_company_scorecard,
    evaluate_coco_detection,
    evaluate_mot_dataset,
    evaluate_mot_sequence,
    evaluate_station_counts,
    parse_mot_csv,
)
from vn_traffic.reporting import (
    export_benchmark_excel_and_csv,
    plot_commercial_decision_scorecard,
    plot_counting_scatter_and_slices,
    plot_cpu_gpu_latency_breakdown,
    plot_pareto_map_vs_fps,
    plot_per_class_ap_and_confusion,
    plot_radar_4models,
)


@pytest.fixture(scope="module")
def taxonomy():
    return load_all_configs(get_project_root()).taxonomy


def _write_sample_coco_gt(path: Path) -> Path:
    payload = {
        "categories": [
            {"id": 0, "name": "motorbike"},
            {"id": 1, "name": "bicycle"},
            {"id": 2, "name": "car"},
            {"id": 3, "name": "bus"},
            {"id": 4, "name": "truck"},
            {"id": 5, "name": "container_trailer"},
        ],
        "images": [
            {"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480, "stratum": "day_clear"},
            {"id": 2, "file_name": "img2.jpg", "width": 640, "height": 480, "stratum": "night_glare"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 2, "bbox": [100, 100, 80, 60], "area": 4800, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 4, "bbox": [200, 150, 120, 90], "area": 10800, "iscrowd": 0},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_coco_detection_empty_and_perfect_and_confusion(tmp_path: Path, taxonomy) -> None:
    gt_path = _write_sample_coco_gt(tmp_path / "gt.coco.json")

    # 1. Empty predictions -> safe 0.0 without crash
    empty_res = evaluate_coco_detection(gt_path, [], taxonomy, operating_conf=0.25)
    assert empty_res["map_50_95"] == 0.0
    assert empty_res["map_50"] == 0.0
    assert empty_res["f1"] == 0.0
    assert empty_res["fn"] == 2
    assert len(empty_res["confusion_matrix"]["labels"]) == 7
    assert empty_res["confusion_matrix"]["matrix"][2][6] == 1  # car missed (FN)
    assert empty_res["confusion_matrix"]["matrix"][4][6] == 1  # truck missed (FN)

    # 2. Perfect predictions
    perfect_preds = [
        {"image_id": 1, "category_id": 2, "bbox": [100, 100, 80, 60], "score": 0.95},
        {"image_id": 2, "category_id": 4, "bbox": [200, 150, 120, 90], "score": 0.90},
    ]
    perf_res = evaluate_coco_detection(gt_path, perfect_preds, taxonomy, operating_conf=0.25)
    assert perf_res["map_50"] == pytest.approx(1.0, abs=1e-4)
    assert perf_res["map_50_95"] == pytest.approx(1.0, abs=1e-4)
    assert perf_res["f1"] == pytest.approx(1.0, abs=1e-6)
    assert perf_res["macro_f1"] == pytest.approx(1.0, abs=1e-6)
    assert perf_res["per_class_ap50"]["car"] == pytest.approx(1.0, abs=1e-4)
    assert perf_res["per_class_ap50"]["truck"] == pytest.approx(1.0, abs=1e-4)
    assert perf_res["per_stratum"]["day_clear"]["f1"] == pytest.approx(1.0, abs=1e-6)
    assert perf_res["per_stratum"]["night_glare"]["f1"] == pytest.approx(1.0, abs=1e-6)

    # 3. Cross-class confusion (car predicted as truck + 1 background FP)
    confused_preds = [
        {"image_id": 1, "category_id": 4, "bbox": [100, 100, 80, 60], "score": 0.85},
        {"image_id": 1, "category_id": 0, "bbox": [10, 10, 30, 30], "score": 0.60},
    ]
    conf_res = evaluate_coco_detection(gt_path, confused_preds, taxonomy, operating_conf=0.25)
    cm = conf_res["confusion_matrix"]["matrix"]
    assert cm[2][4] == 1  # GT car -> Pred truck
    assert cm[6][0] == 1  # Background -> Pred motorbike (FP)
    assert cm[4][6] == 1  # GT truck missed (FN)


def test_mot_exact_math_and_dataset_aggregation(tmp_path: Path) -> None:
    # Verify MOTChallenge 1.1 CSV parser
    csv_path = tmp_path / "gt.txt"
    csv_path.write_text(
        "frame,id,bb_left,bb_top,bb_width,bb_height,conf,class_id,visibility\n"
        "1,1,10,10,50,50,1,2,1.0\n"
        "2,1,12,10,50,50,1,2,1.0\n",
        encoding="utf-8",
    )
    parsed = parse_mot_csv(csv_path)
    assert set(parsed.keys()) == {1, 2}
    assert parsed[1][0]["xyxy"] == [10.0, 10.0, 60.0, 60.0]

    # Case A: 4-frame single GT track broken into pred_id=1 (frames 1-2) and pred_id=2 (frames 3-4)
    gt_4 = {f: [{"track_id": 1, "xyxy": [0.0, 0.0, 100.0, 100.0]}] for f in range(1, 5)}
    pred_split = {
        1: [{"track_id": 10, "xyxy": [0.0, 0.0, 100.0, 100.0]}],
        2: [{"track_id": 10, "xyxy": [0.0, 0.0, 100.0, 100.0]}],
        3: [{"track_id": 20, "xyxy": [0.0, 0.0, 100.0, 100.0]}],
        4: [{"track_id": 20, "xyxy": [0.0, 0.0, 100.0, 100.0]}],
    }
    res_split = evaluate_mot_sequence(gt_4, pred_split, iou_threshold=0.50)
    assert res_split["tp"] == 4
    assert res_split["fp"] == 0
    assert res_split["fn"] == 0
    assert res_split["idsw"] == 1
    assert res_split["fragmentations"] == 0
    assert res_split["mota"] == pytest.approx(0.75, abs=1e-6)
    assert res_split["motp"] == pytest.approx(1.0, abs=1e-6)
    assert res_split["idf1"] == pytest.approx(0.50, abs=1e-6)
    assert res_split["deta"] == pytest.approx(1.0, abs=1e-6)
    assert res_split["assa"] == pytest.approx(0.50, abs=1e-6)
    assert res_split["hota"] == pytest.approx(math.sqrt(0.50), abs=1e-5)

    # Case B: Fragmentation when frame 2 is missed then recovered on frame 3
    gt_3 = {f: [{"track_id": 1, "xyxy": [0.0, 0.0, 50.0, 50.0]}] for f in (1, 2, 3)}
    pred_gap = {
        1: [{"track_id": 1, "xyxy": [0.0, 0.0, 50.0, 50.0]}],
        2: [],
        3: [{"track_id": 1, "xyxy": [0.0, 0.0, 50.0, 50.0]}],
    }
    res_gap = evaluate_mot_sequence(gt_3, pred_gap, iou_threshold=0.50)
    assert res_gap["fn"] == 1
    assert res_gap["idsw"] == 0
    assert res_gap["fragmentations"] == 1

    # Case C: Global aggregation across unequal-length clips (4 vs 1) != naive clip mean
    clip_perfect = {1: [{"track_id": 5, "xyxy": [0.0, 0.0, 50.0, 50.0]}]}
    ds_res = evaluate_mot_dataset(
        [("clip_a", gt_4, pred_split), ("clip_b", clip_perfect, clip_perfect)],
        iou_threshold=0.50,
    )
    # Total GT = 5, IDSW = 1, FP = 0, FN = 0 -> MOTA = 1 - 1/5 = 0.80 (naive mean would be (0.75+1.0)/2 = 0.875!)
    assert ds_res["total_gt"] == 5
    assert ds_res["mota"] == pytest.approx(0.80, abs=1e-6)
    # Global IDTP = 2 + 1 = 3, IDFN = 2, IDFP = 2 -> IDF1 = 6 / 10 = 0.60
    assert ds_res["idf1"] == pytest.approx(0.60, abs=1e-6)


def test_counting_metrics_zero_buckets_and_directional_confusion(taxonomy) -> None:
    gt_df = pd.DataFrame(
        [
            {"video_id": "v1", "bucket_start_utc": "2026-01-01T08:00:00Z", "direction": "inbound", "line_id": "g1", "class_name": "car", "gt_count": 4, "stratum": "day_clear"},
            {"video_id": "v1", "bucket_start_utc": "2026-01-01T08:00:00Z", "direction": "outbound", "line_id": "g1", "class_name": "car", "gt_count": 0, "stratum": "day_clear"},
            {"video_id": "v1", "bucket_start_utc": "2026-01-01T08:05:00Z", "direction": "inbound", "line_id": "g1", "class_name": "motorbike", "gt_count": 0, "stratum": "night_glare"},
            {"video_id": "v2", "bucket_start_utc": "2026-01-01T09:00:00Z", "direction": "inbound", "line_id": "g1", "class_name": "truck", "gt_count": 6, "stratum": "rain_reflection"},
        ]
    )
    # Swap 2 cars from inbound -> outbound; keep 0/0 motorbike bucket; predict 4 trucks instead of 6
    pred_df = pd.DataFrame(
        [
            {"video_id": "v1", "bucket_start_utc": "2026-01-01T08:00:00Z", "direction": "inbound", "line_id": "g1", "class_name": "car", "pred_count": 2},
            {"video_id": "v1", "bucket_start_utc": "2026-01-01T08:00:00Z", "direction": "outbound", "line_id": "g1", "class_name": "car", "pred_count": 2},
            {"video_id": "v1", "bucket_start_utc": "2026-01-01T08:05:00Z", "direction": "inbound", "line_id": "g1", "class_name": "motorbike", "pred_count": 0},
            {"video_id": "v2", "bucket_start_utc": "2026-01-01T09:00:00Z", "direction": "inbound", "line_id": "g1", "class_name": "truck", "pred_count": 4},
        ]
    )
    res = evaluate_station_counts(gt_df, pred_df, taxonomy=taxonomy)
    # Abs errors: |2-4|=2, |2-0|=2, |0-0|=0, |4-6|=2 -> sum=6, total_gt=10
    assert res["mae"] == pytest.approx(6.0 / 4.0, abs=1e-6)
    assert res["rmse"] == pytest.approx(math.sqrt(12.0 / 4.0), abs=1e-6)
    assert res["wape"] == pytest.approx(0.60, abs=1e-6)
    assert res["counting_accuracy_pct"] == pytest.approx(40.0, abs=1e-4)
    # sMAPE: [2*2/6=0.666667, 2*2/2=2.0, 0/0->0.0, 2*2/10=0.4] -> mean = 3.066667/4 = 0.766667
    assert res["smape"] == pytest.approx((2.0 / 3.0 + 2.0 + 0.0 + 0.4) / 4.0, abs=1e-5)
    # MAPE nonzero: only gt>0 rows (car inbound: 2/4=0.5, truck inbound: 2/6=0.333333)
    assert res["nonzero_bucket_count"] == 2
    assert res["mape_nonzero"] == pytest.approx((0.5 + 1.0 / 3.0) / 2.0, abs=1e-5)
    # Directional swap: 2 vehicles swapped out of total_gt 10 -> 20.0%
    assert res["directional_confusion_pct"] == pytest.approx(20.0, abs=1e-4)
    assert set(res["per_class"].keys()) == {"motorbike", "bicycle", "car", "bus", "truck", "container_trailer"}
    assert "day_clear" in res["per_stratum"]
    assert "rain_reflection" in res["per_stratum"]
    assert len(res["scatter_points"]) == 4


def _build_mock_benchmark_payload(taxonomy) -> dict:
    classes = [c.name for c in sorted(taxonomy.classes, key=lambda c: c.id)]
    cm_labels = classes + ["background_fp_fn"]
    models = []
    specs = [
        ("rf_detr", "RF-DETR", "DETR-DINOv2", "Apache-2.0", True, 0.84, 0.81, 0.76, 95.5, 58.0, 8.2, 11.4, 30.8, 118.0),
        ("d_fine", "D-FINE", "Hybrid-DETR", "Apache-2.0", True, 0.80, 0.78, 0.73, 94.0, 86.0, 24.5, 31.2, 10.2, 41.0),
        ("rt_detr_v2", "RT-DETRv2", "Hybrid-DETR", "Apache-2.0", True, 0.77, 0.75, 0.71, 92.5, 79.0, 19.0, 26.0, 20.1, 78.0),
        ("yolo26", "YOLO26", "YOLO-NMS-Free", "AGPL-3.0", False, 0.78, 0.76, 0.72, 93.0, 145.0, 38.0, 46.5, 2.4, 9.5),
    ]
    for key, disp, fam, lic, safe, map50, f1, hota, cnt_acc, gpu_fps, ort_fps, ov_fps, params_m, mb in specs:
        models.append(
            {
                "model_key": key,
                "display_name": disp,
                "family": fam,
                "license": lic,
                "commercial_safe": safe,
                "tier_a_detection": {
                    "map_50": map50,
                    "map_50_95": round(map50 * 0.72, 4),
                    "precision": round(f1 + 0.02, 4),
                    "recall": round(f1 - 0.02, 4),
                    "f1": f1,
                    "per_class_ap50": {c: round(max(0.4, map50 - 0.03 * i), 4) for i, c in enumerate(classes)},
                    "per_class_f1": {c: round(max(0.4, f1 - 0.03 * i), 4) for i, c in enumerate(classes)},
                    "confusion_matrix": {
                        "labels": cm_labels,
                        "matrix": [[10 if r == c and r < 6 else 1 for c in range(7)] for r in range(7)],
                    },
                },
                "tier_b_mot": {
                    "hota": hota,
                    "deta": round(hota + 0.03, 4),
                    "assa": round(hota - 0.02, 4),
                    "mota": round(hota + 0.02, 4),
                    "motp": 0.82,
                    "idf1": round(hota + 0.01, 4),
                    "idp": 0.80,
                    "idr": 0.75,
                    "idsw": 2,
                    "fragmentations": 1,
                    "tp": 180,
                    "fp": 10,
                    "fn": 15,
                },
                "tier_c_counting": {
                    "mae": round((100.0 - cnt_acc) / 10.0, 3),
                    "rmse": round((100.0 - cnt_acc) / 7.0, 3),
                    "wape": round((100.0 - cnt_acc) / 100.0, 4),
                    "smape": round((100.0 - cnt_acc) / 90.0, 4),
                    "counting_accuracy_pct": cnt_acc,
                    "directional_confusion_pct": 1.2,
                    "per_stratum": {
                        "day_clear": {"num_rows": 4, "counting_accuracy_pct": min(99.0, cnt_acc + 2.0), "wape": max(0.01, (98.0 - cnt_acc) / 100.0)},
                        "night_glare": {"num_rows": 4, "counting_accuracy_pct": cnt_acc - 2.0, "wape": (102.0 - cnt_acc) / 100.0},
                        "rain_reflection": {"num_rows": 4, "counting_accuracy_pct": cnt_acc - 3.0, "wape": (103.0 - cnt_acc) / 100.0},
                        "peak_congestion": {"num_rows": 4, "counting_accuracy_pct": cnt_acc - 1.5, "wape": (101.5 - cnt_acc) / 100.0},
                        "high_speed": {"num_rows": 4, "counting_accuracy_pct": cnt_acc - 1.0, "wape": (101.0 - cnt_acc) / 100.0},
                    },
                    "scatter_points": [
                        {"gt_count": 10, "pred_count": 10, "class_name": "car", "stratum": "day_clear", "direction": "inbound"},
                        {"gt_count": 15, "pred_count": 14, "class_name": "motorbike", "stratum": "night_glare", "direction": "inbound"},
                        {"gt_count": 6, "pred_count": 5, "class_name": "truck", "stratum": "rain_reflection", "direction": "outbound"},
                    ],
                },
                "runtime": {
                    "params_m": params_m,
                    "onnx_export_status": "OK",
                    "onnx_size_mb": mb,
                    "gpu_fps": gpu_fps,
                    "gpu_mean_ms": round(1000.0 / gpu_fps, 2),
                    "gpu_p95_ms": round(1200.0 / gpu_fps, 2),
                    "peak_vram_mb": 950.0,
                    "cpu_ort_fps": ort_fps,
                    "cpu_ort_p95_ms": round(1200.0 / ort_fps, 2),
                    "cpu_openvino_fps": ov_fps,
                    "cpu_openvino_p95_ms": round(1200.0 / ov_fps, 2),
                    "cpu_openvino_precision_hint": "f32" if key == "rf_detr" else "default",
                    "e2e_detector_fps": round(gpu_fps * 0.7, 2),
                    "e2e_pipeline_fps": round(gpu_fps * 0.55, 2),
                    "tensorrt_probe": "NOT_INSTALLED (install tensorrt extra on deployment target)",
                },
            }
        )
    scorecard = compute_company_scorecard(models)
    return {
        "evaluation_mode": "UNIT_TEST_SYNTHETIC",
        "models": models,
        "scorecard": scorecard,
    }


def test_scorecard_charts_and_7sheet_excel_export(tmp_path: Path, taxonomy) -> None:
    payload = _build_mock_benchmark_payload(taxonomy)
    scorecard = payload["scorecard"]

    # Check Vietnamese recommendation tiers & license penalty
    tiers = {r["model_key"]: r["recommendation_tier"] for r in scorecard}
    assert tiers["yolo26"] == "Mốc tốc độ (Cần mua License Ultralytics)"
    assert "Khuyến nghị Production #1 (GPU)" in tiers.values()
    assert "Khuyến nghị Production (Cân bằng CPU/GPU)" in tiers.values()

    # Generate all 6 PNG charts
    fig_dir = tmp_path / "figures"
    best_key = next(r["model_key"] for r in scorecard if r["commercial_safe"])
    charts = [
        plot_pareto_map_vs_fps(payload["models"], fig_dir / "step6_01.png"),
        plot_radar_4models(payload["models"], fig_dir / "step6_02.png"),
        plot_per_class_ap_and_confusion(payload["models"], best_key, taxonomy, fig_dir / "step6_03.png"),
        plot_counting_scatter_and_slices(payload["models"], best_key, fig_dir / "step6_04.png"),
        plot_cpu_gpu_latency_breakdown(payload["models"], fig_dir / "step6_05.png"),
        plot_commercial_decision_scorecard(scorecard, fig_dir / "step6_06.png"),
    ]
    for p in charts:
        assert p.is_file() and p.stat().st_size > 2048

    # Generate 7-sheet Excel workbook + 7 Google Sheets CSVs
    excel_path = tmp_path / "exports" / "report.xlsx"
    csv_dir = tmp_path / "exports" / "sheets_csv"
    step5_mock = {
        "aggregated_leaderboard": [
            {
                "model_key": "rf_detr",
                "display_name": "RF-DETR",
                "license": "Apache-2.0",
                "recipe_id": "recipe_a_baseline_balanced",
                "num_runs": 1,
                "mean_best_f1": 0.72,
                "std_best_f1": 0.01,
                "mean_best_conf": 0.25,
                "mean_precision": 0.75,
                "mean_recall": 0.70,
                "mean_train_time_s": 120.5,
                "mean_peak_vram_mb": 2100.0,
            }
        ]
    }
    res = export_benchmark_excel_and_csv(payload, step5_mock, excel_path, csv_dir, taxonomy)
    assert res["num_charts_embedded"] == 3
    assert len(res["csv_paths"]) == 7
    for csv_p in res["csv_paths"]:
        assert Path(csv_p).is_file()

    empty_res = export_benchmark_excel_and_csv(
        {"models": [], "scorecard": []},
        None,
        tmp_path / "exports" / "empty.xlsx",
        tmp_path / "exports" / "empty_csv",
        taxonomy,
    )
    assert empty_res["num_charts_embedded"] == 0

    wb = openpyxl.load_workbook(excel_path)
    assert wb.sheetnames == [
        "01_Tong_Quan_4_Models",
        "02_Detection_Per_Class",
        "03_Tracking_MOT_TierB",
        "04_Counting_And_VN_Slices",
        "05_CPU_GPU_Export_Speed",
        "06_Step5_3Recipes_Runs",
        "07_License_And_ROI_Advisory",
    ]
    assert len(wb["01_Tong_Quan_4_Models"]._charts) == 1
    assert len(wb["02_Detection_Per_Class"]._charts) == 1
    assert len(wb["04_Counting_And_VN_Slices"]._charts) == 1


def test_notebooks_05_and_06_valid_json() -> None:
    root = get_project_root()
    for nb_name in (
        "05_unified_4model_benchmark_cpu_gpu.ipynb",
        "06_metrics_charts_and_excel_report.ipynb",
    ):
        nb_path = root / "notebooks" / nb_name
        assert nb_path.is_file()
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 4
