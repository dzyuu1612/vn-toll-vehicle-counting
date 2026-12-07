"""Trình xuất báo cáo Excel 7 Sheet (kèm 3 biểu đồ `openpyxl.chart.BarChart` nhúng gốc) & 7 CSV Google Sheets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from vn_traffic.config import TaxonomyConfig
from vn_traffic.reporting.charts import CLASS_VI_SHORT, MODEL_ORDER, STRATUM_VI_LABELS

NAVY_FILL = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
ZEBRA_FILL = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
WHITE_FILL = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
GREEN_FILL = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
AMBER_FILL = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")

HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Calibri", size=10, color="111827")
BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="111827")

THIN_BORDER = Border(
    left=Side(style="thin", color="D1D5DB"),
    right=Side(style="thin", color="D1D5DB"),
    top=Side(style="thin", color="D1D5DB"),
    bottom=Side(style="thin", color="D1D5DB"),
)


def _ordered_models(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order_map = {k: i for i, k in enumerate(MODEL_ORDER)}
    return sorted(records, key=lambda r: order_map.get(r.get("model_key", ""), 99))


def _style_worksheet(
    ws: Any,
    df: pd.DataFrame,
    percent_cols: set[str] | None = None,
    float_cols: set[str] | None = None,
    int_cols: set[str] | None = None,
    license_col: str | None = None,
) -> None:
    """Đổ DataFrame vào worksheet, định dạng header Navy, zebra rows, số học & auto-fit cột."""
    percent_cols = percent_cols or set()
    float_cols = float_cols or set()
    int_cols = int_cols or set()

    headers = list(df.columns)
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = NAVY_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws.row_dimensions[1].height = 28

    for row_offset, row_vals in enumerate(df.itertuples(index=False, name=None), start=2):
        ws.append(list(row_vals))
        row_fill = ZEBRA_FILL if row_offset % 2 == 0 else WHITE_FILL
        for col_idx, (col_name, val) in enumerate(zip(headers, row_vals, strict=False), start=1):
            cell = ws.cell(row=row_offset, column=col_idx)
            cell.font = BODY_FONT
            cell.fill = row_fill
            cell.border = THIN_BORDER

            if col_name == license_col:
                txt = str(val)
                if "Apache" in txt or txt.lower() in {"true", "an toàn"}:
                    cell.fill = GREEN_FILL
                    cell.font = BOLD_FONT
                elif "AGPL" in txt or txt.lower() in {"false", "cần license"}:
                    cell.fill = AMBER_FILL
                    cell.font = BOLD_FONT

            if col_name in percent_cols and isinstance(val, (int, float)):
                cell.number_format = "0.0%"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in float_cols and isinstance(val, (int, float)):
                cell.number_format = "0.00"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in int_cols and isinstance(val, (int, float)):
                cell.number_format = "#,##0"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    ws.freeze_panes = "A2"
    for col_idx, col_name in enumerate(headers, start=1):
        col_letter = get_column_letter(col_idx)
        max_len = len(str(col_name))
        for val in df[col_name].tolist():
            max_len = max(max_len, min(42, len(str(val))))
        ws.column_dimensions[col_letter].width = max(12, min(44, max_len + 4))


def _add_bar_chart(
    ws: Any,
    title: str,
    y_title: str,
    min_col: int,
    max_col: int,
    max_row: int,
    cat_col: int = 1,
    anchor: str = "A10",
    width: float = 20.0,
    height: float = 11.0,
) -> bool:
    """Chèn `openpyxl.chart.BarChart` gốc (tương thích cả Excel & Google Sheets)."""
    if max_row < 2:
        return False
    chart = BarChart()
    chart.type = "col"
    chart.grouping = "clustered"
    chart.overlap = -15
    chart.title = title
    chart.y_axis.title = y_title
    chart.style = 10
    chart.width = width
    chart.height = height

    data_ref = Reference(ws, min_col=min_col, max_col=max_col, min_row=1, max_row=max_row)
    cats_ref = Reference(ws, min_col=cat_col, min_row=2, max_row=max_row)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    ws.add_chart(chart, anchor)
    return True


def export_benchmark_excel_and_csv(
    benchmark_payload: dict[str, Any],
    step5_summary: dict[str, Any] | None,
    excel_path: Path,
    sheets_csv_dir: Path,
    taxonomy: TaxonomyConfig,
) -> dict[str, Any]:
    """Xuất Workbook Excel 7 Sheet (kèm 3 biểu đồ nhúng gốc) và 7 file CSV UTF-8-SIG cho Google Sheets."""
    out_xlsx = Path(excel_path)
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    csv_dir = Path(sheets_csv_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)

    records = _ordered_models(benchmark_payload.get("models", []))
    scorecard_map = {
        r["model_key"]: r for r in benchmark_payload.get("scorecard", [])
    }
    vn6_classes = sorted(taxonomy.classes, key=lambda c: c.id)

    # --- Sheet 1: 01_Tong_Quan_4_Models ---
    s1_rows: list[dict[str, Any]] = []
    for rec in records:
        key = rec["model_key"]
        det = rec.get("tier_a_detection") or {}
        mot = rec.get("tier_b_mot") or {}
        cnt = rec.get("tier_c_counting") or {}
        rt = rec.get("runtime") or {}
        sc = scorecard_map.get(key, {})
        s1_rows.append(
            {
                "Mô hình": rec.get("display_name", key),
                "Giấy phép": rec.get("license", ""),
                "Thương mại": "An toàn" if rec.get("commercial_safe") else "Cần mua License",
                "mAP@50": float(det.get("map_50", 0.0)),
                "F1-Score": float(det.get("f1", 0.0)),
                "HOTA (Tracking)": float(mot.get("hota", 0.0)),
                "Counting Acc": float(cnt.get("counting_accuracy_pct", 0.0)) / 100.0,
                "GPU FPS": float(rt.get("gpu_fps", 0.0)),
                "CPU ORT FPS": float(rt.get("cpu_ort_fps", 0.0)),
                "CPU OpenVINO FPS": float(rt.get("cpu_openvino_fps", 0.0)),
                "Tổng Điểm (100)": float(sc.get("total_score", 0.0)),
                "Hạng": int(sc.get("rank", 0)),
                "Khuyến nghị": sc.get("recommendation_tier", ""),
            }
        )
    df_s1 = pd.DataFrame(s1_rows)

    # --- Sheet 2: 02_Detection_Per_Class ---
    s2_rows: list[dict[str, Any]] = []
    for cls_spec in vn6_classes:
        row: dict[str, Any] = {
            "Lớp VN-6": f"{CLASS_VI_SHORT.get(cls_spec.name, cls_spec.name)} ({cls_spec.name})",
        }
        for rec in records:
            det = rec.get("tier_a_detection") or {}
            ap50_map = det.get("per_class_ap50") or {}
            row[f"{rec.get('display_name', rec['model_key'])} AP@50"] = float(
                ap50_map.get(cls_spec.name, 0.0)
            )
        for rec in records:
            det = rec.get("tier_a_detection") or {}
            f1_map = det.get("per_class_f1") or {}
            row[f"{rec.get('display_name', rec['model_key'])} F1"] = float(
                f1_map.get(cls_spec.name, 0.0)
            )
        s2_rows.append(row)
    df_s2 = pd.DataFrame(s2_rows)

    # --- Sheet 3: 03_Tracking_MOT_TierB ---
    s3_rows: list[dict[str, Any]] = []
    for rec in records:
        mot = rec.get("tier_b_mot") or {}
        s3_rows.append(
            {
                "Mô hình": rec.get("display_name", rec["model_key"]),
                "Giấy phép": rec.get("license", ""),
                "HOTA": float(mot.get("hota", 0.0)),
                "DetA": float(mot.get("deta", 0.0)),
                "AssA": float(mot.get("assa", 0.0)),
                "MOTA": float(mot.get("mota", 0.0)),
                "MOTP (IoU)": float(mot.get("motp", 0.0)),
                "IDF1": float(mot.get("idf1", 0.0)),
                "IDP": float(mot.get("idp", 0.0)),
                "IDR": float(mot.get("idr", 0.0)),
                "IDSW": int(mot.get("idsw", 0)),
                "Fragmentations": int(mot.get("fragmentations", 0)),
                "TP": int(mot.get("tp", 0)),
                "FP": int(mot.get("fp", 0)),
                "FN": int(mot.get("fn", 0)),
            }
        )
    df_s3 = pd.DataFrame(s3_rows)

    # --- Sheet 4: 04_Counting_And_VN_Slices ---
    strata_keys = ["day_clear", "night_glare", "rain_reflection", "peak_congestion", "high_speed"]
    s4_rows: list[dict[str, Any]] = []
    for st in strata_keys:
        row_st: dict[str, Any] = {"Lát cắt VN": STRATUM_VI_LABELS.get(st, st)}
        for rec in records:
            cnt = rec.get("tier_c_counting") or {}
            st_stats = (cnt.get("per_stratum") or {}).get(st) or {}
            acc = float(st_stats.get("counting_accuracy_pct", 0.0)) / 100.0 if st_stats.get("num_rows", 0) > 0 else 0.0
            row_st[f"{rec.get('display_name', rec['model_key'])} Acc"] = acc
        for rec in records:
            cnt = rec.get("tier_c_counting") or {}
            st_stats = (cnt.get("per_stratum") or {}).get(st) or {}
            wape = float(st_stats.get("wape", 0.0)) if st_stats.get("num_rows", 0) > 0 else 0.0
            row_st[f"{rec.get('display_name', rec['model_key'])} WAPE"] = wape
        s4_rows.append(row_st)
    # Thêm dòng tổng hợp toàn cục
    total_row: dict[str, Any] = {"Lát cắt VN": "TỔNG HỢP TOÀN CỤC"}
    for rec in records:
        cnt = rec.get("tier_c_counting") or {}
        total_row[f"{rec.get('display_name', rec['model_key'])} Acc"] = (
            float(cnt.get("counting_accuracy_pct", 0.0)) / 100.0
        )
    for rec in records:
        cnt = rec.get("tier_c_counting") or {}
        total_row[f"{rec.get('display_name', rec['model_key'])} WAPE"] = float(cnt.get("wape", 0.0))
    s4_rows.append(total_row)
    df_s4 = pd.DataFrame(s4_rows)

    # --- Sheet 5: 05_CPU_GPU_Export_Speed ---
    s5_rows: list[dict[str, Any]] = []
    for rec in records:
        rt = rec.get("runtime") or {}
        s5_rows.append(
            {
                "Mô hình": rec.get("display_name", rec["model_key"]),
                "Params (M)": float(rt.get("params_m", 0.0)),
                "ONNX Export": str(rt.get("onnx_export_status", "")),
                "ONNX Size (MB)": float(rt.get("onnx_size_mb", 0.0)),
                "GPU PyTorch FPS": float(rt.get("gpu_fps", 0.0)),
                "GPU Mean (ms)": float(rt.get("gpu_mean_ms", 0.0)),
                "GPU P95 (ms)": float(rt.get("gpu_p95_ms", 0.0)),
                "Peak VRAM (MB)": float(rt.get("peak_vram_mb", 0.0)),
                "CPU ORT FPS": float(rt.get("cpu_ort_fps", 0.0)),
                "CPU ORT P95 (ms)": float(rt.get("cpu_ort_p95_ms", 0.0)),
                "CPU OpenVINO FPS": float(rt.get("cpu_openvino_fps", 0.0)),
                "CPU OV P95 (ms)": float(rt.get("cpu_openvino_p95_ms", 0.0)),
                "OV Precision": str(rt.get("cpu_openvino_precision_hint", "")),
                "E2E Detector FPS": float(rt.get("e2e_detector_fps", 0.0)),
                "E2E Pipeline FPS": float(rt.get("e2e_pipeline_fps", 0.0)),
                "TensorRT Probe": str(rt.get("tensorrt_probe", "")),
            }
        )
    df_s5 = pd.DataFrame(s5_rows)

    # --- Sheet 6: 06_Step5_3Recipes_Runs ---
    agg_runs = (step5_summary or {}).get("aggregated_leaderboard", [])
    if agg_runs:
        s6_rows = [
            {
                "Mô hình": r.get("display_name", r.get("model_key")),
                "Giấy phép": r.get("license", ""),
                "Cách Train (Recipe)": r.get("recipe_id", ""),
                "Số lượt chạy": int(r.get("num_runs", 0)),
                "Mean Best F1": float(r.get("mean_best_f1", 0.0)),
                "Std F1": float(r.get("std_best_f1", 0.0)),
                "Mean Best Conf": float(r.get("mean_best_conf", 0.0)),
                "Mean Precision": float(r.get("mean_precision", 0.0)),
                "Mean Recall": float(r.get("mean_recall", 0.0)),
                "Mean Train Time (s)": float(r.get("mean_train_time_s", 0.0)),
                "Mean Peak VRAM (MB)": float(r.get("mean_peak_vram_mb", 0.0)),
            }
            for r in agg_runs
        ]
    else:
        s6_rows = [
            {
                "Mô hình": "Chưa có dữ liệu Step 5",
                "Giấy phép": "-",
                "Cách Train (Recipe)": "-",
                "Số lượt chạy": 0,
                "Mean Best F1": 0.0,
                "Std F1": 0.0,
                "Mean Best Conf": 0.0,
                "Mean Precision": 0.0,
                "Mean Recall": 0.0,
                "Mean Train Time (s)": 0.0,
                "Mean Peak VRAM (MB)": 0.0,
            }
        ]
    df_s6 = pd.DataFrame(s6_rows)

    # --- Sheet 7: 07_License_And_ROI_Advisory ---
    s7_rows: list[dict[str, Any]] = []
    for rec in records:
        key = rec["model_key"]
        sc = scorecard_map.get(key, {})
        rt = rec.get("runtime") or {}
        commercial = bool(rec.get("commercial_safe", False))
        s7_rows.append(
            {
                "Mô hình": rec.get("display_name", key),
                "Giấy phép": rec.get("license", ""),
                "An toàn thương mại (Closed-Source)": "Có (Miễn phí thương mại)" if commercial else "Không (AGPL-3.0 cần mua Enterprise License)",
                "Tổng Điểm (100)": float(sc.get("total_score", 0.0)),
                "Hạng": int(sc.get("rank", 0)),
                "Phù hợp Phần cứng": (
                    "Server GPU (RTX / L4 / T4)"
                    if float(rt.get("gpu_fps", 0.0)) >= 30.0 and float(rt.get("cpu_openvino_fps", 0.0)) < 15.0
                    else "Đa năng GPU + CPU Edge (OpenVINO)"
                ),
                "Khuyến nghị Triển khai": sc.get("recommendation_tier", ""),
                "Lưu ý Kinh doanh & ROI": (
                    "Không phát sinh phí bản quyền phần mềm; phù hợp triển khai diện rộng tại trạm thu phí."
                    if commercial
                    else "Dùng làm mốc tham chiếu tốc độ nội bộ; nếu dùng bản thương mại đóng gói cần đàm phán mua license Ultralytics."
                ),
            }
        )
    df_s7 = pd.DataFrame(s7_rows)

    sheet_specs: list[tuple[str, pd.DataFrame, dict[str, Any]]] = [
        (
            "01_Tong_Quan_4_Models",
            df_s1,
            {
                "percent_cols": {"mAP@50", "F1-Score", "HOTA (Tracking)", "Counting Acc"},
                "float_cols": {"GPU FPS", "CPU ORT FPS", "CPU OpenVINO FPS", "Tổng Điểm (100)"},
                "int_cols": {"Hạng"},
                "license_col": "Giấy phép",
            },
        ),
        (
            "02_Detection_Per_Class",
            df_s2,
            {
                "percent_cols": {c for c in df_s2.columns if c != "Lớp VN-6"},
                "float_cols": set(),
                "int_cols": set(),
                "license_col": None,
            },
        ),
        (
            "03_Tracking_MOT_TierB",
            df_s3,
            {
                "percent_cols": {"HOTA", "DetA", "AssA", "MOTA", "MOTP (IoU)", "IDF1", "IDP", "IDR"},
                "float_cols": set(),
                "int_cols": {"IDSW", "Fragmentations", "TP", "FP", "FN"},
                "license_col": "Giấy phép",
            },
        ),
        (
            "04_Counting_And_VN_Slices",
            df_s4,
            {
                "percent_cols": {c for c in df_s4.columns if c != "Lát cắt VN"},
                "float_cols": set(),
                "int_cols": set(),
                "license_col": None,
            },
        ),
        (
            "05_CPU_GPU_Export_Speed",
            df_s5,
            {
                "percent_cols": set(),
                "float_cols": {
                    "Params (M)",
                    "ONNX Size (MB)",
                    "GPU PyTorch FPS",
                    "GPU Mean (ms)",
                    "GPU P95 (ms)",
                    "Peak VRAM (MB)",
                    "CPU ORT FPS",
                    "CPU ORT P95 (ms)",
                    "CPU OpenVINO FPS",
                    "CPU OV P95 (ms)",
                    "E2E Detector FPS",
                    "E2E Pipeline FPS",
                },
                "int_cols": set(),
                "license_col": None,
            },
        ),
        (
            "06_Step5_3Recipes_Runs",
            df_s6,
            {
                "percent_cols": {"Mean Best F1", "Mean Precision", "Mean Recall"},
                "float_cols": {"Std F1", "Mean Best Conf", "Mean Train Time (s)", "Mean Peak VRAM (MB)"},
                "int_cols": {"Số lượt chạy"},
                "license_col": "Giấy phép",
            },
        ),
        (
            "07_License_And_ROI_Advisory",
            df_s7,
            {
                "percent_cols": set(),
                "float_cols": {"Tổng Điểm (100)"},
                "int_cols": {"Hạng"},
                "license_col": "Giấy phép",
            },
        ),
    ]

    wb = Workbook()
    default_ws = wb.active
    csv_paths: list[str] = []

    for idx, (sheet_name, df, style_kw) in enumerate(sheet_specs):
        ws = default_ws if idx == 0 else wb.create_sheet(title=sheet_name)
        ws.title = sheet_name
        _style_worksheet(ws, df, **style_kw)

        # Export CSV UTF-8-SIG cho Google Sheets
        csv_file = csv_dir / f"{sheet_name}.csv"
        df.to_csv(csv_file, index=False, encoding="utf-8-sig")
        csv_paths.append(str(csv_file))

    # Nhúng 3 biểu đồ gốc trên Sheet 1, Sheet 2 và Sheet 4
    num_charts_embedded = 0
    if len(records) > 0:
        if _add_bar_chart(
            wb["01_Tong_Quan_4_Models"],
            title="So Sánh 4 Mô Hình (mAP@50 · F1 · HOTA · Counting Acc)",
            y_title="Tỷ lệ (%)",
            min_col=4,
            max_col=7,
            max_row=len(df_s1) + 1,
            cat_col=1,
            anchor="A8",
        ):
            num_charts_embedded += 1
        if _add_bar_chart(
            wb["02_Detection_Per_Class"],
            title="AP@50 Theo 6 Lớp Phương Tiện VN-6",
            y_title="AP@50",
            min_col=2,
            max_col=1 + len(records),
            max_row=len(df_s2) + 1,
            cat_col=1,
            anchor="A10",
        ):
            num_charts_embedded += 1
        if _add_bar_chart(
            wb["04_Counting_And_VN_Slices"],
            title="Độ Chính Xác Đếm Theo 5 Lát Cắt Môi Trường Việt Nam",
            y_title="Counting Accuracy",
            min_col=2,
            max_col=1 + len(records),
            max_row=len(df_s4) + 1,
            cat_col=1,
            anchor="A10",
        ):
            num_charts_embedded += 1

    wb.save(out_xlsx)
    return {
        "excel_path": str(out_xlsx),
        "sheet_names": wb.sheetnames,
        "csv_paths": csv_paths,
        "num_charts_embedded": num_charts_embedded,
    }
