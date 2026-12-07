"""Bộ đánh giá đếm xe theo trạm Tầng C (Station Counting Accuracy, Directional Error & 5 lát cắt VN).

Xử lý an toàn mọi bucket 0 xe (`0/0` sMAPE -> `0.0`), tách riêng `mape_nonzero` cho các bucket
có xe thật (`gt_count > 0`), đo sai lệch hướng đi (`directional_confusion_pct`), và trả về điểm
`scatter_points` phục vụ biểu đồ Actual vs Predicted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from vn_traffic.config import TaxonomyConfig
from vn_traffic.data.golden import DEFAULT_STRATA

JOIN_KEYS = ["video_id", "bucket_start_utc", "direction", "line_id", "class_name"]


def _compute_bucket_error_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Tính MAE, RMSE, WAPE, sMAPE, MAPE(>0), Counting Accuracy % và Bias trên 1 DataFrame đã join."""
    if df.empty:
        return {
            "num_rows": 0,
            "total_gt_volume": 0,
            "total_pred_volume": 0,
            "mae": 0.0,
            "rmse": 0.0,
            "wape": 0.0,
            "smape": 0.0,
            "mape_nonzero": 0.0,
            "nonzero_bucket_count": 0,
            "counting_accuracy_pct": 100.0,
            "bias": 0.0,
        }

    gt = df["gt_count"].to_numpy(dtype=np.float64)
    pred = df["pred_count"].to_numpy(dtype=np.float64)
    err = pred - gt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))

    sum_gt = float(np.sum(gt))
    sum_pred = float(np.sum(pred))
    sum_abs = float(np.sum(abs_err))

    if sum_gt > 0.0:
        wape = sum_abs / sum_gt
    else:
        wape = 0.0 if sum_abs == 0.0 else 1.0

    denom_smape = np.abs(gt) + np.abs(pred)
    smape_terms = np.where(denom_smape > 0.0, (2.0 * abs_err) / np.maximum(denom_smape, 1e-12), 0.0)
    smape = float(np.mean(smape_terms))

    nz_mask = gt > 0.0
    nonzero_count = int(np.sum(nz_mask))
    mape_nonzero = float(np.mean(abs_err[nz_mask] / gt[nz_mask])) if nonzero_count > 0 else 0.0
    counting_acc = max(0.0, 1.0 - wape) * 100.0

    return {
        "num_rows": int(len(df)),
        "total_gt_volume": int(round(sum_gt)),
        "total_pred_volume": int(round(sum_pred)),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "wape": round(wape, 6),
        "smape": round(smape, 6),
        "mape_nonzero": round(mape_nonzero, 6),
        "nonzero_bucket_count": nonzero_count,
        "counting_accuracy_pct": round(counting_acc, 4),
        "bias": round(bias, 6),
    }


def _normalize_bucket_df(df: pd.DataFrame, count_col: str) -> pd.DataFrame:
    if df is None or df.empty:
        cols = [*JOIN_KEYS, count_col, "stratum"]
        return pd.DataFrame(columns=cols)

    out = df.copy()
    for col in JOIN_KEYS:
        if col not in out.columns:
            raise ValueError(f"Bucket DataFrame thiếu cột khóa bắt buộc '{col}'.")
        out[col] = out[col].astype(str).str.strip()

    if count_col not in out.columns:
        raise ValueError(f"Bucket DataFrame thiếu cột đếm '{count_col}'.")
    out[count_col] = pd.to_numeric(out[count_col], errors="coerce").fillna(0.0).astype(float)

    agg_dict: dict[str, Any] = {count_col: "sum"}
    if "stratum" in out.columns:
        out["stratum"] = out["stratum"].fillna("unknown").astype(str).str.strip()
        agg_dict["stratum"] = "first"

    grouped = out.groupby(JOIN_KEYS, as_index=False).agg(agg_dict)
    if "stratum" not in grouped.columns:
        grouped["stratum"] = "unknown"
    return grouped


def evaluate_station_counts(
    gt_buckets: pd.DataFrame,
    pred_buckets: pd.DataFrame,
    taxonomy: TaxonomyConfig,
) -> dict[str, Any]:
    """Đánh giá sai số đếm trạm Tầng C (MAE, RMSE, WAPE, sMAPE, Directional Error, 6 lớp & 5 lát cắt VN)."""
    gt_norm = _normalize_bucket_df(gt_buckets, "gt_count").rename(columns={"stratum": "gt_stratum"})
    pred_norm = _normalize_bucket_df(pred_buckets, "pred_count").rename(
        columns={"stratum": "pred_stratum"}
    )

    merged = pd.merge(gt_norm, pred_norm, on=JOIN_KEYS, how="outer")
    merged["gt_count"] = merged["gt_count"].fillna(0.0)
    merged["pred_count"] = merged["pred_count"].fillna(0.0)

    # Ưu tiên `stratum` từ GT; nếu pred phát sinh dòng ngoài GT thì tra cứu theo (video_id, bucket) -> video_id -> pred
    vid_bucket_stratum: dict[tuple[str, str], str] = {}
    vid_stratum: dict[str, str] = {}
    for _, row in gt_norm.iterrows():
        st = str(row.get("gt_stratum") or "unknown")
        if st and st != "unknown":
            vid_bucket_stratum.setdefault((str(row["video_id"]), str(row["bucket_start_utc"])), st)
            vid_stratum.setdefault(str(row["video_id"]), st)

    resolved_strata: list[str] = []
    for _, row in merged.iterrows():
        gt_st = row.get("gt_stratum")
        if pd.notna(gt_st) and str(gt_st).strip() not in ("", "nan", "unknown"):
            resolved_strata.append(str(gt_st).strip())
            continue
        vb_st = vid_bucket_stratum.get((str(row["video_id"]), str(row["bucket_start_utc"])))
        if vb_st:
            resolved_strata.append(vb_st)
            continue
        v_st = vid_stratum.get(str(row["video_id"]))
        if v_st:
            resolved_strata.append(v_st)
            continue
        p_st = row.get("pred_stratum")
        if pd.notna(p_st) and str(p_st).strip() not in ("", "nan"):
            resolved_strata.append(str(p_st).strip())
        else:
            resolved_strata.append("unknown")

    merged["stratum"] = resolved_strata
    overall = _compute_bucket_error_stats(merged)

    # Sai số theo từng hướng & directional confusion %
    per_direction: dict[str, dict[str, Any]] = {}
    for direction_val in sorted(merged["direction"].dropna().unique().tolist()):
        sub = merged[merged["direction"] == direction_val]
        per_direction[str(direction_val)] = _compute_bucket_error_stats(sub)

    paired_keys = ["video_id", "bucket_start_utc", "line_id", "class_name"]
    swapped_total = 0.0
    if not merged.empty:
        for _, grp in merged.groupby(paired_keys):
            if len(grp) < 2:
                continue
            gt_vec = grp["gt_count"].to_numpy(dtype=np.float64)
            pred_vec = grp["pred_count"].to_numpy(dtype=np.float64)
            gt_missing = float(np.sum(np.maximum(0.0, gt_vec - pred_vec)))
            pred_excess = float(np.sum(np.maximum(0.0, pred_vec - gt_vec)))
            swapped_total += min(gt_missing, pred_excess)

    total_gt_vol = float(merged["gt_count"].sum()) if not merged.empty else 0.0
    directional_confusion_pct = (
        round((swapped_total / total_gt_vol) * 100.0, 4) if total_gt_vol > 0.0 else 0.0
    )

    # Phân rã theo đủ 6 lớp VN
    per_class: dict[str, dict[str, Any]] = {}
    for cls_spec in sorted(taxonomy.classes, key=lambda c: c.id):
        sub = merged[merged["class_name"] == cls_spec.name]
        per_class[cls_spec.name] = _compute_bucket_error_stats(sub)

    # Phân rã theo 5 lát cắt môi trường VN (+ mọi lát cắt thêm nếu có)
    strata_order = list(DEFAULT_STRATA)
    for extra in sorted(merged["stratum"].unique().tolist()):
        if extra not in strata_order and extra != "unknown":
            strata_order.append(extra)
    if "unknown" in merged["stratum"].values and "unknown" not in strata_order:
        strata_order.append("unknown")

    per_stratum: dict[str, dict[str, Any]] = {}
    for st in strata_order:
        sub = merged[merged["stratum"] == st]
        per_stratum[st] = _compute_bucket_error_stats(sub)

    scatter_points = [
        {
            "gt_count": int(round(float(row["gt_count"]))),
            "pred_count": int(round(float(row["pred_count"]))),
            "class_name": str(row["class_name"]),
            "stratum": str(row["stratum"]),
            "direction": str(row["direction"]),
        }
        for _, row in merged.iterrows()
    ]

    return {
        **overall,
        "directional_confusion_pct": directional_confusion_pct,
        "per_direction": per_direction,
        "per_class": per_class,
        "per_stratum": per_stratum,
        "scatter_points": scatter_points,
    }
