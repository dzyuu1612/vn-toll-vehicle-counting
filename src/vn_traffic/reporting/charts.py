"""Bộ 6 biểu đồ điều hành & kỹ thuật tiếng Việt (Step 6) phục vụ thuyết trình với chú & ban quản lý.

Tất cả 6 hàm đều:
- Dùng backend `Agg` headless-safe, 150 DPI, bảng màu Okabe-Ito thân thiện người mù màu.
- Hiển thị rõ dấu ấn bản quyền (`o Apache-2.0` vs `^ AGPL-3.0 Speed Ref`) và giá trị trực tiếp.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() not in {"agg", "module://matplotlib_inline.backend_inline"}:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from vn_traffic.config import TaxonomyConfig

MODEL_ORDER = ["rf_detr", "d_fine", "rt_detr_v2", "yolo26"]

MODEL_COLORS = {
    "rf_detr": "#0072B2",
    "d_fine": "#009E73",
    "rt_detr_v2": "#E69F00",
    "yolo26": "#CC79A7",
}

STRATUM_VI_LABELS = {
    "day_clear": "Ngày rõ",
    "night_glare": "Đêm lóa đèn",
    "rain_reflection": "Mưa",
    "peak_congestion": "Ùn tắc",
    "high_speed": "Tốc độ cao",
    "unknown": "Khác",
}

CLASS_VI_SHORT = {
    "motorbike": "Xe máy",
    "bicycle": "Xe đạp",
    "car": "Ô tô con",
    "bus": "Xe buýt",
    "truck": "Xe tải",
    "container_trailer": "Container",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )


def _order_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order_map = {k: i for i, k in enumerate(MODEL_ORDER)}
    return sorted(records, key=lambda r: order_map.get(r.get("model_key", ""), 99))


def _pick_record(records: list[dict[str, Any]], model_key: str) -> dict[str, Any]:
    for rec in records:
        if rec.get("model_key") == model_key:
            return rec
    return records[0]


def _get_val(rec: dict[str, Any], section: str, field: str, default: float = 0.0) -> float:
    sec = rec.get(section)
    if isinstance(sec, dict) and field in sec and sec[field] is not None:
        return float(sec[field])
    if field in rec and rec[field] is not None:
        return float(rec[field])
    return float(default)


def _display_tag(rec: dict[str, Any]) -> str:
    name = rec.get("display_name") or rec.get("model_key", "Model")
    lic = rec.get("license", "")
    return f"{name} ({lic})" if lic else str(name)


def _pareto_frontier_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Tìm tập điểm Pareto tối đa hóa cả X (FPS) và Y (mAP@50)."""
    sorted_pts = sorted(points, key=lambda p: (-p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_y = -1.0
    for x, y in sorted_pts:
        if y >= best_y:
            frontier.append((x, y))
            best_y = y
    return sorted(frontier, key=lambda p: p[0])


def plot_pareto_map_vs_fps(records: list[dict[str, Any]], save_path: Path) -> Path:
    """Biểu đồ 1: Đường biên Pareto (GPU PyTorch FPS & CPU Best FPS vs mAP@50, kích thước = Params M)."""
    _configure_style()
    ordered = _order_records(records)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), sharey=True)
    panels = [
        (axes[0], "gpu", "GPU PyTorch (RTX 5060, Batch=1)"),
        (axes[1], "cpu", "CPU Edge (Tốt nhất giữa ONNX & OpenVINO, Batch=1)"),
    ]

    for ax, mode, subtitle in panels:
        pts: list[tuple[float, float]] = []
        raw_coords: list[tuple[float, float, dict[str, Any], float, float]] = []
        for rec in ordered:
            key = rec["model_key"]
            params_m = _get_val(rec, "runtime", "params_m", 10.0)
            map50 = _get_val(rec, "tier_a_detection", "map_50", 0.0) * 100.0
            if mode == "gpu":
                fps = _get_val(rec, "runtime", "gpu_fps", 0.0)
            else:
                fps = max(
                    _get_val(rec, "runtime", "cpu_ort_fps", 0.0),
                    _get_val(rec, "runtime", "cpu_openvino_fps", 0.0),
                )
            pts.append((fps, map50))
            raw_coords.append((fps, map50, rec, params_m, map50))

        x_vals = [p[0] for p in pts]
        x_span = max(max(x_vals) if x_vals else 10.0, 10.0)
        sorted_by_y = sorted(enumerate(raw_coords), key=lambda item: (item[1][1], item[1][0]))
        assigned_offsets: dict[int, tuple[int, int]] = {}
        placed: list[tuple[float, float]] = []
        # 4 hướng tách biệt rõ ràng cho các cụm gần nhau (dưới-phải, giữa-phải, trên-phải, trên-trái)
        cluster_offsets = ((14, -34), (16, 6), (14, 38), (14, 70))
        for orig_idx, (fps, map50, _, _, _) in sorted_by_y:
            nearby = sum(
                1
                for px, py in placed
                if abs(fps - px) / x_span < 0.25 and abs(map50 - py) < 16.0
            )
            if fps > x_span * 0.78:
                dx, dy = (-78, 14 + nearby * 28)
            else:
                dx, dy = cluster_offsets[nearby % len(cluster_offsets)]
            assigned_offsets[orig_idx] = (dx, dy)
            placed.append((fps, map50))

        for idx, (fps, map50, rec, params_m, _) in enumerate(raw_coords):
            key = rec["model_key"]
            color = MODEL_COLORS.get(key, "#333333")
            commercial = bool(rec.get("commercial_safe", False))
            marker = "o" if commercial else "^"
            bubble = max(110.0, 100.0 + params_m * 14.0)
            ax.scatter(
                fps,
                map50,
                s=bubble,
                color=color,
                marker=marker,
                edgecolors="#111111",
                linewidths=1.2,
                alpha=0.88,
                zorder=4,
                label=_display_tag(rec) if mode == "gpu" else None,
            )
            dx, dy = assigned_offsets[idx]
            ax.annotate(
                f"{rec.get('display_name', key)}\n{map50:.1f}% | {fps:.1f} FPS | {params_m:.1f}M",
                xy=(fps, map50),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#1F2937",
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9, "alpha": 0.75},
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": color, "alpha": 0.90},
                zorder=6,
            )

        frontier = _pareto_frontier_points(pts)
        if len(frontier) >= 2:
            fx = [p[0] for p in frontier]
            fy = [p[1] for p in frontier]
            ax.plot(fx, fy, linestyle="--", color="#374151", linewidth=1.4, zorder=2, label="Đường biên Pareto" if mode == "gpu" else None)

        ax.set_title(subtitle, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Tốc độ suy luận (FPS — cao hơn là tốt hơn)", fontsize=10)
        ax.grid(True, zorder=0)
        x_max = max(x_vals) if x_vals else 10.0
        ax.set_xlim(left=-x_max * 0.04, right=max(10.0, x_max * 1.28))

    axes[0].set_ylabel("Độ chính xác mAP@50 (% — cao hơn là tốt hơn)", fontsize=10)
    y_vals = [_get_val(r, "tier_a_detection", "map_50", 0.0) * 100.0 for r in ordered]
    y_max = max(y_vals) if y_vals else 100.0
    axes[0].set_ylim(-2.0, max(25.0, min(112.0, y_max * 1.28 + 14.0)))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(5, len(labels)),
        frameon=True,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Step 6 — Đường Biên Pareto: Độ Chính Xác mAP@50 vs Tốc Độ GPU & CPU\n(Hình tròn = Apache-2.0 Thương mại | Tam giác = AGPL-3.0 Tham chiếu | Kích thước bong bóng = Params M)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_radar_4models(records: list[dict[str, Any]], save_path: Path) -> Path:
    """Biểu đồ 2: Radar 6 trục (mAP@50, Recall, F1, HOTA, Counting Acc %, CPU FPS chuẩn hóa)."""
    _configure_style()
    ordered = _order_records(records)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    axis_labels = [
        "mAP@50",
        "Recall",
        "F1-Score",
        "HOTA\n(Tracking)",
        "Counting\nAcc %",
        "CPU FPS\n(Chuẩn hóa)",
    ]
    n_axes = len(axis_labels)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles += angles[:1]

    max_cpu_fps = max(
        [
            max(
                _get_val(r, "runtime", "cpu_ort_fps", 0.0),
                _get_val(r, "runtime", "cpu_openvino_fps", 0.0),
            )
            for r in ordered
        ]
        or [1.0]
    )
    max_cpu_fps = max(max_cpu_fps, 1e-6)

    fig, ax = plt.subplots(figsize=(8.6, 7.6), subplot_kw={"polar": True})
    for rec in ordered:
        key = rec["model_key"]
        color = MODEL_COLORS.get(key, "#333333")
        cpu_best = max(
            _get_val(rec, "runtime", "cpu_ort_fps", 0.0),
            _get_val(rec, "runtime", "cpu_openvino_fps", 0.0),
        )
        vals = [
            _get_val(rec, "tier_a_detection", "map_50", 0.0),
            _get_val(rec, "tier_a_detection", "recall", 0.0),
            _get_val(rec, "tier_a_detection", "f1", 0.0),
            _get_val(rec, "tier_b_mot", "hota", 0.0),
            _get_val(rec, "tier_c_counting", "counting_accuracy_pct", 0.0) / 100.0,
            cpu_best / max_cpu_fps,
        ]
        vals = [max(0.0, min(1.0, v)) for v in vals]
        vals += vals[:1]
        linestyle = "-" if bool(rec.get("commercial_safe", False)) else "--"
        ax.plot(angles, vals, linewidth=2.2, linestyle=linestyle, color=color, label=_display_tag(rec))
        ax.fill(angles, vals, color=color, alpha=0.11)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axis_labels, fontsize=10, fontweight="bold")
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8.5, color="#4B5563")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.45)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=min(4, len(ordered)),
        fontsize=9,
        frameon=True,
    )
    ax.set_title(
        "Step 6 — Radar Đa Chiều 4 Mô Hình (Detection · Tracking · Counting · CPU Speed)",
        fontsize=12,
        fontweight="bold",
        pad=24,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_per_class_ap_and_confusion(
    records: list[dict[str, Any]],
    best_model_key: str,
    taxonomy: TaxonomyConfig,
    save_path: Path,
) -> Path:
    """Biểu đồ 3: Trái = AP@50 theo 6 lớp VN × 4 mô hình; Phải = Confusion Matrix 7×7 của mô hình top."""
    _configure_style()
    ordered = _order_records(records)
    best_rec = _pick_record(ordered, best_model_key)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vn6_classes = sorted(taxonomy.classes, key=lambda c: c.id)
    cls_keys = [c.name for c in vn6_classes]
    cls_labels = [f"{CLASS_VI_SHORT.get(c.name, c.name)}\n({c.name})" for c in vn6_classes]

    fig, (ax_bar, ax_cm) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Left: grouped bars
    x = np.arange(len(cls_keys))
    n_models = max(1, len(ordered))
    width = 0.78 / n_models
    for idx, rec in enumerate(ordered):
        key = rec["model_key"]
        det = rec.get("tier_a_detection") or {}
        ap_map = det.get("per_class_ap50") or {}
        vals = [float(ap_map.get(c, 0.0)) * 100.0 for c in cls_keys]
        offset = (idx - (n_models - 1) / 2.0) * width
        bars = ax_bar.bar(
            x + offset,
            vals,
            width=width * 0.94,
            color=MODEL_COLORS.get(key, "#555555"),
            edgecolor="#222222",
            linewidth=0.5,
            label=_display_tag(rec),
        )
        for bar, v in zip(bars, vals, strict=False):
            if v > 0.0:
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.8,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(cls_labels, fontsize=9)
    ax_bar.set_ylabel("AP@50 (%)", fontsize=10)
    ax_bar.set_ylim(0.0, 108.0)
    ax_bar.set_title("AP@50 Theo Từng Lớp Phương Tiện VN-6", fontsize=11, fontweight="bold")
    ax_bar.grid(True, axis="y")
    ax_bar.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Right: 7x7 confusion matrix heatmap
    cm_obj = (best_rec.get("tier_a_detection") or {}).get("confusion_matrix") or {}
    cm_labels_raw = cm_obj.get("labels") or (cls_keys + ["background_fp_fn"])
    cm_short = [CLASS_VI_SHORT.get(lbl, "Nền (FP/FN)") for lbl in cm_labels_raw]
    matrix = np.asarray(cm_obj.get("matrix") or np.zeros((7, 7), dtype=int), dtype=np.int64)

    im = ax_cm.imshow(matrix, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    ax_cm.set_xticks(np.arange(len(cm_short)))
    ax_cm.set_yticks(np.arange(len(cm_short)))
    ax_cm.set_xticklabels(cm_short, rotation=32, ha="right", fontsize=8.5)
    ax_cm.set_yticklabels(cm_short, fontsize=8.5)
    ax_cm.set_xlabel("Nhãn Dự Đoán (Predicted)", fontsize=10)
    ax_cm.set_ylabel("Nhãn Thực Tế (Ground Truth)", fontsize=10)
    ax_cm.set_title(
        f"Ma Trận Nhầm Lẫn 7×7 — {best_rec.get('display_name', best_model_key)}",
        fontsize=11,
        fontweight="bold",
    )

    thresh = matrix.max() / 2.0 if matrix.size > 0 and matrix.max() > 0 else 1.0
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = int(matrix[r, c])
            ax_cm.text(
                c,
                r,
                str(val),
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold" if r == c and val > 0 else "normal",
                color="white" if val > thresh else "#111827",
            )

    fig.suptitle(
        "Step 6 — Phân Tích Theo 6 Lớp Xe Việt Nam & Ma Trận Nhầm Lẫn 7×7",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_counting_scatter_and_slices(
    records: list[dict[str, Any]],
    best_model_key: str,
    save_path: Path,
) -> Path:
    """Biểu đồ 4: Trái = Actual vs Predicted Scatter (`y=x`); Phải = Counting Acc % & WAPE trên 5 lát cắt VN."""
    _configure_style()
    ordered = _order_records(records)
    best_rec = _pick_record(ordered, best_model_key)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cnt = best_rec.get("tier_c_counting") or {}
    scatter_pts = cnt.get("scatter_points") or []
    per_stratum = cnt.get("per_stratum") or {}

    fig, (ax_sc, ax_st) = plt.subplots(1, 2, figsize=(15.0, 6.2))

    # Left: Actual vs Predicted scatter
    stratum_palette = {
        "day_clear": "#0072B2",
        "night_glare": "#E69F00",
        "rain_reflection": "#009E73",
        "peak_congestion": "#D55E00",
        "high_speed": "#CC79A7",
        "unknown": "#6B7280",
    }
    if scatter_pts:
        by_st: dict[str, tuple[list[float], list[float]]] = {}
        max_axis = 1.0
        for pt in scatter_pts:
            st = str(pt.get("stratum", "unknown"))
            gx = float(pt.get("gt_count", 0))
            py = float(pt.get("pred_count", 0))
            max_axis = max(max_axis, gx, py)
            by_st.setdefault(st, ([], []))
            by_st[st][0].append(gx)
            by_st[st][1].append(py)

        for st, (xs, ys) in by_st.items():
            ax_sc.scatter(
                xs,
                ys,
                s=65,
                alpha=0.82,
                color=stratum_palette.get(st, "#374151"),
                edgecolors="#111111",
                linewidths=0.6,
                label=STRATUM_VI_LABELS.get(st, st),
            )
        lim = max_axis * 1.15 + 1.0
        ax_sc.plot([0, lim], [0, lim], linestyle="--", color="#DC2626", linewidth=1.5, label="Đường chuẩn y = x")
        ax_sc.set_xlim(-0.2, lim)
        ax_sc.set_ylim(-0.2, lim)
    else:
        ax_sc.plot([0, 10], [0, 10], linestyle="--", color="#DC2626", linewidth=1.5, label="y = x")

    acc_pct = float(cnt.get("counting_accuracy_pct", 0.0))
    mae_val = float(cnt.get("mae", 0.0))
    wape_val = float(cnt.get("wape", 0.0))
    ax_sc.set_xlabel("Số lượng Thực tế (Ground Truth / Bucket 5 phút)", fontsize=10)
    ax_sc.set_ylabel("Số lượng Hệ thống Đếm (Predicted)", fontsize=10)
    ax_sc.set_title(
        f"Thực Tế vs Dự Đoán — {best_rec.get('display_name', best_model_key)}\n"
        f"(Counting Acc: {acc_pct:.1f}% | MAE: {mae_val:.2f} | WAPE: {wape_val * 100:.1f}%)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_sc.grid(True)
    ax_sc.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Right: 5 VN strata bars (Counting Accuracy % + WAPE label)
    strata_keys = ["day_clear", "night_glare", "rain_reflection", "peak_congestion", "high_speed"]
    acc_vals: list[float] = []
    wape_vals: list[float] = []
    for st in strata_keys:
        st_rec = per_stratum.get(st) or {}
        if st_rec.get("num_rows", 0) > 0:
            acc_vals.append(float(st_rec.get("counting_accuracy_pct", 0.0)))
            wape_vals.append(float(st_rec.get("wape", 0.0)) * 100.0)
        else:
            acc_vals.append(0.0)
            wape_vals.append(0.0)

    x_st = np.arange(len(strata_keys))
    bars = ax_st.bar(
        x_st,
        acc_vals,
        width=0.55,
        color=[stratum_palette[k] for k in strata_keys],
        edgecolor="#1F2937",
        linewidth=0.8,
    )
    for bar, acc_v, wape_v, st in zip(bars, acc_vals, wape_vals, strata_keys, strict=False):
        has_data = (per_stratum.get(st) or {}).get("num_rows", 0) > 0
        lbl = f"{acc_v:.1f}%\n(WAPE {wape_v:.1f}%)" if has_data else "Chưa có dữ liệu"
        ax_st.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(bar.get_height(), 2.0) + 1.5,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax_st.set_xticks(x_st)
    ax_st.set_xticklabels([STRATUM_VI_LABELS[k] for k in strata_keys], fontsize=9.5)
    ax_st.set_ylabel("Độ Chính Xác Đếm (%)", fontsize=10)
    ax_st.set_ylim(0.0, 118.0)
    ax_st.axhline(90.0, color="#16A34A", linestyle=":", linewidth=1.2, label="Mục tiêu 90%")
    ax_st.set_title("Độ Chính Xác Đếm & WAPE Trên 5 Lát Cắt Môi Trường VN", fontsize=10.5, fontweight="bold")
    ax_st.grid(True, axis="y")
    ax_st.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Step 6 — Đánh Giá Sai Số Đếm Trạm Thu Phí (Tầng C) & 5 Điều Kiện Giao Thông Việt Nam",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cpu_gpu_latency_breakdown(records: list[dict[str, Any]], save_path: Path) -> Path:
    """Biểu đồ 5: Dashboard Phần Cứng 2×2 (GPU PyTorch, CPU ORT vs OpenVINO, E2E Video FPS, Size/Params)."""
    _configure_style()
    ordered = _order_records(records)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    names = [f"{r.get('display_name', r['model_key'])}\n({'Apache' if r.get('commercial_safe') else 'AGPL'})" for r in ordered]
    colors = [MODEL_COLORS.get(r["model_key"], "#555555") for r in ordered]
    x = np.arange(len(ordered))

    gpu_fps = [_get_val(r, "runtime", "gpu_fps", 0.0) for r in ordered]
    gpu_p95 = [_get_val(r, "runtime", "gpu_p95_ms", 0.0) for r in ordered]
    cpu_ort = [_get_val(r, "runtime", "cpu_ort_fps", 0.0) for r in ordered]
    cpu_ov = [_get_val(r, "runtime", "cpu_openvino_fps", 0.0) for r in ordered]
    e2e_det = [_get_val(r, "runtime", "e2e_detector_fps", 0.0) for r in ordered]
    e2e_pipe = [_get_val(r, "runtime", "e2e_pipeline_fps", 0.0) for r in ordered]
    onnx_mb = [_get_val(r, "runtime", "onnx_size_mb", 0.0) for r in ordered]
    params_m = [_get_val(r, "runtime", "params_m", 0.0) for r in ordered]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # 1. GPU PyTorch FPS & P95 ms
    b1 = ax1.bar(x, gpu_fps, width=0.52, color=colors, edgecolor="#1F2937")
    for bar, fps_v, p95_v in zip(b1, gpu_fps, gpu_p95, strict=False):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(gpu_fps + [1.0]) * 0.02,
            f"{fps_v:.1f} FPS\n(P95: {p95_v:.1f}ms)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9)
    ax1.set_ylabel("FPS (Batch=1)", fontsize=9.5)
    ax1.set_ylim(0.0, max(gpu_fps + [10.0]) * 1.24)
    ax1.set_title("1. GPU PyTorch (RTX 5060) FPS & Độ Trễ P95", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y")

    # 2. CPU ONNX Runtime vs OpenVINO FPS
    w2 = 0.35
    b2a = ax2.bar(x - w2 / 2, cpu_ort, width=w2, color="#0072B2", edgecolor="#1F2937", label="ONNX Runtime (CPU)")
    b2b = ax2.bar(x + w2 / 2, cpu_ov, width=w2, color="#009E73", edgecolor="#1F2937", label="OpenVINO (CPU)")
    for bar, v in zip(b2a, cpu_ort, strict=False):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
    for bar, v in zip(b2b, cpu_ov, strict=False):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=9)
    ax2.set_ylabel("CPU FPS (Batch=1)", fontsize=9.5)
    ax2.set_ylim(0.0, max(cpu_ort + cpu_ov + [5.0]) * 1.24)
    ax2.set_title("2. Suy Luận CPU: ONNX Runtime vs OpenVINO", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=8.5)

    # 3. Detector-Only vs E2E 4K Video FPS
    b3a = ax3.bar(x - w2 / 2, e2e_det, width=w2, color="#E69F00", edgecolor="#1F2937", label="Detector Only FPS")
    b3b = ax3.bar(x + w2 / 2, e2e_pipe, width=w2, color="#D55E00", edgecolor="#1F2937", label="E2E Pipeline FPS (Decode+Track+Count)")
    for bar, v in zip(b3a, e2e_det, strict=False):
        ax3.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
    for bar, v in zip(b3b, e2e_pipe, strict=False):
        ax3.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, fontsize=9)
    ax3.set_ylabel("FPS Video Thực Tế", fontsize=9.5)
    ax3.set_ylim(0.0, max(e2e_det + e2e_pipe + [5.0]) * 1.24)
    ax3.set_title("3. E2E Video Pipeline FPS (`vehicles.mp4`)", fontsize=11, fontweight="bold")
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper left", fontsize=8.5)

    # 4. Model Size (MB) & Params (M)
    b4a = ax4.bar(x - w2 / 2, onnx_mb, width=w2, color="#6B7280", edgecolor="#1F2937", label="Dung lượng ONNX (MB)")
    b4b = ax4.bar(x + w2 / 2, params_m, width=w2, color="#CC79A7", edgecolor="#1F2937", label="Tham số (Triệu Params)")
    for bar, v in zip(b4a, onnx_mb, strict=False):
        ax4.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.8, f"{v:.1f}MB", ha="center", va="bottom", fontsize=8.2)
    for bar, v in zip(b4b, params_m, strict=False):
        ax4.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.8, f"{v:.1f}M", ha="center", va="bottom", fontsize=8.2)
    ax4.set_xticks(x)
    ax4.set_xticklabels(names, fontsize=9)
    ax4.set_ylabel("MB / Triệu tham số", fontsize=9.5)
    ax4.set_ylim(0.0, max(onnx_mb + params_m + [10.0]) * 1.24)
    ax4.set_title("4. Kích Thước ONNX (MB) & Số Tham Số (M)", fontsize=11, fontweight="bold")
    ax4.grid(True, axis="y")
    ax4.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Step 6 — Dashboard Hiệu Năng Phần Cứng Thật (GPU PyTorch · CPU ONNX/OpenVINO · E2E Video)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_commercial_decision_scorecard(scorecard: list[dict[str, Any]], save_path: Path) -> Path:
    """Biểu đồ 6: Bảng điểm trọng số quyết định triển khai thương mại (Stacked Horizontal Bars)."""
    _configure_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = sorted(scorecard, key=lambda r: float(r.get("total_score", 0.0)))
    labels = [
        f"#{r.get('rank', '?')} {r.get('display_name', r['model_key'])}\n[{r.get('license', '')}] — {r.get('recommendation_tier', '')}"
        for r in ordered
    ]
    w_acc = np.asarray([float(r.get("weighted_accuracy", 0.0)) for r in ordered])
    w_cnt = np.asarray([float(r.get("weighted_counting", 0.0)) for r in ordered])
    w_spd = np.asarray([float(r.get("weighted_speed", 0.0)) for r in ordered])
    w_lic = np.asarray([float(r.get("weighted_license", 0.0)) for r in ordered])
    totals = [float(r.get("total_score", 0.0)) for r in ordered]

    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(13.5, 6.2))

    ax.barh(y, w_acc, height=0.52, color="#0072B2", edgecolor="#1F2937", label="Độ chính xác (35%)")
    ax.barh(y, w_cnt, left=w_acc, height=0.52, color="#009E73", edgecolor="#1F2937", label="Độ chính xác đếm trạm (25%)")
    ax.barh(y, w_spd, left=w_acc + w_cnt, height=0.52, color="#E69F00", edgecolor="#1F2937", label="Tốc độ GPU/CPU (25%)")
    ax.barh(y, w_lic, left=w_acc + w_cnt + w_spd, height=0.52, color="#56B4E9", edgecolor="#1F2937", label="An toàn bản quyền thương mại (15%)")

    for yi, tot in zip(y, totals, strict=False):
        ax.text(
            tot + 1.2,
            yi,
            f"{tot:.1f} / 100",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#111827",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Tổng Điểm Quyết Định Triển Khai (Thang 100)", fontsize=10)
    ax.set_xlim(0.0, 114.0)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=9, frameon=True)

    top_comm = next((r for r in sorted(scorecard, key=lambda x: x.get("rank", 99)) if r.get("commercial_safe")), None)
    callout = (
        f"KHUYẾN NGHỊ TRIỂN KHAI: {top_comm['display_name']} ({top_comm['license']}) đạt {top_comm['total_score']:.1f}/100 — {top_comm['recommendation_tier']}"
        if top_comm
        else "Chưa có mô hình thương mại hợp lệ."
    )
    ax.set_title(
        f"Step 6 — Bảng Điểm Quyết Định Thương Mại Cho Ban Quản Lý\n{callout}",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
