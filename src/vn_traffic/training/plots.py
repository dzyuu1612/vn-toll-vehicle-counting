"""Bộ biểu đồ sư phạm tiếng Việt (Step 5) cho từng mô hình & tổng hợp 4 Models × 3 Recipes.

Tất cả hàm vẽ đều:
- Sử dụng `matplotlib` ở chế độ headless-safe (`Agg` khi chưa khởi tạo backend), DPI=150.
- Dùng bảng màu thân thiện người mù màu (Okabe-Ito).
- Ghi giá trị trực tiếp trên cột/đỉnh/★ để người dùng và chú đọc ngay không cần đoán.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() not in {"agg", "module://matplotlib_inline.backend_inline"}:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RECIPE_ORDER = [
    "recipe_a_baseline_balanced",
    "recipe_b_small_obj_vn_dense",
    "recipe_c_fast_regularized_edge",
]

RECIPE_SHORT = {
    "recipe_a_baseline_balanced": "Cách 1: Baseline (640)",
    "recipe_b_small_obj_vn_dense": "Cách 2: VN Dense (768)",
    "recipe_c_fast_regularized_edge": "Cách 3: Reg Edge (Multi-Seed)",
}

RECIPE_COLORS = {
    "recipe_a_baseline_balanced": "#0072B2",
    "recipe_b_small_obj_vn_dense": "#D55E00",
    "recipe_c_fast_regularized_edge": "#009E73",
}

MODEL_ORDER = ["rf_detr", "d_fine", "rt_detr_v2", "yolo26"]

MODEL_LABELS = {
    "rf_detr": "RF-DETR\n(Apache-2.0)",
    "d_fine": "D-FINE\n(Apache-2.0)",
    "rt_detr_v2": "RT-DETRv2\n(Apache-2.0)",
    "yolo26": "YOLO26\n(AGPL-3.0 Ref)",
}

MODEL_DISPLAY = {
    "rf_detr": "RF-DETR [Apache-2.0]",
    "d_fine": "D-FINE [Apache-2.0]",
    "rt_detr_v2": "RT-DETRv2 [Apache-2.0]",
    "yolo26": "YOLO26 [AGPL-3.0 Speed Ref]",
}

MODEL_COLORS = {
    "rf_detr": "#0072B2",
    "d_fine": "#009E73",
    "rt_detr_v2": "#E69F00",
    "yolo26": "#CC79A7",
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


def _aggregate_history_for(
    runs_df: pd.DataFrame,
    histories: dict[str, pd.DataFrame],
    model_key: str,
    recipe_id: str,
) -> pd.DataFrame:
    sub = runs_df[(runs_df["model_key"] == model_key) & (runs_df["recipe_id"] == recipe_id)]
    frames = [histories[rid] for rid in sub["run_id"] if rid in histories and not histories[rid].empty]
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    num_cols = [c for c in ("train_loss", "eval_loss", "lr", "epoch_time_s", "peak_vram_mb") if c in merged.columns]
    if not num_cols or "epoch" not in merged.columns:
        return pd.DataFrame()
    return merged.groupby("epoch", as_index=False)[num_cols].mean().sort_values("epoch")


def _aggregate_sweep_for(
    runs_df: pd.DataFrame,
    sweeps: dict[str, pd.DataFrame],
    model_key: str,
    recipe_id: str,
) -> pd.DataFrame:
    sub = runs_df[(runs_df["model_key"] == model_key) & (runs_df["recipe_id"] == recipe_id)]
    frames = [sweeps[rid] for rid in sub["run_id"] if rid in sweeps and not sweeps[rid].empty]
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    num_cols = [c for c in ("precision", "recall", "f1", "macro_f1") if c in merged.columns]
    if not num_cols or "conf" not in merged.columns:
        return pd.DataFrame()
    return merged.groupby("conf", as_index=False)[num_cols].mean().sort_values("conf")


_STAR_OFFSETS = [(6, 8), (6, -16), (-42, 8)]


def _annotate_best_threshold_star(
    ax: plt.Axes,
    sdf: pd.DataFrame,
    color: str,
    recipe_idx: int,
    compact: bool = False,
) -> bool:
    """Đánh dấu ★ tại ngưỡng `conf` có F1 cao nhất (bảo vệ an toàn khi F1 toàn NaN)."""
    if sdf.empty or "f1" not in sdf.columns or sdf["f1"].dropna().empty:
        return False
    best_idx = sdf["f1"].idxmax()
    if pd.isna(best_idx):
        return False
    b_conf = float(sdf.loc[best_idx, "conf"])
    b_f1 = float(sdf.loc[best_idx, "f1"])
    offset = _STAR_OFFSETS[recipe_idx % len(_STAR_OFFSETS)]
    ax.scatter([b_conf], [b_f1], marker="*", s=170, color=color, edgecolors="black", zorder=6)
    label = f"★{b_conf:.2f} ({b_f1:.2f})" if compact else f"★ {b_conf:.2f}\nF1={b_f1:.3f}"
    ax.annotate(
        label,
        (b_conf, b_f1),
        textcoords="offset points",
        xytext=offset,
        fontsize=7.5 if compact else 8,
        fontweight="bold",
        color=color,
    )
    return True


def plot_model_recipe_dashboard(
    model_key: str,
    histories: dict[str, pd.DataFrame],
    sweeps: dict[str, pd.DataFrame],
    runs_df: pd.DataFrame,
    save_path: Path,
) -> Path:
    """Vẽ Dashboard 2×2 cho 1 mô hình: (A) Loss, (B) P/R/F1 vs Conf, (C) LR/VRAM/Time, (D) Multi-Seed."""
    _configure_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    sub_df = runs_df[runs_df["model_key"] == model_key].copy() if not runs_df.empty else pd.DataFrame()
    title_name = MODEL_DISPLAY.get(model_key, model_key)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)
    fig.suptitle(
        f"Step 5 — Phân Tích 3 Cách Train (Recipes): {title_name}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # (A) Train & Val Loss curves across 3 recipes
    ax_loss = axes[0, 0]
    has_loss = False
    for rid in RECIPE_ORDER:
        hdf = _aggregate_history_for(sub_df, histories, model_key, rid) if not sub_df.empty else pd.DataFrame()
        if hdf.empty:
            continue
        color = RECIPE_COLORS[rid]
        label = RECIPE_SHORT[rid]
        if "train_loss" in hdf.columns and hdf["train_loss"].notna().any():
            ax_loss.plot(hdf["epoch"], hdf["train_loss"], color=color, lw=2.0, label=f"{label} (Train)")
            has_loss = True
        if "eval_loss" in hdf.columns and hdf["eval_loss"].notna().any():
            ax_loss.plot(hdf["epoch"], hdf["eval_loss"], color=color, lw=2.0, ls="--", marker="o", ms=4, label=f"{label} (Val)")
            has_loss = True
    ax_loss.set_title("(A) Đường Cong Hội Tụ Loss (Train nét liền / Val nét đứt)", fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True)
    if has_loss:
        ax_loss.legend(fontsize=8, loc="upper right")
    else:
        ax_loss.text(0.5, 0.5, "Chưa có dữ liệu Loss", ha="center", va="center", transform=ax_loss.transAxes)

    # (B) Precision / Recall / F1 vs Confidence Threshold with star at best_f1_conf
    ax_thr = axes[0, 1]
    has_thr = False
    for r_idx, rid in enumerate(RECIPE_ORDER):
        sdf = _aggregate_sweep_for(sub_df, sweeps, model_key, rid) if not sub_df.empty else pd.DataFrame()
        if sdf.empty:
            continue
        color = RECIPE_COLORS[rid]
        label = RECIPE_SHORT[rid]
        ax_thr.plot(sdf["conf"], sdf["f1"], color=color, lw=2.2, marker="o", ms=5, label=f"{label} — F1")
        ax_thr.plot(sdf["conf"], sdf["recall"], color=color, lw=1.2, ls="--", alpha=0.75)
        ax_thr.plot(sdf["conf"], sdf["precision"], color=color, lw=1.2, ls=":", alpha=0.75)
        _annotate_best_threshold_star(ax_thr, sdf, color, r_idx, compact=False)
        has_thr = True
    ax_thr.set_title("(B) Quét Đa Ngưỡng Confidence (★ = Ngưỡng Tối Ưu Val F1)", fontweight="bold")
    ax_thr.set_xlabel("Ngưỡng Confidence (conf)")
    ax_thr.set_ylabel("Score (F1 liền | Recall -- | Precision ..)")
    ax_thr.set_ylim(-0.08, 1.12)
    ax_thr.grid(True)
    if has_thr:
        ax_thr.legend(fontsize=8, loc="lower left")
    else:
        ax_thr.text(0.5, 0.5, "Chưa có dữ liệu Threshold Sweep", ha="center", va="center", transform=ax_thr.transAxes)

    # (C) Learning Rate & Wall-Time / Peak VRAM comparison
    ax_res = axes[1, 0]
    if not sub_df.empty:
        grp = (
            sub_df.groupby("recipe_id", as_index=False)
            .agg(
                train_time_s=("train_time_s", "mean"),
                peak_vram_mb=("peak_vram_mb", "mean"),
                lr=("lr", "first"),
            )
        )
        ordered = [rid for rid in RECIPE_ORDER if rid in set(grp["recipe_id"])]
        x = np.arange(len(ordered))
        width = 0.36
        times = [float(grp.loc[grp["recipe_id"] == r, "train_time_s"].iloc[0]) for r in ordered]
        vrams = [float(grp.loc[grp["recipe_id"] == r, "peak_vram_mb"].iloc[0]) for r in ordered]
        lrs = [float(grp.loc[grp["recipe_id"] == r, "lr"].iloc[0]) for r in ordered]

        bars1 = ax_res.bar(x - width / 2, times, width, color="#0072B2", alpha=0.88, label="Train Time (s)")
        ax_vram = ax_res.twinx()
        bars2 = ax_vram.bar(x + width / 2, vrams, width, color="#E69F00", alpha=0.88, label="Peak VRAM (MB)")

        for b, lr_v in zip(bars1, lrs, strict=True):
            h = b.get_height()
            ax_res.text(b.get_x() + b.get_width() / 2, h, f"{h:.1f}s\nlr={lr_v:.0e}", ha="center", va="bottom", fontsize=7.5)
        for b in bars2:
            h = b.get_height()
            ax_vram.text(b.get_x() + b.get_width() / 2, h, f"{h:.0f}MB", ha="center", va="bottom", fontsize=7.5, color="#996300")

        ax_res.set_xticks(x)
        ax_res.set_xticklabels([RECIPE_SHORT[r] for r in ordered], fontsize=8.5)
        ax_res.set_ylabel("Thời gian huấn luyện (giây)", color="#0072B2")
        ax_vram.set_ylabel("Peak VRAM (MB)", color="#996300")
        ax_res.set_ylim(0, max(times + [1.0]) * 1.32)
        ax_vram.set_ylim(0, max(vrams + [100.0]) * 1.32)
        ax_res.grid(True, axis="y")
        h1, l1 = ax_res.get_legend_handles_labels()
        h2, l2 = ax_vram.get_legend_handles_labels()
        ax_res.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax_res.set_title("(C) Learning Rate, Thời Gian Train & Peak VRAM Theo Cách Train", fontweight="bold")

    # (D) Multi-Seed Stability (mean +- std) bar chart
    ax_seed = axes[1, 1]
    if not sub_df.empty and "best_f1" in sub_df.columns:
        ordered = [rid for rid in RECIPE_ORDER if rid in set(sub_df["recipe_id"])]
        means, stds, counts = [], [], []
        for rid in ordered:
            vals = sub_df.loc[sub_df["recipe_id"] == rid, "best_f1"].dropna().to_numpy(dtype=float)
            means.append(float(np.mean(vals)) if len(vals) else 0.0)
            stds.append(float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0)
            counts.append(len(vals))
        x = np.arange(len(ordered))
        colors = [RECIPE_COLORS[r] for r in ordered]
        bars = ax_seed.bar(x, means, yerr=stds, capsize=6, color=colors, alpha=0.9, edgecolor="#222222")
        for b, m, s, n in zip(bars, means, stds, counts, strict=True):
            ax_seed.text(
                b.get_x() + b.get_width() / 2,
                m + s + 0.02,
                f"{m:.3f} ± {s:.3f}\n(n={n} seed{'s' if n > 1 else ''})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax_seed.set_xticks(x)
        ax_seed.set_xticklabels([RECIPE_SHORT[r] for r in ordered], fontsize=8.5)
        upper_y = max((m + s for m, s in zip(means, stds, strict=True)), default=0.2)
        ax_seed.set_ylim(0, max(0.3, min(1.30, upper_y + 0.22)))
        ax_seed.grid(True, axis="y")
    ax_seed.set_title("(D) Độ Ổn Định Đa Seed (Best Val F1: Mean ± Std)", fontweight="bold")
    ax_seed.set_ylabel("Best Val F1 (IoU=0.50)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_cross_model_recipe_overview(
    runs_df: pd.DataFrame,
    all_histories: dict[str, pd.DataFrame],
    all_sweeps: dict[str, pd.DataFrame],
    save_dir: Path,
) -> dict[str, Path]:
    """Sinh 4 bộ biểu đồ tổng hợp cấp hệ thống cho Notebook `04e` (4 Models × 3 Recipes)."""
    _configure_style()
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    # 1. step5_01_loss_and_lr_comparison.png
    p1 = out_dir / "step5_01_loss_and_lr_comparison.png"
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)
    fig.suptitle(
        "Step 5 (01/04) — So Sánh Hội Tụ Loss & Lịch Learning Rate: 4 Mô Hình × 3 Cách Train",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    for idx, m_key in enumerate(MODEL_ORDER):
        ax = axes[idx // 2, idx % 2]
        has_data = False
        sub_m = runs_df[runs_df["model_key"] == m_key] if not runs_df.empty else pd.DataFrame()
        for rid in RECIPE_ORDER:
            hdf = _aggregate_history_for(sub_m, all_histories, m_key, rid) if not sub_m.empty else pd.DataFrame()
            if hdf.empty:
                continue
            c = RECIPE_COLORS[rid]
            if "train_loss" in hdf.columns and hdf["train_loss"].notna().any():
                ax.plot(hdf["epoch"], hdf["train_loss"], color=c, lw=1.8, label=f"{RECIPE_SHORT[rid]} Train")
                has_data = True
            if "eval_loss" in hdf.columns and hdf["eval_loss"].notna().any():
                ax.plot(hdf["epoch"], hdf["eval_loss"], color=c, lw=2.0, ls="--", marker="o", ms=4, label=f"{RECIPE_SHORT[rid]} Val")
                has_data = True
        ax.set_title(MODEL_DISPLAY[m_key], fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True)
        if has_data:
            ax.legend(fontsize=7.5, loc="upper right")
        else:
            ax.text(0.5, 0.5, "Chưa có dữ liệu chạy", ha="center", va="center", transform=ax.transAxes)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    outputs["loss_and_lr"] = p1

    # 2. step5_02_threshold_prf1_curves.png
    p2 = out_dir / "step5_02_threshold_prf1_curves.png"
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)
    fig.suptitle(
        "Step 5 (02/04) — Quét Đa Ngưỡng Confidence (P / R / F1) Trên Tập Val — 4 Mô Hình × 3 Cách Train",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    for idx, m_key in enumerate(MODEL_ORDER):
        ax = axes[idx // 2, idx % 2]
        has_data = False
        sub_m = runs_df[runs_df["model_key"] == m_key] if not runs_df.empty else pd.DataFrame()
        for r_idx, rid in enumerate(RECIPE_ORDER):
            sdf = _aggregate_sweep_for(sub_m, all_sweeps, m_key, rid) if not sub_m.empty else pd.DataFrame()
            if sdf.empty:
                continue
            c = RECIPE_COLORS[rid]
            ax.plot(sdf["conf"], sdf["f1"], color=c, lw=2.2, marker="o", ms=4.5, label=f"{RECIPE_SHORT[rid]} F1")
            ax.plot(sdf["conf"], sdf["recall"], color=c, lw=1.2, ls="--", alpha=0.75)
            ax.plot(sdf["conf"], sdf["precision"], color=c, lw=1.2, ls=":", alpha=0.75)
            _annotate_best_threshold_star(ax, sdf, c, r_idx, compact=True)
            has_data = True
        ax.set_title(MODEL_DISPLAY[m_key], fontweight="bold")
        ax.set_xlabel("Ngưỡng Confidence (conf)")
        ax.set_ylabel("F1 (liền) | Recall (--) | Precision (:)")
        ax.set_ylim(-0.08, 1.12)
        ax.grid(True)
        if has_data:
            ax.legend(fontsize=8, loc="lower left")
        else:
            ax.text(0.5, 0.5, "Chưa có dữ liệu quét ngưỡng", ha="center", va="center", transform=ax.transAxes)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    outputs["threshold_prf1"] = p2

    # 3. step5_03_multiseed_and_hardware_stability.png
    p3 = out_dir / "step5_03_multiseed_and_hardware_stability.png"
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=150)
    fig.suptitle(
        "Step 5 (03/04) — Ổn Định Đa Seed (Mean ± Std) & So Sánh Phần Cứng Local RTX 5060 vs Kaggle T4 x2",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    ax_ms = axes[0]
    x = np.arange(len(MODEL_ORDER))
    w = 0.25
    max_ms_top = 0.2
    for r_idx, rid in enumerate(RECIPE_ORDER):
        means, stds = [], []
        for m_key in MODEL_ORDER:
            vals = (
                runs_df.loc[
                    (runs_df["model_key"] == m_key) & (runs_df["recipe_id"] == rid),
                    "best_f1",
                ]
                .dropna()
                .to_numpy(dtype=float)
                if not runs_df.empty
                else np.array([])
            )
            means.append(float(np.mean(vals)) if len(vals) else 0.0)
            stds.append(float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0)
        offset = (r_idx - 1) * w
        bars = ax_ms.bar(x + offset, means, w, yerr=stds, capsize=4, color=RECIPE_COLORS[rid], label=RECIPE_SHORT[rid], alpha=0.9)
        for b, m, s in zip(bars, means, stds, strict=True):
            max_ms_top = max(max_ms_top, m + s)
            if m > 0:
                ax_ms.text(b.get_x() + b.get_width() / 2, m + s + 0.015, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_ms.set_xticks(x)
    ax_ms.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=9)
    ax_ms.set_ylim(0, max(0.3, min(1.30, max_ms_top + 0.20)))
    ax_ms.set_ylabel("Best Val F1 (Mean ± Std)")
    ax_ms.set_title("(A) Best Val F1 Đa Seed Theo Mô Hình & Cách Train", fontweight="bold")
    ax_ms.legend(fontsize=8, loc="upper right")
    ax_ms.grid(True, axis="y")

    ax_hw = axes[1]
    hw_profiles = ["local_rtx5060_cu128", "kaggle_t4x2"]
    hw_labels = {"local_rtx5060_cu128": "Local RTX 5060 (BF16)", "kaggle_t4x2": "Kaggle T4 x2 (FP16)"}
    hw_colors = {"local_rtx5060_cu128": "#0072B2", "kaggle_t4x2": "#D55E00"}
    w_hw = 0.34
    max_time = 10.0
    for h_idx, hp in enumerate(hw_profiles):
        times, vrams, has_vals = [], [], []
        for m_key in MODEL_ORDER:
            sub_h = (
                runs_df[(runs_df["model_key"] == m_key) & (runs_df["hardware_profile"] == hp)]
                if (not runs_df.empty and "hardware_profile" in runs_df.columns)
                else pd.DataFrame()
            )
            if not sub_h.empty:
                t_val = float(sub_h["train_time_s"].mean())
                v_val = float(sub_h["peak_vram_mb"].mean())
                times.append(t_val)
                vrams.append(v_val)
                has_vals.append(True)
                max_time = max(max_time, t_val)
            else:
                times.append(0.0)
                vrams.append(0.0)
                has_vals.append(False)
        offset = (h_idx - 0.5) * w_hw
        bars = ax_hw.bar(x + offset, times, w_hw, color=hw_colors[hp], label=hw_labels[hp], alpha=0.88)
        for b, t_v, v_v, ok in zip(bars, times, vrams, has_vals, strict=True):
            if ok:
                ax_hw.text(
                    b.get_x() + b.get_width() / 2,
                    t_v + max_time * 0.02,
                    f"{t_v:.1f}s\n{v_v:.0f}MB",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
            else:
                ax_hw.text(
                    b.get_x() + b.get_width() / 2,
                    max_time * 0.05,
                    "Pending\nKaggle Run",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#777777",
                    rotation=90,
                )
    ax_hw.set_xticks(x)
    ax_hw.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=9)
    ax_hw.set_ylim(0, max_time * 1.28)
    ax_hw.set_ylabel("Thời gian huấn luyện trung bình / run (giây)")
    ax_hw.set_title("(B) Local RTX 5060 vs Kaggle T4 x2 (Thời gian & Peak VRAM)", fontweight="bold")
    ax_hw.legend(fontsize=8.5, loc="upper right")
    ax_hw.grid(True, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    outputs["multiseed_and_hardware"] = p3

    # 4. step5_04_4model_x_3recipe_heatmap.png
    p4 = out_dir / "step5_04_4model_x_3recipe_heatmap.png"
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), dpi=150)
    fig.suptitle(
        "Step 5 (04/04) — Ma Trận Quyết Định 4 Mô Hình × 3 Cách Train (Best F1 / Optimal Conf / Peak VRAM)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    f1_mat = np.full((len(MODEL_ORDER), len(RECIPE_ORDER)), np.nan)
    conf_mat = np.full((len(MODEL_ORDER), len(RECIPE_ORDER)), np.nan)
    vram_mat = np.full((len(MODEL_ORDER), len(RECIPE_ORDER)), np.nan)

    for i, m_key in enumerate(MODEL_ORDER):
        for j, rid in enumerate(RECIPE_ORDER):
            if runs_df.empty:
                continue
            sub = runs_df[(runs_df["model_key"] == m_key) & (runs_df["recipe_id"] == rid)]
            if sub.empty:
                continue
            if "best_f1" in sub.columns:
                f1_mat[i, j] = float(sub["best_f1"].mean())
            if "best_conf" in sub.columns:
                conf_mat[i, j] = float(sub["best_conf"].mean())
            if "peak_vram_mb" in sub.columns:
                vram_mat[i, j] = float(sub["peak_vram_mb"].mean())

    panels = [
        (axes[0], f1_mat, "Best Val F1 (Cao = Tốt)", "YlGn", "{:.3f}", (0.0, 1.0)),
        (axes[1], conf_mat, "Best Conf Threshold", "Blues", "{:.2f}", (0.1, 0.55)),
        (axes[2], vram_mat, "Peak VRAM (MB) (Thấp = Nhẹ)", "Oranges", "{:.0f}", None),
    ]
    y_labels = [MODEL_LABELS[m] for m in MODEL_ORDER]
    x_labels = [RECIPE_SHORT[r].replace(": ", "\n") for r in RECIPE_ORDER]

    for ax, mat, title, cmap, fmt, vlim in panels:
        masked = np.ma.masked_invalid(mat)
        cmap_obj = plt.get_cmap(cmap).with_extremes(bad="#EEEEEE")
        im_kwargs: dict[str, Any] = {"cmap": cmap_obj, "aspect": "auto"}
        if vlim is not None:
            im_kwargs["vmin"], im_kwargs["vmax"] = vlim
        ax.imshow(masked, **im_kwargs)
        ax.set_xticks(np.arange(len(RECIPE_ORDER)))
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_yticks(np.arange(len(MODEL_ORDER)))
        ax.set_yticklabels(y_labels, fontsize=8.5)
        ax.set_title(title, fontweight="bold")
        for i in range(len(MODEL_ORDER)):
            for j in range(len(RECIPE_ORDER)):
                val = mat[i, j]
                txt = fmt.format(val) if not np.isnan(val) else "N/A"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#111111")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    outputs["heatmap"] = p4

    return outputs
