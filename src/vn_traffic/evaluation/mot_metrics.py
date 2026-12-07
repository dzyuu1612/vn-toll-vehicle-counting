"""Bộ đánh giá Tracking MOT Tầng B chuẩn TrackEval / CLEAR MOT (NumPy + SciPy thuần).

Tính toán chính xác:
- CLEAR MOT (từng frame bằng Hungarian `linear_sum_assignment`): `TP`, `FP`, `FN`, `IDSW`,
  `Fragmentations`, `MOTA`, `MOTP` (IoU trung bình các cặp TP).
- Global Identity (`IDF1`, `IDP`, `IDR`, `IDTP`, `IDFP`, `IDFN`) bằng Hungarian trên ma trận
  đồng xuất hiện toàn cục `(gt_id, pred_id)`.
- HOTA (Luiten et al., 2021) qua 19 ngưỡng `alpha = 0.05..0.95`: `HOTA`, `DetA`, `AssA`.
- `evaluate_mot_dataset`: Cộng gộp chính xác trên toàn tập clip (tổng TP/FP/FN/IDSW/GT toàn cục).
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_HOTA_ALPHAS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU `(N, M)` giữa hai tập hộp `[x1, y1, x2, y2]`."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-12), 0.0).astype(np.float64)


def _extract_xyxy(item: dict[str, Any]) -> list[float]:
    if "xyxy" in item:
        x1, y1, x2, y2 = [float(v) for v in item["xyxy"]]
        return [x1, y1, x2, y2]
    if "bbox" in item:
        bx, by, bw, bh = [float(v) for v in item["bbox"]]
        return [bx, by, bx + max(0.0, bw), by + max(0.0, bh)]
    raise KeyError(f"Record MOT thiếu cả 'xyxy' và 'bbox': {item}")


def parse_mot_csv(path: Path) -> dict[int, list[dict[str, Any]]]:
    """Đọc file MOTChallenge 1.1 (9 cột) thành `dict[frame_id, list[dict]]`."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file MOT CSV: {csv_path}")

    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for line_no, row in enumerate(reader, start=1):
            if not row:
                continue
            if line_no == 1 and row[0].strip().lower() == "frame":
                continue
            if len(row) < 6:
                raise ValueError(
                    f"MOTChallenge CSV {csv_path.name} dòng {line_no} có ít hơn 6 cột: {row}"
                )
            frame_id = int(float(row[0]))
            track_id = int(float(row[1]))
            bx, by, bw, bh = float(row[2]), float(row[3]), float(row[4]), float(row[5])
            conf = float(row[6]) if len(row) > 6 and row[6] != "" else 1.0
            class_id = int(float(row[7])) if len(row) > 7 and row[7] != "" else -1
            visibility = float(row[8]) if len(row) > 8 and row[8] != "" else 1.0
            by_frame[frame_id].append(
                {
                    "track_id": track_id,
                    "bbox": [bx, by, bw, bh],
                    "xyxy": [bx, by, bx + max(0.0, bw), by + max(0.0, bh)],
                    "conf": conf,
                    "class_id": class_id,
                    "visibility": visibility,
                }
            )
    return dict(sorted(by_frame.items()))


def _match_frame_hungarian(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Khớp tối ưu Hungarian 1-1 trên 1 frame, chỉ giữ các cặp có `IoU >= iou_threshold`."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    ious = _compute_iou_matrix(gt_boxes, pred_boxes)
    # Gán cost rất lớn cho cặp không đạt ngưỡng để Hungarian không ép ghép sai
    invalid_cost = 1e6
    cost = np.where(ious >= iou_threshold, 1.0 - ious, invalid_cost)
    row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[tuple[int, int, float]] = []
    for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=False):
        iou_val = float(ious[r, c])
        if iou_val >= iou_threshold:
            matches.append((r, c, iou_val))
    return matches


def _evaluate_sequence_core(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    pred_by_frame: dict[int, list[dict[str, Any]]],
    iou_threshold: float = 0.50,
    hota_alphas: tuple[float, ...] | list[float] = DEFAULT_HOTA_ALPHAS,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Tính toán cả chỉ số sequence lẫn bộ tích lũy theo từng `alpha` để gộp nhiều clip chuẩn xác."""
    alphas = [float(a) for a in hota_alphas]
    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))

    # Pre-cache box arrays & track IDs cho từng frame để tái sử dụng qua mọi alpha
    frame_cache: list[tuple[list[int], np.ndarray, list[int], np.ndarray]] = []
    gt_total_len: Counter[int] = Counter()
    pred_total_len: Counter[int] = Counter()
    total_gt = 0
    total_pred = 0

    for frame_id in all_frames:
        gt_items = gt_by_frame.get(frame_id, [])
        pred_items = pred_by_frame.get(frame_id, [])
        g_ids = [int(item["track_id"]) for item in gt_items]
        p_ids = [int(item["track_id"]) for item in pred_items]
        g_boxes = (
            np.asarray([_extract_xyxy(item) for item in gt_items], dtype=np.float64)
            if gt_items
            else np.zeros((0, 4), dtype=np.float64)
        )
        p_boxes = (
            np.asarray([_extract_xyxy(item) for item in pred_items], dtype=np.float64)
            if pred_items
            else np.zeros((0, 4), dtype=np.float64)
        )
        gt_total_len.update(g_ids)
        pred_total_len.update(p_ids)
        total_gt += len(g_ids)
        total_pred += len(p_ids)
        frame_cache.append((g_ids, g_boxes, p_ids, p_boxes))

    # 1) CLEAR MOT & IDF1 tại `iou_threshold`
    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    fragmentations = 0
    sum_iou = 0.0

    last_matched_pred: dict[int, int] = {}
    ever_matched_gt: set[int] = set()
    was_matched_prev_gt: dict[int, bool] = {}
    cooccur_base: Counter[tuple[int, int]] = Counter()

    for g_ids, g_boxes, p_ids, p_boxes in frame_cache:
        matches = _match_frame_hungarian(g_boxes, p_boxes, iou_threshold=iou_threshold)
        matched_gt_indices = {r for r, _, _ in matches}
        tp += len(matches)
        fn += len(g_ids) - len(matches)
        fp += len(p_ids) - len(matches)

        for r, c, iou_val in matches:
            gid = g_ids[r]
            pid = p_ids[c]
            sum_iou += iou_val
            cooccur_base[(gid, pid)] += 1

            if gid in last_matched_pred and last_matched_pred[gid] != pid:
                idsw += 1
            if gid in ever_matched_gt and not was_matched_prev_gt.get(gid, False):
                fragmentations += 1

            last_matched_pred[gid] = pid
            ever_matched_gt.add(gid)
            was_matched_prev_gt[gid] = True

        for g_idx, gid in enumerate(g_ids):
            if g_idx not in matched_gt_indices:
                was_matched_prev_gt[gid] = False

    mota = 1.0 - ((fn + fp + idsw) / total_gt) if total_gt > 0 else (1.0 if total_pred == 0 else 0.0)
    motp = (sum_iou / tp) if tp > 0 else 0.0

    # Global track-ID Hungarian matching cho IDF1
    unique_gids = sorted(gt_total_len.keys())
    unique_pids = sorted(pred_total_len.keys())
    idtp = 0
    if unique_gids and unique_pids and cooccur_base:
        gid_to_idx = {gid: i for i, gid in enumerate(unique_gids)}
        pid_to_idx = {pid: j for j, pid in enumerate(unique_pids)}
        co_matrix = np.zeros((len(unique_gids), len(unique_pids)), dtype=np.float64)
        for (gid, pid), cnt in cooccur_base.items():
            co_matrix[gid_to_idx[gid], pid_to_idx[pid]] = float(cnt)
        row_ind, col_ind = linear_sum_assignment(-co_matrix)
        idtp = int(sum(co_matrix[r, c] for r, c in zip(row_ind, col_ind, strict=False)))

    idfn = total_gt - idtp
    idfp = total_pred - idtp
    idp = (idtp / (idtp + idfp)) if (idtp + idfp) > 0 else 0.0
    idr = (idtp / (idtp + idfn)) if (idtp + idfn) > 0 else 0.0
    idf1 = (2.0 * idtp / (2.0 * idtp + idfp + idfn)) if (2.0 * idtp + idfp + idfn) > 0 else 0.0

    # 2) HOTA qua 19 ngưỡng alpha
    alpha_records: list[dict[str, float]] = []
    deta_list: list[float] = []
    assa_list: list[float] = []
    hota_list: list[float] = []

    for alpha in alphas:
        cooccur_alpha: Counter[tuple[int, int]] = Counter()
        tp_a = 0
        for g_ids, g_boxes, p_ids, p_boxes in frame_cache:
            matches_a = _match_frame_hungarian(g_boxes, p_boxes, iou_threshold=alpha)
            tp_a += len(matches_a)
            for r, c, _ in matches_a:
                cooccur_alpha[(g_ids[r], p_ids[c])] += 1

        fp_a = total_pred - tp_a
        fn_a = total_gt - tp_a
        denom_det = tp_a + fp_a + fn_a
        det_a = (tp_a / denom_det) if denom_det > 0 else 0.0

        sum_ass_a = 0.0
        for (gid, pid), tpa in cooccur_alpha.items():
            fna = gt_total_len[gid] - tpa
            fpa = pred_total_len[pid] - tpa
            pair_denom = tpa + fpa + fna
            if pair_denom > 0:
                a_pair = tpa / pair_denom
                sum_ass_a += float(tpa) * a_pair

        ass_a = (sum_ass_a / tp_a) if tp_a > 0 else 0.0
        hota_a = float(np.sqrt(det_a * ass_a)) if (det_a > 0.0 and ass_a > 0.0) else 0.0

        deta_list.append(det_a)
        assa_list.append(ass_a)
        hota_list.append(hota_a)
        alpha_records.append(
            {
                "alpha": alpha,
                "tp": float(tp_a),
                "fp": float(fp_a),
                "fn": float(fn_a),
                "sum_ass_a": float(sum_ass_a),
            }
        )

    metrics = {
        "iou_threshold": float(iou_threshold),
        "total_gt": int(total_gt),
        "total_pred": int(total_pred),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "idsw": int(idsw),
        "fragmentations": int(fragmentations),
        "mota": round(float(mota), 6),
        "motp": round(float(motp), 6),
        "sum_iou": float(sum_iou),
        "idtp": int(idtp),
        "idfp": int(idfp),
        "idfn": int(idfn),
        "idp": round(float(idp), 6),
        "idr": round(float(idr), 6),
        "idf1": round(float(idf1), 6),
        "hota": round(float(np.mean(hota_list)) if hota_list else 0.0, 6),
        "deta": round(float(np.mean(deta_list)) if deta_list else 0.0, 6),
        "assa": round(float(np.mean(assa_list)) if assa_list else 0.0, 6),
    }
    return metrics, alpha_records


def evaluate_mot_sequence(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    pred_by_frame: dict[int, list[dict[str, Any]]],
    iou_threshold: float = 0.50,
    hota_alphas: tuple[float, ...] | list[float] = DEFAULT_HOTA_ALPHAS,
) -> dict[str, Any]:
    """Đánh giá đầy đủ HOTA, DetA, AssA, MOTA, MOTP, IDF1, IDSW, Fragmentations cho 1 đoạn clip."""
    metrics, _ = _evaluate_sequence_core(
        gt_by_frame=gt_by_frame,
        pred_by_frame=pred_by_frame,
        iou_threshold=iou_threshold,
        hota_alphas=hota_alphas,
    )
    metrics.pop("sum_iou", None)
    return metrics


def evaluate_mot_dataset(
    clip_pairs: list[tuple[str, dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]],
    iou_threshold: float = 0.50,
    hota_alphas: tuple[float, ...] | list[float] = DEFAULT_HOTA_ALPHAS,
) -> dict[str, Any]:
    """Tổng hợp chính xác chỉ số MOT trên nhiều clip Tầng B (cộng gộp toàn cục TP/FP/FN/IDSW/GT)."""
    if not clip_pairs:
        raise ValueError("clip_pairs không được rỗng khi đánh giá MOT dataset.")

    alphas = [float(a) for a in hota_alphas]
    global_alpha = {
        a: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "sum_ass_a": 0.0} for a in alphas
    }

    total_gt = 0
    total_pred = 0
    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    fragmentations = 0
    sum_iou = 0.0
    idtp = 0
    idfp = 0
    idfn = 0
    per_clip: dict[str, dict[str, Any]] = {}

    for clip_id, gt_by_frame, pred_by_frame in clip_pairs:
        clip_metrics, alpha_records = _evaluate_sequence_core(
            gt_by_frame=gt_by_frame,
            pred_by_frame=pred_by_frame,
            iou_threshold=iou_threshold,
            hota_alphas=alphas,
        )
        total_gt += clip_metrics["total_gt"]
        total_pred += clip_metrics["total_pred"]
        tp += clip_metrics["tp"]
        fp += clip_metrics["fp"]
        fn += clip_metrics["fn"]
        idsw += clip_metrics["idsw"]
        fragmentations += clip_metrics["fragmentations"]
        sum_iou += clip_metrics.pop("sum_iou", 0.0)
        idtp += clip_metrics["idtp"]
        idfp += clip_metrics["idfp"]
        idfn += clip_metrics["idfn"]
        per_clip[clip_id] = clip_metrics

        for rec in alpha_records:
            a = rec["alpha"]
            global_alpha[a]["tp"] += rec["tp"]
            global_alpha[a]["fp"] += rec["fp"]
            global_alpha[a]["fn"] += rec["fn"]
            global_alpha[a]["sum_ass_a"] += rec["sum_ass_a"]

    mota = 1.0 - ((fn + fp + idsw) / total_gt) if total_gt > 0 else (1.0 if total_pred == 0 else 0.0)
    motp = (sum_iou / tp) if tp > 0 else 0.0
    idp = (idtp / (idtp + idfp)) if (idtp + idfp) > 0 else 0.0
    idr = (idtp / (idtp + idfn)) if (idtp + idfn) > 0 else 0.0
    idf1 = (2.0 * idtp / (2.0 * idtp + idfp + idfn)) if (2.0 * idtp + idfp + idfn) > 0 else 0.0

    deta_list: list[float] = []
    assa_list: list[float] = []
    hota_list: list[float] = []
    for a in alphas:
        agg = global_alpha[a]
        tp_a, fp_a, fn_a = agg["tp"], agg["fp"], agg["fn"]
        denom = tp_a + fp_a + fn_a
        det_a = (tp_a / denom) if denom > 0 else 0.0
        ass_a = (agg["sum_ass_a"] / tp_a) if tp_a > 0 else 0.0
        hota_a = float(np.sqrt(det_a * ass_a)) if (det_a > 0.0 and ass_a > 0.0) else 0.0
        deta_list.append(det_a)
        assa_list.append(ass_a)
        hota_list.append(hota_a)

    return {
        "iou_threshold": float(iou_threshold),
        "num_clips": len(clip_pairs),
        "total_gt": int(total_gt),
        "total_pred": int(total_pred),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "idsw": int(idsw),
        "fragmentations": int(fragmentations),
        "mota": round(float(mota), 6),
        "motp": round(float(motp), 6),
        "idtp": int(idtp),
        "idfp": int(idfp),
        "idfn": int(idfn),
        "idp": round(float(idp), 6),
        "idr": round(float(idr), 6),
        "idf1": round(float(idf1), 6),
        "hota": round(float(np.mean(hota_list)) if hota_list else 0.0, 6),
        "deta": round(float(np.mean(deta_list)) if deta_list else 0.0, 6),
        "assa": round(float(np.mean(assa_list)) if assa_list else 0.0, 6),
        "per_clip": per_clip,
    }
