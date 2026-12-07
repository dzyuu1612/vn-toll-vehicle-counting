"""Bộ đánh giá & quét đa ngưỡng (Multi-Threshold Sweep) chính xác trên tập Validation.

Thực hiện khớp hộp giới hạn theo lớp (class-aware greedy IoU matching) ở ngưỡng `IoU >= 0.50`:
1. Chạy suy luận ĐÚNG 1 LẦN trên mỗi ảnh `val` ở ngưỡng sàn (`min(0.05, min(conf_thresholds))`).
2. Lọc lại bộ dự đoán trong RAM cho từng ngưỡng `conf` trong `conf_sweep` của mỗi Recipe.
3. Tính chính xác `tp, fp, fn, precision, recall, f1, macro_f1, per_class_f1` cho mọi ngưỡng.
4. Chọn ngưỡng tối ưu `best_conf` theo `max(f1)` (ưu tiên `recall` cao hơn, rồi `conf` thấp hơn nếu hòa).
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vn_traffic.detectors.base import BaseDetector


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU `(N, M)` giữa 2 tập hộp `[x1, y1, x2, y2]`."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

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
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def load_coco_gt_by_image(
    coco_json_path: Path,
    images_dir: Path | None = None,
) -> tuple[dict[str, Path], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Đọc file `_annotations.coco.json` thành `(image_paths, gt_by_image)` tọa độ `xyxy`."""
    json_path = Path(coco_json_path)
    base_dir = Path(images_dir) if images_dir is not None else json_path.parent
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    id_to_key: dict[int, str] = {}
    image_paths: dict[str, Path] = {}
    gt_boxes_lists: dict[str, list[list[float]]] = {}
    gt_labels_lists: dict[str, list[int]] = {}

    for img_rec in payload.get("images", []):
        img_id = int(img_rec["id"])
        file_name = str(img_rec["file_name"])
        key = file_name
        id_to_key[img_id] = key
        image_paths[key] = base_dir / file_name
        gt_boxes_lists[key] = []
        gt_labels_lists[key] = []

    for ann in payload.get("annotations", []):
        img_id = int(ann["image_id"])
        key = id_to_key.get(img_id)
        if key is None:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0.0 or h <= 0.0:
            continue
        gt_boxes_lists[key].append([x, y, x + w, y + h])
        gt_labels_lists[key].append(int(ann["category_id"]))

    gt_by_image: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key in image_paths:
        boxes = gt_boxes_lists[key]
        labels = gt_labels_lists[key]
        if boxes:
            gt_by_image[key] = (
                np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                np.asarray(labels, dtype=np.int64).reshape(-1),
            )
        else:
            gt_by_image[key] = (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
    return image_paths, gt_by_image


def _prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    return precision, recall, f1


def evaluate_predictions_at_thresholds(
    gt_by_image: dict[str, tuple[np.ndarray, np.ndarray]],
    preds_by_image: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    conf_thresholds: list[float],
    class_names: dict[int, str],
    iou_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Đánh giá Precision/Recall/F1/Macro-F1 theo từng ngưỡng confidence bằng greedy IoU matching."""
    sorted_thresholds = sorted({float(c) for c in conf_thresholds})
    all_keys = sorted(set(gt_by_image.keys()) | set(preds_by_image.keys()))
    rows: list[dict[str, Any]] = []

    for conf_thr in sorted_thresholds:
        tp_per_cls: dict[int, int] = defaultdict(int)
        fp_per_cls: dict[int, int] = defaultdict(int)
        fn_per_cls: dict[int, int] = defaultdict(int)

        for key in all_keys:
            gt_boxes, gt_cls = gt_by_image.get(
                key,
                (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)),
            )
            p_boxes, p_scores, p_cls = preds_by_image.get(
                key,
                (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                ),
            )
            if len(p_scores) > 0:
                keep = p_scores >= conf_thr
                p_boxes = p_boxes[keep]
                p_scores = p_scores[keep]
                p_cls = p_cls[keep]

            present_classes = set(gt_cls.tolist()) | set(p_cls.tolist())
            for cls_id in present_classes:
                gt_mask = gt_cls == cls_id
                p_mask = p_cls == cls_id
                c_gt = gt_boxes[gt_mask]
                c_pb = p_boxes[p_mask]
                c_ps = p_scores[p_mask]

                n_gt = len(c_gt)
                n_p = len(c_pb)
                if n_p == 0:
                    fn_per_cls[cls_id] += n_gt
                    continue
                if n_gt == 0:
                    fp_per_cls[cls_id] += n_p
                    continue

                order = np.argsort(-c_ps)
                c_pb = c_pb[order]
                ious = _compute_iou_matrix(c_pb, c_gt)
                matched_gt = np.zeros((n_gt,), dtype=bool)
                tp_cls = 0
                fp_cls = 0
                for p_idx in range(n_p):
                    row_iou = ious[p_idx].copy()
                    row_iou[matched_gt] = -1.0
                    best_gt = int(np.argmax(row_iou))
                    if row_iou[best_gt] >= iou_threshold:
                        matched_gt[best_gt] = True
                        tp_cls += 1
                    else:
                        fp_cls += 1
                tp_per_cls[cls_id] += tp_cls
                fp_per_cls[cls_id] += fp_cls
                fn_per_cls[cls_id] += int(n_gt - matched_gt.sum())

        total_tp = sum(tp_per_cls.values())
        total_fp = sum(fp_per_cls.values())
        total_fn = sum(fn_per_cls.values())
        precision, recall, f1 = _prf1(total_tp, total_fp, total_fn)

        per_class_f1: dict[str, float] = {}
        active_class_f1s: list[float] = []
        for cls_id, cls_name in sorted(class_names.items()):
            c_tp = tp_per_cls[cls_id]
            c_fp = fp_per_cls[cls_id]
            c_fn = fn_per_cls[cls_id]
            _, _, c_f1 = _prf1(c_tp, c_fp, c_fn)
            per_class_f1[cls_name] = round(c_f1, 6)
            if (c_tp + c_fp + c_fn) > 0:
                active_class_f1s.append(c_f1)

        macro_f1 = float(np.mean(active_class_f1s)) if active_class_f1s else 0.0
        rows.append(
            {
                "conf": round(conf_thr, 4),
                "iou_threshold": float(iou_threshold),
                "tp": int(total_tp),
                "fp": int(total_fp),
                "fn": int(total_fn),
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "macro_f1": round(macro_f1, 6),
                "per_class_f1": per_class_f1,
            }
        )
    return rows


def select_best_threshold(sweep_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Chọn ngưỡng `conf` tốt nhất trên tập `val` (ưu tiên F1 cao nhất, hòa -> Recall -> conf thấp)."""
    if not sweep_rows:
        raise ValueError("sweep_rows rỗng, không thể chọn ngưỡng tối ưu.")
    return max(
        sweep_rows,
        key=lambda r: (float(r["f1"]), float(r["recall"]), -float(r["conf"])),
    )


def run_val_threshold_sweep(
    detector: BaseDetector,
    val_coco_json: Path,
    val_images_dir: Path,
    conf_thresholds: list[float],
    class_names: dict[int, str],
    max_images: int | None = None,
    iou_threshold: float = 0.50,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chạy suy luận 1 lượt trên tập `val` rồi quét toàn bộ ngưỡng `conf_thresholds` trong RAM."""
    if not conf_thresholds:
        raise ValueError("conf_thresholds không được rỗng.")

    image_paths, gt_by_image = load_coco_gt_by_image(val_coco_json, val_images_dir)
    selected_keys = sorted(image_paths.keys())
    if max_images is not None:
        selected_keys = selected_keys[:max_images]

    gt_subset = {k: gt_by_image[k] for k in selected_keys}
    floor_conf = min(0.05, float(min(conf_thresholds)))

    preds_by_image: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    t_start = time.perf_counter()
    evaluated_images = 0

    for key in selected_keys:
        img_path = image_paths[key]
        frame_bgr = cv2.imread(str(img_path))
        if frame_bgr is None:
            raise FileNotFoundError(f"Không đọc được ảnh validation: {img_path}")
        det = detector.predict(frame_bgr, conf_threshold=floor_conf)
        evaluated_images += 1
        if len(det) == 0:
            preds_by_image[key] = (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        else:
            xyxy = np.asarray(det.xyxy, dtype=np.float32).reshape(-1, 4)
            conf = (
                np.asarray(det.confidence, dtype=np.float32).reshape(-1)
                if det.confidence is not None
                else np.ones((len(xyxy),), dtype=np.float32)
            )
            cls_id = (
                np.asarray(det.class_id, dtype=np.int64).reshape(-1)
                if det.class_id is not None
                else np.zeros((len(xyxy),), dtype=np.int64)
            )
            preds_by_image[key] = (xyxy, conf, cls_id)

    elapsed_s = max(time.perf_counter() - t_start, 1e-9)
    sweep_rows = evaluate_predictions_at_thresholds(
        gt_by_image=gt_subset,
        preds_by_image=preds_by_image,
        conf_thresholds=conf_thresholds,
        class_names=class_names,
        iou_threshold=iou_threshold,
    )
    best_row = dict(select_best_threshold(sweep_rows))
    best_row["val_images_evaluated"] = evaluated_images
    best_row["val_eval_time_s"] = round(elapsed_s, 4)
    best_row["val_ms_per_image"] = round((elapsed_s / max(evaluated_images, 1)) * 1000.0, 2)
    best_row["val_throughput_img_s"] = round(evaluated_images / elapsed_s, 2)
    return sweep_rows, best_row
