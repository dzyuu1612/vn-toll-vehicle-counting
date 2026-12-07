"""Bộ đánh giá Detection Tầng A theo chuẩn COCO (`pycocotools.COCOeval`) & ma trận nhầm lẫn 7×7.

Hỗ trợ:
- `evaluate_coco_detection`: Tính mAP@50:95, mAP@50, mAP@75, AP_small/medium/large,
  Per-Class AP@50 & AP@50:95, Precision/Recall/F1/Macro-F1 tại `operating_conf`,
  Ma trận nhầm lẫn 7×7 (6 lớp VN-6 + `background_fp_fn`), và điểm theo từng lát cắt (`stratum`).
- `predict_coco_dataset`: Chạy suy luận `BaseDetector` trên tập ảnh COCO để sinh list dự đoán chuẩn.
"""

from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from vn_traffic.config import TaxonomyConfig
from vn_traffic.detectors.base import BaseDetector


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU `(N, M)` giữa hai tập hộp `[x1, y1, x2, y2]`."""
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


def _prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    return precision, recall, f1


def _load_coco_gt_object(gt_coco_json: Path) -> tuple[COCO, dict[str, Any]]:
    """Nạp COCO GT an toàn, đảm bảo mọi annotation có `iscrowd` và `area` hợp lệ cho `COCOeval`."""
    raw = json.loads(Path(gt_coco_json).read_text(encoding="utf-8"))
    dataset = {
        "info": raw.get("info", {}),
        "licenses": raw.get("licenses", []),
        "categories": raw.get("categories", []),
        "images": raw.get("images", []),
        "annotations": [],
    }
    for idx, ann in enumerate(raw.get("annotations", []), start=1):
        copied = dict(ann)
        copied.setdefault("id", idx)
        copied.setdefault("iscrowd", 0)
        if "area" not in copied or float(copied["area"]) <= 0.0:
            bx, by, bw, bh = [float(v) for v in copied["bbox"]]
            copied["area"] = max(0.0, bw * bh)
        dataset["annotations"].append(copied)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = dataset
        coco_gt.createIndex()
    return coco_gt, raw


def _safe_stat(val: float) -> float:
    return round(max(0.0, float(val)), 6)


def _mean_valid_precision(slice_arr: np.ndarray) -> float:
    valid = slice_arr[slice_arr > -1.0]
    if valid.size == 0:
        return 0.0
    return round(float(np.mean(valid)), 6)


def _xywh_to_xyxy(bbox: list[float] | tuple[float, ...]) -> list[float]:
    x, y, w, h = [float(v) for v in bbox]
    return [x, y, x + max(0.0, w), y + max(0.0, h)]


def evaluate_coco_detection(
    gt_coco_json: Path,
    predictions: list[dict[str, Any]],
    taxonomy: TaxonomyConfig,
    operating_conf: float = 0.25,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Đánh giá Detection chuẩn COCO + Operating-Point P/R/F1 + Confusion Matrix 7×7 + Per-Stratum.

    Args:
        gt_coco_json: Đường dẫn file COCO JSON chuẩn VN-6.
        predictions: Danh sách dự đoán COCO (`image_id`, `category_id`, `bbox` `[x,y,w,h]`, `score`).
        taxonomy: Cấu hình `TaxonomyConfig` chuẩn 6 lớp VN (`0..5`).
        operating_conf: Ngưỡng confidence dùng để tính P/R/F1, Confusion Matrix 7×7 và Per-Stratum.
        iou_threshold: Ngưỡng IoU cho đánh giá operating point (mặc định `0.50`).

    Returns:
        Dictionary chứa đầy đủ chỉ số COCO, per-class AP/F1, ma trận 7×7 và per-stratum metrics.
    """
    coco_gt, raw_gt = _load_coco_gt_object(Path(gt_coco_json))
    vn6_classes = sorted(taxonomy.classes, key=lambda c: c.id)
    class_names = {c.id: c.name for c in vn6_classes}

    per_class_ap50: dict[str, float] = {c.name: 0.0 for c in vn6_classes}
    per_class_ap50_95: dict[str, float] = {c.name: 0.0 for c in vn6_classes}

    # 1) COCOeval chuẩn (xử lý an toàn khi predictions == [])
    if predictions and len(raw_gt.get("images", [])) > 0:
        clean_preds = []
        for pred in predictions:
            bx, by, bw, bh = [float(v) for v in pred["bbox"]]
            clean_preds.append(
                {
                    "image_id": int(pred["image_id"]),
                    "category_id": int(pred["category_id"]),
                    "bbox": [bx, by, max(0.0, bw), max(0.0, bh)],
                    "score": float(pred["score"]),
                }
            )
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(clean_preds)
            coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
            coco_eval.params.catIds = [c.id for c in vn6_classes]
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

        stats = coco_eval.stats
        map_50_95 = _safe_stat(stats[0])
        map_50 = _safe_stat(stats[1])
        map_75 = _safe_stat(stats[2])
        ap_small = _safe_stat(stats[3])
        ap_medium = _safe_stat(stats[4])
        ap_large = _safe_stat(stats[5])

        precision_tensor = coco_eval.eval.get("precision")
        if precision_tensor is not None and precision_tensor.size > 0:
            for k_idx, cat_id in enumerate(coco_eval.params.catIds):
                cls_name = class_names.get(int(cat_id))
                if cls_name is None:
                    continue
                # T=10 (idx 0 = IoU 0.50), R=101, K=cat, A=4 (0=all), M=3 (2=maxDets 100)
                per_class_ap50[cls_name] = _mean_valid_precision(precision_tensor[0, :, k_idx, 0, 2])
                per_class_ap50_95[cls_name] = _mean_valid_precision(
                    precision_tensor[:, :, k_idx, 0, 2]
                )
    else:
        map_50_95 = 0.0
        map_50 = 0.0
        map_75 = 0.0
        ap_small = 0.0
        ap_medium = 0.0
        ap_large = 0.0

    # 2) Operating-point P/R/F1, Confusion Matrix 7×7 & Per-Stratum
    gt_by_img: dict[int, list[tuple[list[float], int]]] = defaultdict(list)
    img_stratum: dict[int, str] = {}
    has_stratum = False
    for img in raw_gt.get("images", []):
        img_id = int(img["id"])
        gt_by_img.setdefault(img_id, [])
        if "stratum" in img and img["stratum"]:
            img_stratum[img_id] = str(img["stratum"])
            has_stratum = True
        else:
            img_stratum[img_id] = "unknown"

    for ann in raw_gt.get("annotations", []):
        img_id = int(ann["image_id"])
        if img_id not in img_stratum:
            continue
        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        if bw <= 0.0 or bh <= 0.0:
            continue
        gt_by_img[img_id].append((_xywh_to_xyxy([bx, by, bw, bh]), int(ann["category_id"])))

    preds_by_img: dict[int, list[tuple[list[float], float, int]]] = defaultdict(list)
    for pred in predictions:
        score = float(pred["score"])
        if score < operating_conf:
            continue
        img_id = int(pred["image_id"])
        preds_by_img[img_id].append(
            (_xywh_to_xyxy(pred["bbox"]), score, int(pred["category_id"]))
        )

    cm_labels = [c.name for c in vn6_classes] + ["background_fp_fn"]
    cm_matrix = np.zeros((7, 7), dtype=np.int64)
    bg_idx = 6

    tp_per_cls: dict[int, int] = defaultdict(int)
    fp_per_cls: dict[int, int] = defaultdict(int)
    fn_per_cls: dict[int, int] = defaultdict(int)
    stratum_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "num_images": 0}
    )

    all_img_ids = sorted(set(img_stratum.keys()) | set(preds_by_img.keys()))
    for img_id in all_img_ids:
        stratum_name = img_stratum.get(img_id, "unknown")
        if img_id in img_stratum:
            stratum_counts[stratum_name]["num_images"] += 1

        gt_items = gt_by_img.get(img_id, [])
        pred_items = sorted(preds_by_img.get(img_id, []), key=lambda x: -x[1])

        n_gt = len(gt_items)
        n_pred = len(pred_items)
        gt_boxes = (
            np.asarray([g[0] for g in gt_items], dtype=np.float32)
            if n_gt > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        gt_labels = [g[1] for g in gt_items]
        pred_boxes = (
            np.asarray([p[0] for p in pred_items], dtype=np.float32)
            if n_pred > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        pred_labels = [p[2] for p in pred_items]

        ious = _compute_iou_matrix(pred_boxes, gt_boxes)
        matched_gt = np.zeros((n_gt,), dtype=bool)
        matched_pred = np.zeros((n_pred,), dtype=bool)

        img_tp = 0
        img_fp = 0
        img_fn = 0

        # Bước 2a: Khớp cùng lớp ưu tiên trước (theo thứ tự score giảm dần) để TP/FP/FN chuẩn xác
        for p_idx in range(n_pred):
            p_cls = pred_labels[p_idx]
            best_gt = -1
            best_iou = iou_threshold - 1e-9
            for g_idx in range(n_gt):
                if matched_gt[g_idx] or gt_labels[g_idx] != p_cls:
                    continue
                iou_val = float(ious[p_idx, g_idx])
                if iou_val >= iou_threshold and iou_val > best_iou:
                    best_iou = iou_val
                    best_gt = g_idx
            if best_gt >= 0:
                matched_gt[best_gt] = True
                matched_pred[p_idx] = True
                tp_per_cls[p_cls] += 1
                img_tp += 1
                if 0 <= p_cls < 6:
                    cm_matrix[p_cls, p_cls] += 1

        # Bước 2b: Cập nhật FP/FN cho lớp & ghép cặp chéo lớp cho Confusion Matrix 7×7
        for p_idx in range(n_pred):
            if matched_pred[p_idx]:
                continue
            p_cls = pred_labels[p_idx]
            fp_per_cls[p_cls] += 1
            img_fp += 1

        for g_idx in range(n_gt):
            if matched_gt[g_idx]:
                continue
            g_cls = gt_labels[g_idx]
            fn_per_cls[g_cls] += 1
            img_fn += 1

        # Ghép cặp chéo lớp trên các box chưa khớp để điền ô nhầm lẫn giữa các lớp xe
        cm_gt_used = matched_gt.copy()
        for p_idx in range(n_pred):
            if matched_pred[p_idx]:
                continue
            p_cls = pred_labels[p_idx]
            best_gt = -1
            best_iou = iou_threshold - 1e-9
            for g_idx in range(n_gt):
                if cm_gt_used[g_idx]:
                    continue
                iou_val = float(ious[p_idx, g_idx])
                if iou_val >= iou_threshold and iou_val > best_iou:
                    best_iou = iou_val
                    best_gt = g_idx
            p_col = p_cls if 0 <= p_cls < 6 else bg_idx
            if best_gt >= 0:
                cm_gt_used[best_gt] = True
                g_cls = gt_labels[best_gt]
                g_row = g_cls if 0 <= g_cls < 6 else bg_idx
                cm_matrix[g_row, p_col] += 1
            else:
                cm_matrix[bg_idx, p_col] += 1

        for g_idx in range(n_gt):
            if cm_gt_used[g_idx]:
                continue
            g_cls = gt_labels[g_idx]
            g_row = g_cls if 0 <= g_cls < 6 else bg_idx
            cm_matrix[g_row, bg_idx] += 1

        stratum_counts[stratum_name]["tp"] += img_tp
        stratum_counts[stratum_name]["fp"] += img_fp
        stratum_counts[stratum_name]["fn"] += img_fn

    total_tp = sum(tp_per_cls.values())
    total_fp = sum(fp_per_cls.values())
    total_fn = sum(fn_per_cls.values())
    precision, recall, f1 = _prf1(total_tp, total_fp, total_fn)

    per_class_f1: dict[str, float] = {}
    active_f1s: list[float] = []
    for c in vn6_classes:
        c_tp = tp_per_cls[c.id]
        c_fp = fp_per_cls[c.id]
        c_fn = fn_per_cls[c.id]
        _, _, c_f1 = _prf1(c_tp, c_fp, c_fn)
        per_class_f1[c.name] = round(c_f1, 6)
        if (c_tp + c_fp + c_fn) > 0:
            active_f1s.append(c_f1)
    macro_f1 = round(float(np.mean(active_f1s)), 6) if active_f1s else 0.0

    per_stratum: dict[str, dict[str, Any]] = {}
    if has_stratum:
        for s_name, counts in sorted(stratum_counts.items()):
            if counts["num_images"] == 0:
                continue
            s_p, s_r, s_f1 = _prf1(counts["tp"], counts["fp"], counts["fn"])
            per_stratum[s_name] = {
                "num_images": int(counts["num_images"]),
                "tp": int(counts["tp"]),
                "fp": int(counts["fp"]),
                "fn": int(counts["fn"]),
                "precision": round(s_p, 6),
                "recall": round(s_r, 6),
                "f1": round(s_f1, 6),
            }

    return {
        "operating_conf": float(operating_conf),
        "iou_threshold": float(iou_threshold),
        "num_images": len(raw_gt.get("images", [])),
        "num_gt_annotations": len(raw_gt.get("annotations", [])),
        "num_predictions": len(predictions),
        "map_50_95": map_50_95,
        "map_50": map_50,
        "map_75": map_75,
        "ap_small": ap_small,
        "ap_medium": ap_medium,
        "ap_large": ap_large,
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap50_95,
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": {
            "labels": cm_labels,
            "matrix": cm_matrix.tolist(),
        },
        "per_stratum": per_stratum,
    }


def predict_coco_dataset(
    detector: BaseDetector,
    gt_coco_json: Path,
    images_dir: Path | None = None,
    conf_threshold: float = 0.05,
    max_images: int | None = None,
) -> list[dict[str, Any]]:
    """Chạy `BaseDetector` trên tập ảnh COCO JSON và trả về list prediction đúng format `COCOeval`."""
    json_path = Path(gt_coco_json)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    images = payload.get("images", [])
    if max_images is not None:
        images = images[:max_images]

    base_candidates = [
        Path(images_dir) if images_dir is not None else json_path.parent,
        json_path.parent / "images",
        json_path.parent,
    ]

    predictions: list[dict[str, Any]] = []
    for img in images:
        img_id = int(img["id"])
        file_name = str(img["file_name"])
        img_path = next((cand / file_name for cand in base_candidates if (cand / file_name).is_file()), None)
        if img_path is None:
            raise FileNotFoundError(f"Không tìm thấy ảnh COCO '{file_name}' quanh {json_path.parent}")

        frame_bgr = cv2.imread(str(img_path))
        if frame_bgr is None:
            raise RuntimeError(f"OpenCV không đọc được ảnh: {img_path}")

        det = detector.predict(frame_bgr, conf_threshold=conf_threshold)
        if len(det) == 0:
            continue

        xyxy = np.asarray(det.xyxy, dtype=np.float32).reshape(-1, 4)
        scores = (
            np.asarray(det.confidence, dtype=np.float32).reshape(-1)
            if det.confidence is not None
            else np.ones((len(xyxy),), dtype=np.float32)
        )
        cls_ids = (
            np.asarray(det.class_id, dtype=np.int64).reshape(-1)
            if det.class_id is not None
            else np.zeros((len(xyxy),), dtype=np.int64)
        )
        for box, score, cls_id in zip(xyxy.tolist(), scores.tolist(), cls_ids.tolist(), strict=False):
            x1, y1, x2, y2 = box
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            predictions.append(
                {
                    "image_id": img_id,
                    "category_id": int(cls_id),
                    "bbox": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
                    "score": round(float(score), 6),
                }
            )
    return predictions
