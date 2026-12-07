"""Quy tắc hợp nhất Đầu kéo + Rơ-moóc (Container-Trailer Merge Rule).

Tại Việt Nam, xe đầu kéo container thường bị detector tách thành box rời
(`truck` cho cabin đầu kéo + `container_trailer` cho thùng rơ-moóc). Module này
dùng **gán neo không bắc cầu (non-transitive trailer-anchored matching)**:
1. Hai box `container_trailer` (`5` + `5`) chỉ gộp khi thực sự chồng lấn
   (`IoU >= iou_thresh` hoặc `containment >= containment_thresh`), không nối dây chuyền theo khoảng hở.
2. Mỗi `truck` (`4`) chỉ gắn tối đa vào **một** cụm `container_trailer` (`5`) khớp nhất,
   tuyệt đối không bắc cầu gộp nhầm các xe tải ở làn kế bên.
"""

from __future__ import annotations

import math

import numpy as np
import supervision as sv

from vn_traffic.detectors.base import empty_detections, normalize_detections

TRUCK_CLASS_ID = 4
CONTAINER_TRAILER_CLASS_ID = 5


def _pair_metrics(box_a: np.ndarray, box_b: np.ndarray) -> tuple[float, float, float, float, float]:
    """Tính `(iou, containment, edge_gap, min_diag, perp_overlap)` giữa hai bounding box."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    aw = max(0.0, ax2 - ax1)
    ah = max(0.0, ay2 - ay1)
    bw = max(0.0, bx2 - bx1)
    bh = max(0.0, by2 - by1)
    area_a = aw * ah
    area_b = bw * bh
    if area_a <= 0.0 or area_b <= 0.0:
        return (0.0, 0.0, float("inf"), 0.0, 0.0)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    union_area = area_a + area_b - inter
    iou = inter / union_area if union_area > 0.0 else 0.0
    containment = inter / min(area_a, area_b)

    dx = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    dy = max(0.0, max(ay1, by1) - min(ay2, by2))
    edge_gap = math.hypot(dx, dy)
    min_diag = min(math.hypot(aw, ah), math.hypot(bw, bh))

    overlap_x = iw / max(min(aw, bw), 1e-6)
    overlap_y = ih / max(min(ah, bh), 1e-6)
    if dx == 0.0 and dy == 0.0:
        perp_overlap = max(overlap_x, overlap_y)
    elif dx >= dy:
        perp_overlap = overlap_y
    else:
        perp_overlap = overlap_x

    return (iou, containment, edge_gap, min_diag, perp_overlap)


def _match_score(
    box_truck: np.ndarray,
    box_trailer: np.ndarray,
    iou_thresh: float,
    containment_thresh: float,
    gap_ratio: float,
) -> tuple[float, float, float, float] | None:
    """Trả về điểm khớp nếu `truck` đủ điều kiện gắn với `container_trailer`, ngược lại `None`."""
    iou, containment, edge_gap, min_diag, perp_overlap = _pair_metrics(box_truck, box_trailer)
    if iou >= iou_thresh or containment >= containment_thresh:
        return (containment, iou, perp_overlap, -edge_gap)
    if min_diag > 0.0 and edge_gap <= gap_ratio * min_diag and perp_overlap >= 0.40:
        return (containment, iou, perp_overlap, -edge_gap)
    return None


def _build_consistent_detections(
    xyxy: np.ndarray,
    confidence: np.ndarray,
    class_id: np.ndarray,
    tracker_id: np.ndarray | None,
) -> sv.Detections:
    return sv.Detections(
        xyxy=np.asarray(xyxy, dtype=np.float32).reshape(-1, 4),
        confidence=np.asarray(confidence, dtype=np.float32).reshape(-1),
        class_id=np.asarray(class_id, dtype=np.int64).reshape(-1),
        tracker_id=(
            np.asarray(tracker_id, dtype=np.int64).reshape(-1)
            if tracker_id is not None
            else None
        ),
        data={},
    )


def merge_container_trailer_detections(
    detections: sv.Detections,
    iou_thresh: float = 0.20,
    containment_thresh: float = 0.35,
    gap_ratio: float = 0.15,
) -> tuple[sv.Detections, int]:
    """Hợp nhất có neo rơ-moóc (non-transitive) giữa `truck` (`4`) và `container_trailer` (`5`).

    Returns:
        `(merged_detections, merge_count)` với cấu trúc field (`xyxy`, `confidence`,
        `class_id`, `tracker_id`, `data`) đồng nhất giữa trường hợp có và không gộp.
    """
    if len(detections) == 0:
        return empty_detections(), 0

    norm = normalize_detections(detections)
    n = len(norm)
    xyxy = norm.xyxy
    conf = norm.confidence
    cls_ids = norm.class_id
    in_tids = np.asarray(norm.tracker_id, dtype=np.int64) if norm.tracker_id is not None else None

    trailer_indices = [i for i in range(n) if int(cls_ids[i]) == CONTAINER_TRAILER_CLASS_ID]
    truck_indices = [i for i in range(n) if int(cls_ids[i]) == TRUCK_CLASS_ID]

    if not trailer_indices or (len(trailer_indices) < 2 and not truck_indices):
        return _build_consistent_detections(xyxy, conf, cls_ids, in_tids), 0

    # Bước 1: Chỉ gộp các cặp container_trailer (5 + 5) khi thực sự chồng lấn (IoU hoặc containment)
    trailer_clusters: list[list[int]] = []
    visited_trailers: set[int] = set()
    for i in trailer_indices:
        if i in visited_trailers:
            continue
        cluster = [i]
        visited_trailers.add(i)
        for j in trailer_indices:
            if j in visited_trailers:
                continue
            iou, containment, _, _, _ = _pair_metrics(xyxy[i], xyxy[j])
            if iou >= iou_thresh or containment >= containment_thresh:
                cluster.append(j)
                visited_trailers.add(j)
        trailer_clusters.append(cluster)

    # Tính box đại diện cho từng cụm trailer trước khi gắn truck (non-transitive)
    cluster_boxes = [
        np.array(
            [
                float(np.min(xyxy[c, 0])),
                float(np.min(xyxy[c, 1])),
                float(np.max(xyxy[c, 2])),
                float(np.max(xyxy[c, 3])),
            ],
            dtype=np.float32,
        )
        for c in trailer_clusters
    ]

    # Bước 2: Mỗi truck (4) chỉ gắn tối đa vào 1 cụm container_trailer (5) khớp nhất
    attached_trucks: dict[int, list[int]] = {c_idx: [] for c_idx in range(len(trailer_clusters))}
    unmatched_trucks: list[int] = []
    for t_idx in truck_indices:
        best_c_idx: int | None = None
        best_score: tuple[float, float, float, float] | None = None
        for c_idx, c_box in enumerate(cluster_boxes):
            score = _match_score(
                xyxy[t_idx],
                c_box,
                iou_thresh=iou_thresh,
                containment_thresh=containment_thresh,
                gap_ratio=gap_ratio,
            )
            if score is not None and (best_score is None or score > best_score):
                best_score = score
                best_c_idx = c_idx
        if best_c_idx is not None:
            attached_trucks[best_c_idx].append(t_idx)
        else:
            unmatched_trucks.append(t_idx)

    # Bước 3: Xuất danh sách box hợp nhất theo thứ tự nhất quán
    other_indices = [
        i for i in range(n) if int(cls_ids[i]) not in (TRUCK_CLASS_ID, CONTAINER_TRAILER_CLASS_ID)
    ]

    out_boxes: list[np.ndarray] = []
    out_confs: list[float] = []
    out_classes: list[int] = []
    out_tids: list[int] = []
    merge_count = 0

    for c_idx, base_members in enumerate(trailer_clusters):
        members = base_members + attached_trucks[c_idx]
        group_boxes = xyxy[members]
        out_boxes.append(
            np.array(
                [
                    float(np.min(group_boxes[:, 0])),
                    float(np.min(group_boxes[:, 1])),
                    float(np.max(group_boxes[:, 2])),
                    float(np.max(group_boxes[:, 3])),
                ],
                dtype=np.float32,
            )
        )
        out_confs.append(float(np.max(conf[members])))
        out_classes.append(CONTAINER_TRAILER_CLASS_ID)
        if in_tids is not None:
            best_member = max(members, key=lambda m: float(conf[m]))
            out_tids.append(int(in_tids[best_member]))
        merge_count += len(members) - 1

    for idx in unmatched_trucks + other_indices:
        out_boxes.append(xyxy[idx])
        out_confs.append(float(conf[idx]))
        out_classes.append(int(cls_ids[idx]))
        if in_tids is not None:
            out_tids.append(int(in_tids[idx]))

    merged_det = _build_consistent_detections(
        xyxy=np.vstack(out_boxes),
        confidence=np.asarray(out_confs, dtype=np.float32),
        class_id=np.asarray(out_classes, dtype=np.int64),
        tracker_id=np.asarray(out_tids, dtype=np.int64) if in_tids is not None else None,
    )
    return merged_det, merge_count
