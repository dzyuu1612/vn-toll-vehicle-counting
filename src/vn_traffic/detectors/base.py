"""Giao diện chuẩn (`BaseDetector`) và bộ ánh xạ lớp COCO -> VN-6 dùng chung.

Tất cả 4 họ mô hình (`RF-DETR`, `D-FINE`, `RT-DETRv2`, `YOLO26`) đều phải đi qua
cùng một hợp đồng đầu ra `sv.Detections` chuẩn VN-6 (`class_id in 0..5`) để lớp
Tracking & Two-Gate Counting ở bước sau hoàn toàn độc lập với detector.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import supervision as sv

from vn_traffic.config import TaxonomyConfig


def empty_detections() -> sv.Detections:
    """Tạo `sv.Detections` rỗng chuẩn dtype (`float32` xyxy/conf, `int64` class_id)."""
    return sv.Detections(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        confidence=np.zeros((0,), dtype=np.float32),
        class_id=np.zeros((0,), dtype=np.int64),
    )


def normalize_detections(detections: sv.Detections) -> sv.Detections:
    """Chuẩn hóa dtype & shape cho `sv.Detections` (`float32` xyxy/confidence, `int64` class_id)."""
    if len(detections) == 0:
        return empty_detections()

    xyxy = np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4)
    confidence = (
        np.asarray(detections.confidence, dtype=np.float32).reshape(-1)
        if detections.confidence is not None
        else np.ones((len(xyxy),), dtype=np.float32)
    )
    class_id = (
        np.asarray(detections.class_id, dtype=np.int64).reshape(-1)
        if detections.class_id is not None
        else np.zeros((len(xyxy),), dtype=np.int64)
    )
    return sv.Detections(
        xyxy=xyxy,
        confidence=confidence,
        class_id=class_id,
        tracker_id=detections.tracker_id,
        data=dict(detections.data) if detections.data else {},
    )


def map_coco_detections_to_vn6(
    detections: sv.Detections,
    coco_id_to_name: dict[int, str],
    taxonomy: TaxonomyConfig,
) -> sv.Detections:
    """Ánh xạ `sv.Detections` từ nhãn COCO pretrained sang taxonomy VN-6 (6 lớp 0..5).

    Các lớp phương tiện COCO (`motorcycle->0`, `bicycle->1`, `car->2`, `bus->3`,
    `truck->4`) được giữ lại và đổi `class_id` theo `taxonomy`; các lớp ngoài phương
    tiện (`person`, `traffic light`, `train`, ...) bị loại bỏ sạch sẽ.

    Args:
        detections: Kết quả thô từ mô hình pretrained COCO.
        coco_id_to_name: Bảng ánh xạ `{raw_class_id: coco_class_name}` của checkpoint.
        taxonomy: Cấu hình `TaxonomyConfig` đã validate từ `configs/taxonomy_vn6.yaml`.

    Returns:
        `sv.Detections` chỉ chứa các phương tiện thuộc VN-6 với dtype chuẩn.
    """
    if len(detections) == 0 or detections.class_id is None:
        return empty_detections()

    coco_mapping = taxonomy.dataset_mappings.get("coco", {})
    name_to_vn6_id = taxonomy.name_to_id

    # Chuẩn hóa key về chữ thường để chịu được khác biệt viết hoa/khoảng trắng giữa các thư viện
    normalized_coco_map = {k.strip().lower(): v for k, v in coco_mapping.items()}

    keep_indices: list[int] = []
    mapped_ids: list[int] = []

    raw_ids = np.asarray(detections.class_id, dtype=np.int64)
    for idx, raw_id in enumerate(raw_ids.tolist()):
        raw_name = coco_id_to_name.get(int(raw_id), "").strip().lower()
        vn6_name = normalized_coco_map.get(raw_name)
        if vn6_name is None:
            continue
        vn6_id = name_to_vn6_id.get(vn6_name)
        if vn6_id is None:
            continue
        keep_indices.append(idx)
        mapped_ids.append(int(vn6_id))

    if not keep_indices:
        return empty_detections()

    idx_arr = np.asarray(keep_indices, dtype=np.int64)
    xyxy = np.asarray(detections.xyxy[idx_arr], dtype=np.float32).reshape(-1, 4)
    confidence = (
        np.asarray(detections.confidence[idx_arr], dtype=np.float32).reshape(-1)
        if detections.confidence is not None
        else np.ones((len(idx_arr),), dtype=np.float32)
    )
    class_id = np.asarray(mapped_ids, dtype=np.int64)

    return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)


class BaseDetector(ABC):
    """Lớp cơ sở trừu tượng thống nhất cho mọi detector trong hệ thống VN-6."""

    model_key: str
    class_names: dict[int, str]

    @abstractmethod
    def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
        """Nhận frame OpenCV BGR (`H, W, 3` uint8) và trả về `sv.Detections` chuẩn."""
        raise NotImplementedError
