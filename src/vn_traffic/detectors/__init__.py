"""Gói adapter hợp nhất cho 4 họ mô hình nhận diện: RF-DETR, D-FINE, RT-DETRv2, YOLO26."""

from vn_traffic.detectors.adapters import (
    HFTransformersDetector,
    RFDETRDetector,
    YOLO26Detector,
    create_detector,
    resolve_device,
)
from vn_traffic.detectors.base import (
    BaseDetector,
    empty_detections,
    map_coco_detections_to_vn6,
    normalize_detections,
)
from vn_traffic.detectors.weights_registry import (
    load_registered_weights,
    sync_pilot_weights,
)

__all__ = [
    "BaseDetector",
    "HFTransformersDetector",
    "RFDETRDetector",
    "YOLO26Detector",
    "create_detector",
    "empty_detections",
    "load_registered_weights",
    "map_coco_detections_to_vn6",
    "normalize_detections",
    "resolve_device",
    "sync_pilot_weights",
]
