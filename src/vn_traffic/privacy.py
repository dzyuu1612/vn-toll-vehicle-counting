"""Privacy-by-Design utilities: làm mờ vùng biển số/khuôn mặt & kiểm tra payload không chứa PII."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

PRIVACY_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
FORBIDDEN_PII_KEYS: frozenset[str] = frozenset(
    {"plate_text", "license_plate", "face_crop", "raw_image_bytes", "frame_b64"}
)
UPPER_FACE_BLUR_CLASS_IDS: frozenset[int] = frozenset({0, 1, 2})  # motorbike, bicycle, car


def is_privacy_blur_enabled(explicit: bool | None = None) -> bool:
    """Xác định trạng thái bật làm mờ vùng nhạy cảm từ tham số hoặc `VN_TOLL_PRIVACY_BLUR`."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("VN_TOLL_PRIVACY_BLUR", "false").strip().lower()
    return raw in PRIVACY_TRUE_VALUES


def _make_odd_kernel(size: int, max_kernel: int = 31) -> int:
    k = min(max_kernel, max(3, int(size)))
    if k % 2 == 0:
        k = k - 1 if k > 3 else 3
    return k


def _blur_box_region(canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    h, w = canvas.shape[:2]
    cx1 = max(0, min(w, x1))
    cx2 = max(0, min(w, x2))
    cy1 = max(0, min(h, y1))
    cy2 = max(0, min(h, y2))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return

    roi = canvas[cy1:cy2, cx1:cx2]
    if roi.size == 0:
        return
    kx = _make_odd_kernel(cx2 - cx1, max_kernel=31)
    ky = _make_odd_kernel(cy2 - cy1, max_kernel=31)
    canvas[cy1:cy2, cx1:cx2] = cv2.GaussianBlur(roi, (kx, ky), 0)


def anonymize_vehicle_regions(
    frame_bgr: np.ndarray,
    bboxes_xyxy: np.ndarray | list[list[float]] | None = None,
    blur_upper_band_ratio: float = 0.0,
    class_ids: np.ndarray | Sequence[int] | None = None,
) -> np.ndarray:
    """Trả về bản sao khung hình đã làm mờ vùng biển số (38% dưới) và khuôn mặt/kính lái (28% trên)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if blur_upper_band_ratio > 0.0:
        band_h = max(0, min(h, int(round(h * float(blur_upper_band_ratio)))))
        if band_h >= 2:
            _blur_box_region(out, 0, 0, w, band_h)

    if bboxes_xyxy is None:
        return out

    boxes_arr = np.asarray(bboxes_xyxy, dtype=np.float32)
    if boxes_arr.size == 0:
        return out
    if boxes_arr.ndim == 1:
        boxes_arr = boxes_arr.reshape(1, -1)

    cls_list: list[int] | None = None
    if class_ids is not None:
        cls_arr = np.asarray(class_ids, dtype=np.int64).reshape(-1)
        if len(cls_arr) == len(boxes_arr):
            cls_list = [int(c) for c in cls_arr.tolist()]

    for idx, box in enumerate(boxes_arr):
        if len(box) < 4:
            continue
        x1 = max(0, min(w, int(round(float(box[0])))))
        y1 = max(0, min(h, int(round(float(box[1])))))
        x2 = max(0, min(w, int(round(float(box[2])))))
        y2 = max(0, min(h, int(round(float(box[3])))))
        bw = x2 - x1
        bh = y2 - y1
        if bw < 2 or bh < 2:
            continue

        # Vùng biển số: 38% chiều cao phía dưới của bounding box phương tiện
        plate_y1 = max(y1, int(round(y2 - 0.38 * bh)))
        _blur_box_region(out, x1, plate_y1, x2, y2)

        # Vùng khuôn mặt người lái / kính lái: 28% phía trên (xe máy, xe đạp, ô tô hoặc mặc định)
        cls_id = cls_list[idx] if cls_list is not None else None
        if cls_id is None or cls_id in UPPER_FACE_BLUR_CLASS_IDS:
            face_y2 = min(y2, int(round(y1 + 0.28 * bh)))
            _blur_box_region(out, x1, y1, x2, face_y2)

    return out


def assert_event_payload_privacy_safe(payload: dict[str, Any]) -> None:
    """Từ chối payload sự kiện nếu chứa khóa PII nhạy cảm (biển số, khuôn mặt, ảnh thô)."""
    found: set[str] = set()

    def _scan(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                if str(key) in FORBIDDEN_PII_KEYS:
                    found.add(str(key))
                _scan(val)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _scan(item)

    _scan(payload)
    if found:
        raise ValueError(
            f"Payload sự kiện vi phạm Privacy-by-Design: phát hiện khóa PII cấm {sorted(found)}."
        )
