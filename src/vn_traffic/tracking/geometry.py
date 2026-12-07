"""Các hàm hình học 2D thuần túy cho Two-Gate Virtual Loop Counting.

Không chia cho 0, xử lý sạch vạch ngang/dọc/chéo và đoạn thẳng trùng tuyến tính
(collinear overlap), đồng thời hỗ trợ tự động co giãn tọa độ vạch và bán kính
triệt tiêu theo độ phân giải thực tế của camera (720p / 1080p / 4K).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

Point2D = tuple[float, float]
LineSegment = tuple[Point2D, Point2D]

_EPS = 1e-9


def signed_side(point: Point2D, line: LineSegment) -> float:
    """Tính tích có hướng 2D `(b.x - a.x)*(p.y - a.y) - (b.y - a.y)*(p.x - a.x)`.

    Dấu của kết quả cho biết điểm `point` nằm về phía nào của vector hướng `a -> b`
    (`0.0` nếu nằm đúng trên đường thẳng chứa đoạn).
    """
    a, b = line
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def segment_intersection_param(
    p1: Point2D,
    p2: Point2D,
    q1: Point2D,
    q2: Point2D,
) -> float | None:
    """Kiểm tra giao cắt `p1->p2` với `q1->q2` và trả về tham số `t in [0, 1]` dọc theo `p1->p2`.

    Trả về `None` nếu hai đoạn không giao nhau. Hỗ trợ đầy đủ cả đoạn thẳng đứng,
    nằm ngang, chéo, chạm đầu mút và trùng nhau (collinear overlap) mà không chia cho 0.
    """
    rx, ry = p2[0] - p1[0], p2[1] - p1[1]
    sx, sy = q2[0] - q1[0], q2[1] - q1[1]

    # Điểm đứng yên (p1 == p2) không thể tạo chuyển động cắt qua cổng (tránh dương tính giả trên vạch chéo)
    r_dot_r = rx * rx + ry * ry
    if r_dot_r <= _EPS:
        return None

    r_cross_s = rx * sy - ry * sx
    q_minus_p_x = q1[0] - p1[0]
    q_minus_p_y = q1[1] - p1[1]
    qmp_cross_r = q_minus_p_x * ry - q_minus_p_y * rx

    # Trường hợp song song hoặc thẳng hàng (collinear)
    if abs(r_cross_s) <= _EPS:
        if abs(qmp_cross_r) > _EPS:
            return None  # Song song tách rời

        t0 = ((q1[0] - p1[0]) * rx + (q1[1] - p1[1]) * ry) / r_dot_r
        t1 = ((q2[0] - p1[0]) * rx + (q2[1] - p1[1]) * ry) / r_dot_r
        t_low = max(0.0, min(t0, t1))
        t_high = min(1.0, max(t0, t1))
        if t_low <= t_high + _EPS:
            return float(min(max(t_low, 0.0), 1.0))
        return None

    # Hai đoạn cắt nhau tại 1 điểm duy nhất: p1 + t*r = q1 + u*s
    t = (q_minus_p_x * sy - q_minus_p_y * sx) / r_cross_s
    u = qmp_cross_r / r_cross_s
    if -_EPS <= t <= 1.0 + _EPS and -_EPS <= u <= 1.0 + _EPS:
        return float(min(max(t, 0.0), 1.0))
    return None


def segments_intersect(p1: Point2D, p2: Point2D, q1: Point2D, q2: Point2D) -> bool:
    """Trả về `True` nếu đoạn thẳng `p1->p2` giao hoặc chồng lấn với `q1->q2`."""
    return segment_intersection_param(p1, p2, q1, q2) is not None


def anchor_bottom_center(xyxy: np.ndarray | Sequence[float]) -> Point2D:
    """Lấy điểm neo đáy-giữa `((x1 + x2) / 2, y2)` — chuẩn cho bài toán tiếp xúc mặt đường."""
    x1, _y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
    return ((x1 + x2) * 0.5, y2)


def scale_line_to_frame(
    line: LineSegment | Sequence[Sequence[float]],
    ref_wh: tuple[int, int],
    target_wh: tuple[int, int],
) -> LineSegment:
    """Co giãn tỷ lệ tọa độ vạch cổng từ kích thước cấu hình `ref_wh` sang frame thực `target_wh`."""
    rw, rh = ref_wh
    tw, th = target_wh
    if rw <= 0 or rh <= 0 or tw <= 0 or th <= 0:
        raise ValueError(f"Kích thước ảnh phải dương: ref_wh={ref_wh}, target_wh={target_wh}")

    sx = tw / float(rw)
    sy = th / float(rh)
    p1 = (float(line[0][0]) * sx, float(line[0][1]) * sy)
    p2 = (float(line[1][0]) * sx, float(line[1][1]) * sy)
    return (p1, p2)


def scale_radius_to_frame(
    radius_px: float,
    ref_wh: tuple[int, int],
    target_wh: tuple[int, int],
) -> float:
    """Co giãn bán kính triệt tiêu theo `sqrt((tw*th)/(rw*rh))` để nhất quán vật lý qua 720p/1080p/4K."""
    rw, rh = ref_wh
    tw, th = target_wh
    if rw <= 0 or rh <= 0 or tw <= 0 or th <= 0:
        raise ValueError(f"Kích thước ảnh phải dương: ref_wh={ref_wh}, target_wh={target_wh}")
    scale = math.sqrt((tw * th) / float(rw * rh))
    return float(radius_px) * scale
