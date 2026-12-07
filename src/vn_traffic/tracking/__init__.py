"""Engine theo dõi đa đối tượng (`trackers.ByteTrackTracker`) và Two-Gate Virtual Loop Counting (Step 4)."""

from vn_traffic.tracking.class_smoother import CausalClassSmoother
from vn_traffic.tracking.container_merge import (
    CONTAINER_TRAILER_CLASS_ID,
    TRUCK_CLASS_ID,
    merge_container_trailer_detections,
)
from vn_traffic.tracking.geometry import (
    LineSegment,
    Point2D,
    anchor_bottom_center,
    scale_line_to_frame,
    scale_radius_to_frame,
    segment_intersection_param,
    segments_intersect,
    signed_side,
)
from vn_traffic.tracking.pipeline import FrameResult, StationCountingPipeline
from vn_traffic.tracking.two_gate_counter import (
    CrossingEvent,
    TwoGateCounter,
    aggregate_5min_buckets,
)

__all__ = [
    "CONTAINER_TRAILER_CLASS_ID",
    "CausalClassSmoother",
    "CrossingEvent",
    "FrameResult",
    "LineSegment",
    "Point2D",
    "StationCountingPipeline",
    "TRUCK_CLASS_ID",
    "TwoGateCounter",
    "aggregate_5min_buckets",
    "anchor_bottom_center",
    "merge_container_trailer_detections",
    "scale_line_to_frame",
    "scale_radius_to_frame",
    "segment_intersection_param",
    "segments_intersect",
    "signed_side",
]
