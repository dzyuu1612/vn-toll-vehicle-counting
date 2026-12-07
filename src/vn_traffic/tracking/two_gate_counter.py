"""Máy trạng thái đếm xe 2 cổng (Two-Gate Virtual Loop State Machine).

Giải quyết triệt để 3 lỗi phổ biến của vạch đếm đơn (single-line counting):
1. Xe dừng/nhích (stop-and-go jitter) trên vạch không bao giờ bị đếm lặp.
2. Xe chạy rất nhanh vượt qua cả Entry Gate và Exit Gate trong 1 frame vẫn được
   nhận diện đúng chiều nhờ kiểm tra tham số giao cắt `t_entry < t_exit`.
3. Xe bị đổi ID do che khuất cục bộ (ID switch sau xe buýt) bị chặn đếm trùng bằng
   Spatial-Temporal Suppression (cùng chiều, trong bán kính co giãn & cửa sổ thời gian).
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import supervision as sv
from pydantic import BaseModel

from vn_traffic.config import StationConfig, TaxonomyConfig
from vn_traffic.tracking.class_smoother import CausalClassSmoother
from vn_traffic.tracking.geometry import (
    Point2D,
    anchor_bottom_center,
    scale_line_to_frame,
    scale_radius_to_frame,
    segment_intersection_param,
)


class CrossingEvent(BaseModel):
    """Sự kiện một phương tiện hoàn tất vượt qua Two-Gate Virtual Loop."""

    event_id: str
    camera_id: str
    line_id: str
    track_id: int
    class_id: int
    class_name: str
    direction: str
    confidence: float
    frame_idx: int
    pts_ms: float
    crossed_at_utc: str
    anchor_x: float
    anchor_y: float
    dwell_ms: float


@dataclass(slots=True)
class _TrackGateState:
    state: str  # "IDLE" | "ENTERED_ENTRY" | "ENTERED_EXIT" | "COUNTED"
    prev_anchor: Point2D
    last_seen_ms: float
    entry_pts_ms: float | None = None
    locked_class_id: int | None = None


@dataclass(frozen=True, slots=True)
class _SuppressionRecord:
    direction: str
    class_id: int
    anchor: Point2D
    pts_ms: float


class TwoGateCounter:
    """Bộ đếm xe 2 cổng (`Entry Gate` -> `Exit Gate`) hỗ trợ 1 chiều hoặc 2 chiều."""

    def __init__(
        self,
        station_cfg: StationConfig,
        taxonomy: TaxonomyConfig,
        frame_wh: tuple[int, int] | None = None,
        stream_start_utc: datetime | None = None,
        line_id: str = "virtual_loop_01",
        class_smoother: CausalClassSmoother | None = None,
    ) -> None:
        self.station_cfg = station_cfg
        self.taxonomy = taxonomy
        self.id_to_name = taxonomy.id_to_name
        self.line_id = line_id
        self.class_smoother = class_smoother

        ref_wh = (station_cfg.frame_width, station_cfg.frame_height)
        actual_wh = frame_wh or ref_wh
        self.frame_wh = actual_wh

        self.entry_line = scale_line_to_frame(station_cfg.virtual_loop.entry_line, ref_wh, actual_wh)
        self.exit_line = scale_line_to_frame(station_cfg.virtual_loop.exit_line, ref_wh, actual_wh)
        self.scaled_suppression_radius_px = scale_radius_to_frame(
            station_cfg.counting.spatial_suppression_radius_px,
            ref_wh,
            actual_wh,
        )

        counting = station_cfg.counting
        self.inbound_direction = station_cfg.virtual_loop.direction_name
        self.outbound_direction = counting.outbound_direction_name
        self.bidirectional = counting.bidirectional
        self.lock_class_at_entry_gate = counting.lock_class_at_entry_gate
        self.suppression_window_ms = counting.spatial_suppression_window_s * 1000.0
        self.max_dwell_ms = counting.max_dwell_s * 1000.0
        self.state_ttl_ms = counting.state_ttl_s * 1000.0

        if stream_start_utc is None:
            self.stream_start_utc = datetime.now(UTC)
        elif stream_start_utc.tzinfo is None:
            self.stream_start_utc = stream_start_utc.replace(tzinfo=UTC)
        else:
            self.stream_start_utc = stream_start_utc.astimezone(UTC)

        self._states: dict[int, _TrackGateState] = {}
        self._suppression_buffer: list[_SuppressionRecord] = []
        self._events: list[CrossingEvent] = []
        self._last_prune_ms: float = 0.0

        self.suppressed_duplicates: int = 0
        self.total_counts: dict[str, int] = {self.inbound_direction: 0}
        self.counts_by_direction_and_class: dict[str, dict[str, int]] = {
            self.inbound_direction: {name: 0 for name in self.id_to_name.values()}
        }
        if self.bidirectional:
            self.total_counts[self.outbound_direction] = 0
            self.counts_by_direction_and_class[self.outbound_direction] = {
                name: 0 for name in self.id_to_name.values()
            }

    @property
    def events(self) -> list[CrossingEvent]:
        """Danh sách toàn bộ `CrossingEvent` đã ghi nhận."""
        return list(self._events)

    def _pts_to_utc_iso(self, pts_ms: float) -> str:
        ts = self.stream_start_utc + timedelta(milliseconds=float(pts_ms))
        return ts.astimezone(UTC).isoformat()

    def _is_spatially_suppressed(
        self,
        direction: str,
        class_id: int,
        anchor: Point2D,
        pts_ms: float,
    ) -> bool:
        """Kiểm tra có sự kiện trùng lặp cùng chiều, cùng lớp phương tiện, gần nhau trong cửa sổ thời gian không."""
        for rec in self._suppression_buffer:
            if rec.direction != direction or rec.class_id != class_id:
                continue
            dt_ms = pts_ms - rec.pts_ms
            if dt_ms < 0.0 or dt_ms > self.suppression_window_ms:
                continue
            dist = math.hypot(anchor[0] - rec.anchor[0], anchor[1] - rec.anchor[1])
            if dist <= self.scaled_suppression_radius_px:
                return True
        return False

    def _resolve_class(self, track_id: int, fallback_class_id: int, locked_cls: int | None) -> int:
        if locked_cls is not None:
            return locked_cls
        if self.class_smoother is not None:
            smoothed = self.class_smoother.get_class(track_id)
            if smoothed is not None:
                return smoothed
        return int(fallback_class_id)

    def _lock_track_class(self, track_id: int, fallback_class_id: int) -> int:
        if self.class_smoother is not None and self.class_smoother.get_class(track_id) is not None:
            return self.class_smoother.lock_class(track_id)
        return int(fallback_class_id)

    def _finalize_crossing(
        self,
        track_state: _TrackGateState,
        track_id: int,
        class_id: int,
        confidence: float,
        anchor: Point2D,
        frame_idx: int,
        pts_ms: float,
        direction: str,
        dwell_ms: float,
    ) -> CrossingEvent | None:
        """Hoàn tất 1 lượt qua cổng: áp dụng Spatial-Temporal Suppression và phát sự kiện."""
        track_state.state = "COUNTED"
        final_class_id = self._resolve_class(track_id, class_id, track_state.locked_class_id)

        if self._is_spatially_suppressed(direction, final_class_id, anchor, pts_ms):
            self.suppressed_duplicates += 1
            return None

        class_name = self.id_to_name.get(final_class_id, f"class_{final_class_id}")

        event = CrossingEvent(
            event_id=str(uuid.uuid4()),
            camera_id=self.station_cfg.camera_id,
            line_id=self.line_id,
            track_id=int(track_id),
            class_id=int(final_class_id),
            class_name=class_name,
            direction=direction,
            confidence=float(confidence),
            frame_idx=int(frame_idx),
            pts_ms=float(pts_ms),
            crossed_at_utc=self._pts_to_utc_iso(pts_ms),
            anchor_x=float(anchor[0]),
            anchor_y=float(anchor[1]),
            dwell_ms=float(max(0.0, dwell_ms)),
        )
        self._events.append(event)
        self._suppression_buffer.append(
            _SuppressionRecord(
                direction=direction,
                class_id=int(final_class_id),
                anchor=anchor,
                pts_ms=float(pts_ms),
            )
        )
        self.total_counts[direction] = self.total_counts.get(direction, 0) + 1
        dir_bucket = self.counts_by_direction_and_class.setdefault(direction, {})
        dir_bucket[class_name] = dir_bucket.get(class_name, 0) + 1
        return event

    def update_track(
        self,
        track_id: int,
        class_id: int,
        confidence: float,
        xyxy: np.ndarray | tuple[float, float, float, float] | list[float],
        frame_idx: int,
        pts_ms: float,
    ) -> CrossingEvent | None:
        """Cập nhật máy trạng thái Two-Gate cho một `track_id` tại frame hiện tại."""
        curr_anchor = anchor_bottom_center(xyxy)
        st = self._states.get(track_id)
        if st is None:
            self._states[track_id] = _TrackGateState(
                state="IDLE",
                prev_anchor=curr_anchor,
                last_seen_ms=float(pts_ms),
            )
            return None

        prev_anchor = st.prev_anchor
        st.prev_anchor = curr_anchor
        st.last_seen_ms = float(pts_ms)

        if st.state == "COUNTED":
            return None

        t_entry = segment_intersection_param(
            prev_anchor, curr_anchor, self.entry_line[0], self.entry_line[1]
        )
        t_exit = segment_intersection_param(
            prev_anchor, curr_anchor, self.exit_line[0], self.exit_line[1]
        )

        if st.state == "IDLE":
            # Bảo vệ xe chạy rất nhanh nhảy qua CẢ HAI cổng trong cùng 1 bước frame
            if t_entry is not None and t_exit is not None:
                if t_entry < t_exit:
                    if self.lock_class_at_entry_gate:
                        st.locked_class_id = self._lock_track_class(track_id, class_id)
                    return self._finalize_crossing(
                        st,
                        track_id,
                        class_id,
                        confidence,
                        curr_anchor,
                        frame_idx,
                        pts_ms,
                        direction=self.inbound_direction,
                        dwell_ms=0.0,
                    )
                if self.bidirectional and t_exit < t_entry:
                    if self.lock_class_at_entry_gate:
                        st.locked_class_id = self._lock_track_class(track_id, class_id)
                    return self._finalize_crossing(
                        st,
                        track_id,
                        class_id,
                        confidence,
                        curr_anchor,
                        frame_idx,
                        pts_ms,
                        direction=self.outbound_direction,
                        dwell_ms=0.0,
                    )

            if t_entry is not None:
                st.state = "ENTERED_ENTRY"
                st.entry_pts_ms = float(pts_ms)
                if self.lock_class_at_entry_gate:
                    st.locked_class_id = self._lock_track_class(track_id, class_id)
                return None

            if self.bidirectional and t_exit is not None:
                st.state = "ENTERED_EXIT"
                st.entry_pts_ms = float(pts_ms)
                if self.lock_class_at_entry_gate:
                    st.locked_class_id = self._lock_track_class(track_id, class_id)
                return None

            return None

        if st.state == "ENTERED_ENTRY":
            assert st.entry_pts_ms is not None
            dwell_ms = float(pts_ms) - st.entry_pts_ms
            if dwell_ms > self.max_dwell_ms:
                st.state = "IDLE"
                st.entry_pts_ms = None
                st.locked_class_id = None
                return None

            # Dao động nhiều lần trên Entry Gate (stop-and-go) -> bỏ qua, giữ nguyên ENTERED_ENTRY
            if t_exit is not None:
                return self._finalize_crossing(
                    st,
                    track_id,
                    class_id,
                    confidence,
                    curr_anchor,
                    frame_idx,
                    pts_ms,
                    direction=self.inbound_direction,
                    dwell_ms=dwell_ms,
                )
            return None

        if st.state == "ENTERED_EXIT":
            assert st.entry_pts_ms is not None
            dwell_ms = float(pts_ms) - st.entry_pts_ms
            if dwell_ms > self.max_dwell_ms:
                st.state = "IDLE"
                st.entry_pts_ms = None
                st.locked_class_id = None
                return None

            if t_entry is not None:
                return self._finalize_crossing(
                    st,
                    track_id,
                    class_id,
                    confidence,
                    curr_anchor,
                    frame_idx,
                    pts_ms,
                    direction=self.outbound_direction,
                    dwell_ms=dwell_ms,
                )
            return None

        return None

    def update(
        self,
        detections: sv.Detections,
        frame_idx: int,
        pts_ms: float,
    ) -> list[CrossingEvent]:
        """Cập nhật hàng loạt `sv.Detections` đã có `tracker_id` trong 1 frame."""
        emitted: list[CrossingEvent] = []
        if len(detections) > 0 and detections.tracker_id is not None:
            xyxy_arr = np.asarray(detections.xyxy, dtype=np.float32)
            conf_arr = (
                np.asarray(detections.confidence, dtype=np.float32)
                if detections.confidence is not None
                else np.ones((len(detections),), dtype=np.float32)
            )
            cls_arr = (
                np.asarray(detections.class_id, dtype=np.int64)
                if detections.class_id is not None
                else np.zeros((len(detections),), dtype=np.int64)
            )
            tid_arr = np.asarray(detections.tracker_id, dtype=np.int64)

            for i in range(len(detections)):
                tid = int(tid_arr[i])
                if tid < 0:
                    continue
                ev = self.update_track(
                    track_id=tid,
                    class_id=int(cls_arr[i]),
                    confidence=float(conf_arr[i]),
                    xyxy=xyxy_arr[i],
                    frame_idx=frame_idx,
                    pts_ms=pts_ms,
                )
                if ev is not None:
                    emitted.append(ev)

        if (pts_ms - self._last_prune_ms) >= 5000.0:
            self.prune_stale(pts_ms)
            self._last_prune_ms = float(pts_ms)

        return emitted

    def prune_stale(self, current_pts_ms: float) -> int:
        """Giải phóng state track cũ quá `state_ttl_s` và bản ghi suppression hết hạn."""
        stale_tids = [
            tid
            for tid, st in self._states.items()
            if (current_pts_ms - st.last_seen_ms) > self.state_ttl_ms
        ]
        for tid in stale_tids:
            del self._states[tid]

        self._suppression_buffer = [
            rec
            for rec in self._suppression_buffer
            if 0.0 <= (current_pts_ms - rec.pts_ms) <= self.suppression_window_ms
        ]

        if self.class_smoother is not None:
            self.class_smoother.prune_stale(current_pts_ms)

        return len(stale_tids)


def aggregate_5min_buckets(
    events: list[CrossingEvent],
    bucket_minutes: int = 5,
) -> list[dict[str, Any]]:
    """Gom nhóm sự kiện `CrossingEvent` theo bucket thời gian chuẩn UTC (mặc định 5 phút)."""
    if bucket_minutes <= 0:
        raise ValueError(f"bucket_minutes phải > 0, nhận được: {bucket_minutes}")

    counts: dict[tuple[str, str, str, str, str], int] = {}
    for ev in events:
        dt = datetime.fromisoformat(ev.crossed_at_utc).astimezone(UTC)
        floored_minute = (dt.minute // bucket_minutes) * bucket_minutes
        bucket_dt = dt.replace(minute=floored_minute, second=0, microsecond=0)
        key = (
            bucket_dt.isoformat(),
            ev.camera_id,
            ev.line_id,
            ev.direction,
            ev.class_name,
        )
        counts[key] = counts.get(key, 0) + 1

    rows = [
        {
            "bucket_start_utc": key[0],
            "camera_id": key[1],
            "line_id": key[2],
            "direction": key[3],
            "class_name": key[4],
            "count": count,
        }
        for key, count in sorted(counts.items())
    ]
    return rows
