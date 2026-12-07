"""Bộ làm mượt nhãn nhân quả trực tuyến (`CausalClassSmoother`).

Tránh hiện tượng nhấp nháy nhãn (label flickering, ví dụ `car <-> truck`) trên từng
frame bằng cách bỏ phiếu có trọng số trên cửa sổ trượt `W` frame quá khứ/hiện tại
(`<= pts_ms`, tuyệt đối KHÔNG nhìn tương lai) và khóa nhãn khi xe chạm Entry Gate.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class _ClassObservation:
    class_id: int
    confidence: float
    area_px: float
    pts_ms: float


@dataclass(slots=True)
class _TrackClassState:
    history: deque[_ClassObservation]
    last_seen_ms: float
    last_voted_class_id: int
    locked_class_id: int | None = None
    extra_metadata: dict[str, int] = field(default_factory=dict)


class CausalClassSmoother:
    """Bộ làm mượt phân loại phương tiện thuần nhân quả (Strictly Causal Online Smoother)."""

    def __init__(self, window_frames: int = 8, ttl_s: float = 90.0) -> None:
        if window_frames <= 0:
            raise ValueError(f"window_frames phải > 0, nhận được: {window_frames}")
        if ttl_s <= 0:
            raise ValueError(f"ttl_s phải > 0, nhận được: {ttl_s}")
        self.window_frames = window_frames
        self.ttl_ms = ttl_s * 1000.0
        self._tracks: dict[int, _TrackClassState] = {}

    def _compute_causal_vote(self, history: deque[_ClassObservation], pts_ms: float) -> int:
        """Tính lớp thắng phiếu chỉ từ các quan sát có thời gian `<= pts_ms`."""
        scores: dict[int, float] = {}
        latest_conf: dict[int, float] = {}
        latest_pts: dict[int, float] = {}

        for obs in history:
            if obs.pts_ms > pts_ms:
                continue
            weight = max(obs.confidence, 0.0) * (1.0 + 0.1 * math.log1p(max(obs.area_px, 0.0)))
            scores[obs.class_id] = scores.get(obs.class_id, 0.0) + weight
            prev_pts = latest_pts.get(obs.class_id, -float("inf"))
            if obs.pts_ms >= prev_pts:
                latest_pts[obs.class_id] = obs.pts_ms
                latest_conf[obs.class_id] = obs.confidence

        if not scores:
            return history[-1].class_id

        # Chọn lớp có tổng trọng số cao nhất; nếu hòa, ưu tiên confidence gần nhất cao nhất rồi ID nhỏ nhất
        best_cls = max(
            scores.keys(),
            key=lambda cls_id: (
                round(scores[cls_id], 9),
                round(latest_conf.get(cls_id, 0.0), 9),
                latest_pts.get(cls_id, -float("inf")),
                -cls_id,
            ),
        )
        return int(best_cls)

    def update(
        self,
        track_id: int,
        class_id: int,
        confidence: float,
        area_px: float,
        pts_ms: float,
    ) -> int:
        """Cập nhật quan sát mới cho `track_id` và trả về `class_id` đã làm mượt (hoặc đã khóa)."""
        obs = _ClassObservation(
            class_id=int(class_id),
            confidence=float(confidence),
            area_px=float(area_px),
            pts_ms=float(pts_ms),
        )
        state = self._tracks.get(track_id)
        if state is None:
            history: deque[_ClassObservation] = deque(maxlen=self.window_frames)
            history.append(obs)
            voted = self._compute_causal_vote(history, pts_ms)
            self._tracks[track_id] = _TrackClassState(
                history=history,
                last_seen_ms=float(pts_ms),
                last_voted_class_id=voted,
            )
            return voted

        state.history.append(obs)
        state.last_seen_ms = max(state.last_seen_ms, float(pts_ms))

        if state.locked_class_id is not None:
            return state.locked_class_id

        voted = self._compute_causal_vote(state.history, pts_ms)
        state.last_voted_class_id = voted
        return voted

    def lock_class(self, track_id: int) -> int:
        """Khóa cứng nhãn đã bỏ phiếu nhân quả hiện tại cho `track_id` (ví dụ khi qua Entry Gate)."""
        state = self._tracks.get(track_id)
        if state is None:
            raise KeyError(f"Không tìm thấy track_id={track_id} trong CausalClassSmoother.")
        if state.locked_class_id is None:
            state.locked_class_id = state.last_voted_class_id
        return state.locked_class_id

    def get_class(self, track_id: int) -> int | None:
        """Trả về nhãn hiện tại (đã khóa nếu có, ngược lại là nhãn vote gần nhất)."""
        state = self._tracks.get(track_id)
        if state is None:
            return None
        return state.locked_class_id if state.locked_class_id is not None else state.last_voted_class_id

    def is_locked(self, track_id: int) -> bool:
        """Kiểm tra `track_id` đã bị khóa nhãn chưa."""
        state = self._tracks.get(track_id)
        return state is not None and state.locked_class_id is not None

    def prune_stale(self, current_pts_ms: float) -> int:
        """Dọn dẹp các `track_id` đã vắng mặt quá `ttl_s` giây để tránh rò rỉ bộ nhớ 24/7."""
        stale_ids = [
            tid
            for tid, state in self._tracks.items()
            if (current_pts_ms - state.last_seen_ms) > self.ttl_ms
        ]
        for tid in stale_ids:
            del self._tracks[tid]
        return len(stale_ids)

    @property
    def active_track_count(self) -> int:
        """Số lượng track đang lưu trong bộ nhớ smoother."""
        return len(self._tracks)
