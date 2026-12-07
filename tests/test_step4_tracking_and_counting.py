"""Bộ kiểm thử toàn diện cho Step 4: Unified Detector, Tracking & Two-Gate Counting."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import supervision as sv

from vn_traffic.config import load_all_configs
from vn_traffic.detectors import (
    BaseDetector,
    RFDETRDetector,
    empty_detections,
    map_coco_detections_to_vn6,
)
from vn_traffic.tracking import (
    CausalClassSmoother,
    CrossingEvent,
    StationCountingPipeline,
    TwoGateCounter,
    aggregate_5min_buckets,
    anchor_bottom_center,
    merge_container_trailer_detections,
    scale_line_to_frame,
    scale_radius_to_frame,
    segment_intersection_param,
    segments_intersect,
    signed_side,
)


@pytest.fixture(scope="module")
def cfgs():
    return load_all_configs()


def _box_from_anchor(cx: float, y2: float, w: float = 60.0, h: float = 40.0) -> np.ndarray:
    return np.array([cx - w / 2.0, y2 - h, cx + w / 2.0, y2], dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Detector COCO -> VN-6 Mapping
# ---------------------------------------------------------------------------
def test_map_coco_detections_to_vn6_and_empty(cfgs) -> None:
    taxonomy = cfgs.taxonomy
    coco_names = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
        9: "traffic light",
    }

    assert len(map_coco_detections_to_vn6(empty_detections(), coco_names, taxonomy)) == 0

    dets = sv.Detections(
        xyxy=np.array(
            [
                [10, 10, 30, 60],    # person -> drop
                [40, 40, 80, 90],    # motorcycle -> 0
                [100, 100, 180, 160],  # car -> 2
                [200, 100, 320, 220],  # truck -> 4
                [400, 20, 430, 80],    # traffic light -> drop
                [500, 100, 650, 260],  # bus -> 3
                [700, 120, 740, 180],  # bicycle -> 1
            ],
            dtype=np.float32,
        ),
        confidence=np.array([0.9, 0.85, 0.92, 0.88, 0.7, 0.95, 0.65], dtype=np.float32),
        class_id=np.array([0, 3, 2, 7, 9, 5, 1], dtype=np.int64),
    )

    mapped = map_coco_detections_to_vn6(dets, coco_names, taxonomy)
    assert len(mapped) == 5
    assert mapped.class_id.tolist() == [0, 2, 4, 3, 1]
    assert mapped.xyxy.dtype == np.float32
    assert mapped.confidence.dtype == np.float32


def test_rfdetr_sparse_coco_id_mapping(cfgs, monkeypatch: pytest.MonkeyPatch) -> None:
    import rfdetr
    from rfdetr.utilities.class_names import COCO_CLASS_NAMES

    class _FakeRFDETRNano:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.class_names = list(COCO_CLASS_NAMES)
            self.model_config = SimpleNamespace(num_classes=90, num_keypoints_per_class=[])
            self.model = SimpleNamespace(args=SimpleNamespace(num_classes=90, num_keypoints_per_class=[]))

        def predict(self, image, threshold: float = 0.25) -> sv.Detections:
            # Sparse 1-indexed COCO IDs: 1=person, 3=car, 4=motorcycle, 6=bus, 8=truck
            return sv.Detections(
                xyxy=np.array(
                    [
                        [10, 10, 30, 50],
                        [40, 40, 100, 90],
                        [120, 40, 160, 90],
                        [200, 40, 320, 180],
                        [340, 40, 480, 180],
                    ],
                    dtype=np.float32,
                ),
                confidence=np.array([0.9, 0.85, 0.88, 0.91, 0.87], dtype=np.float32),
                class_id=np.array([1, 3, 4, 6, 8], dtype=np.int64),
            )

    monkeypatch.setattr(rfdetr, "RFDETRNano", _FakeRFDETRNano)
    det = RFDETRDetector(variant="nano", device="cpu", coco_to_vn6=True, taxonomy=cfgs.taxonomy)
    out = det.predict(np.zeros((100, 100, 3), dtype=np.uint8), conf_threshold=0.25)

    # 1(person) dropped; 3->car(2), 4->motorbike(0), 6->bus(3), 8->truck(4)
    assert len(out) == 4
    assert out.class_id.tolist() == [2, 0, 3, 4]


# ---------------------------------------------------------------------------
# 2. Geometry Primitives & Resolution Scaling
# ---------------------------------------------------------------------------
def test_geometry_intersections_and_scaling() -> None:
    line = ((0.0, 100.0), (200.0, 100.0))
    assert signed_side((100.0, 150.0), line) > 0
    assert signed_side((100.0, 50.0), line) < 0
    assert signed_side((100.0, 100.0), line) == 0.0

    # Horizontal / vertical / oblique / collinear overlap
    assert segments_intersect((50.0, 80.0), (50.0, 120.0), line[0], line[1])
    assert segments_intersect((50.0, 100.0), (150.0, 100.0), line[0], line[1])
    assert not segments_intersect((50.0, 10.0), (50.0, 90.0), line[0], line[1])
    assert not segments_intersect((250.0, 100.0), (300.0, 100.0), line[0], line[1])

    t = segment_intersection_param((50.0, 80.0), (50.0, 160.0), line[0], line[1])
    assert t is not None and math.isclose(t, 0.25, rel_tol=1e-6)

    # Stationary point inside a diagonal gate's AABB must NOT trigger an intersection
    diag = ((0.0, 0.0), (200.0, 200.0))
    assert segment_intersection_param((100.0, 150.0), (100.0, 150.0), diag[0], diag[1]) is None
    assert segment_intersection_param((100.0, 100.0), (100.0, 100.0), diag[0], diag[1]) is None
    assert not segments_intersect((100.0, 150.0), (100.0, 150.0), diag[0], diag[1])

    assert anchor_bottom_center([10.0, 20.0, 50.0, 80.0]) == (30.0, 80.0)

    scaled = scale_line_to_frame(((220, 420), (1060, 420)), (1280, 720), (3840, 2160))
    assert scaled == ((660.0, 1260.0), (3180.0, 1260.0))

    r_4k = scale_radius_to_frame(48.0, (1280, 720), (3840, 2160))
    assert math.isclose(r_4k, 144.0, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 3. Container-Trailer Merge Rule (DSU)
# ---------------------------------------------------------------------------
def test_container_trailer_merge_dsu_and_separation() -> None:
    empty_merged, empty_cnt = merge_container_trailer_detections(empty_detections())
    assert len(empty_merged) == 0 and empty_cnt == 0

    # 3 mảnh của 1 xe đầu kéo: tractor(4) + trailer_front(5) + trailer_rear(5) chồng lấn thực sự
    # Cộng 2 xe tải rời(4, 4) đi ở làn khác không được phép gộp
    dets = sv.Detections(
        xyxy=np.array(
            [
                [100, 100, 180, 200],  # tractor (4) - near-touching gap=4px
                [184, 102, 340, 205],  # trailer front (5)
                [260, 100, 440, 208],  # trailer rear (5) - real overlap (containment ~0.51 >= 0.35)
                [600, 100, 680, 200],  # normal truck A (4)
                [682, 100, 760, 200],  # normal truck B (4) - NOT merged because neither is 5
                [100, 400, 220, 490],  # distant container (5) - NOT merged
            ],
            dtype=np.float32,
        ),
        confidence=np.array([0.75, 0.88, 0.91, 0.80, 0.82, 0.90], dtype=np.float32),
        class_id=np.array([4, 5, 5, 4, 4, 5], dtype=np.int64),
    )

    merged, merge_count = merge_container_trailer_detections(dets)
    assert merge_count == 2
    assert len(merged) == 4  # 1 merged container + 2 trucks + 1 distant container

    # Tìm box hợp nhất lớn nhất
    widths = merged.xyxy[:, 2] - merged.xyxy[:, 0]
    idx_big = int(np.argmax(widths))
    assert merged.xyxy[idx_big].tolist() == [100.0, 100.0, 440.0, 208.0]
    assert int(merged.class_id[idx_big]) == 5
    assert math.isclose(float(merged.confidence[idx_big]), 0.91, rel_tol=1e-6)


def test_container_merge_non_transitive_lane_adjacent_trucks() -> None:
    # 1 container(5) + 1 cabin truck(4) chạm phía trước + 1 truck(4) ở làn bên cạnh sát nhau
    dets = sv.Detections(
        xyxy=np.array(
            [
                [100, 100, 180, 180],  # tractor cabin (4), sát rơ-moóc
                [183, 100, 340, 182],  # trailer (5)
                [100, 184, 210, 260],  # lane-adjacent truck (4), cách cabin theo Y nhưng không phải cụm nối của trailer
                [100, 263, 210, 340],  # second lane-adjacent truck (4)
            ],
            dtype=np.float32,
        ),
        confidence=np.array([0.85, 0.92, 0.88, 0.84], dtype=np.float32),
        class_id=np.array([4, 5, 4, 4], dtype=np.int64),
    )

    merged, merge_count = merge_container_trailer_detections(dets)
    # Chỉ gộp tractor đầu tiên + trailer (1 merge), 2 truck làn bên giữ nguyên riêng lẻ
    assert merge_count == 1
    assert len(merged) == 3
    assert sorted(merged.class_id.tolist()) == [4, 4, 5]
    assert isinstance(merged.data, dict)

    # Nhất quán schema khi merge_count == 0
    no_merge_dets = sv.Detections(
        xyxy=np.array([[10, 10, 60, 60], [200, 200, 300, 280]], dtype=np.float32),
        confidence=np.array([0.9, 0.85], dtype=np.float32),
        class_id=np.array([4, 2], dtype=np.int64),
    )
    unchanged, zero_cnt = merge_container_trailer_detections(no_merge_dets)
    assert zero_cnt == 0
    assert unchanged.data == merged.data
    assert unchanged.tracker_id is None and merged.tracker_id is None


# ---------------------------------------------------------------------------
# 4. Causal Online Class Smoothing
# ---------------------------------------------------------------------------
def test_causal_class_smoother_causal_lock_and_ttl() -> None:
    smoother = CausalClassSmoother(window_frames=5, ttl_s=10.0)

    # 3 frame đầu ổn định là truck(4), frame 4 bất ngờ nhiễu sang car(2) conf thấp
    assert smoother.update(1, 4, 0.90, 8000.0, pts_ms=100.0) == 4
    assert smoother.update(1, 4, 0.88, 8200.0, pts_ms=200.0) == 4
    assert smoother.update(1, 2, 0.55, 7900.0, pts_ms=300.0) == 4

    # Khóa nhãn tại Entry Gate -> về sau có nhiễu cũng không đổi nhãn
    assert smoother.lock_class(1) == 4
    assert smoother.is_locked(1)
    assert smoother.update(1, 2, 0.99, 9000.0, pts_ms=400.0) == 4

    # Track 2 test tie-break deterministic theo confidence gần nhất
    smoother.update(2, 0, 0.70, 1000.0, pts_ms=100.0)
    assert smoother.update(2, 1, 0.85, 1000.0, pts_ms=200.0) == 1

    # Dọn rác TTL > 10s
    pruned = smoother.prune_stale(current_pts_ms=11000.0)
    assert pruned == 2
    assert smoother.active_track_count == 0


# ---------------------------------------------------------------------------
# 5. Two-Gate Counter: Jitter, Fast Jump, Bidirectional, Suppression, Buckets
# ---------------------------------------------------------------------------
def test_two_gate_stop_and_go_10x_jitter_and_terminal_state(cfgs) -> None:
    counter = TwoGateCounter(
        station_cfg=cfgs.station,
        taxonomy=cfgs.taxonomy,
        stream_start_utc=datetime(2026, 12, 7, 6, 0, 0, tzinfo=UTC),
    )

    # Xe đi tới, dao động 10 lần qua Entry Gate (y=420) rồi mới đi qua Exit Gate (y=560)
    ys = [390.0] + [430.0, 410.0] * 10 + [480.0, 580.0, 540.0, 580.0]
    events: list[CrossingEvent] = []
    for f_idx, y in enumerate(ys):
        ev = counter.update_track(
            track_id=101,
            class_id=2,
            confidence=0.92,
            xyxy=_box_from_anchor(500.0, y),
            frame_idx=f_idx,
            pts_ms=f_idx * 40.0,
        )
        if ev is not None:
            events.append(ev)

    assert len(events) == 1
    assert events[0].direction == cfgs.station.virtual_loop.direction_name
    assert events[0].class_name == "car"
    assert counter.total_counts[cfgs.station.virtual_loop.direction_name] == 1


def test_two_gate_fast_single_frame_jump_and_bidirectional(cfgs) -> None:
    counter = TwoGateCounter(station_cfg=cfgs.station, taxonomy=cfgs.taxonomy)

    # Xe lao rất nhanh vượt qua CẢ Entry(420) lẫn Exit(560) trong 1 frame (y: 350 -> 620)
    assert counter.update_track(1, 2, 0.9, _box_from_anchor(400.0, 350.0), 0, 0.0) is None
    ev_in = counter.update_track(1, 2, 0.9, _box_from_anchor(400.0, 620.0), 1, 40.0)
    assert ev_in is not None
    assert ev_in.direction == cfgs.station.virtual_loop.direction_name
    assert ev_in.dwell_ms == 0.0

    # Xe chiều ngược lại lao cực nhanh (y: 620 -> 350) -> outbound
    assert counter.update_track(2, 3, 0.95, _box_from_anchor(800.0, 620.0), 0, 0.0) is None
    ev_out = counter.update_track(2, 3, 0.95, _box_from_anchor(800.0, 350.0), 1, 40.0)
    assert ev_out is not None
    assert ev_out.direction == cfgs.station.counting.outbound_direction_name
    assert ev_out.class_name == "bus"


def test_two_gate_spatial_temporal_suppression_and_dwell_timeout(cfgs) -> None:
    counter = TwoGateCounter(station_cfg=cfgs.station, taxonomy=cfgs.taxonomy)

    # Xe #10 hoàn thành inbound tại (500, 580) ở t=1000ms
    counter.update_track(10, 0, 0.9, _box_from_anchor(500.0, 400.0), 0, 500.0)
    counter.update_track(10, 0, 0.9, _box_from_anchor(500.0, 440.0), 1, 700.0)
    ev1 = counter.update_track(10, 0, 0.9, _box_from_anchor(500.0, 580.0), 2, 1000.0)
    assert ev1 is not None

    # Xe #11 (cùng lớp motorbike=0, ID switch tại cùng vị trí x=510, trong bán kính 48px và cửa sổ 1.2s) -> bị triệt tiêu!
    counter.update_track(11, 0, 0.85, _box_from_anchor(510.0, 400.0), 3, 1100.0)
    counter.update_track(11, 0, 0.85, _box_from_anchor(510.0, 440.0), 4, 1200.0)
    ev2 = counter.update_track(11, 0, 0.85, _box_from_anchor(510.0, 580.0), 5, 1400.0)
    assert ev2 is None
    assert counter.suppressed_duplicates == 1

    # Xe #14 (khác lớp: car=2 đi ngay sát sau motorbike #10 tại cùng x=505 trong 0.5s) -> KHÔNG bị triệt tiêu!
    counter.update_track(14, 2, 0.91, _box_from_anchor(505.0, 400.0), 3, 1150.0)
    counter.update_track(14, 2, 0.91, _box_from_anchor(505.0, 440.0), 4, 1300.0)
    ev_diff_cls = counter.update_track(14, 2, 0.91, _box_from_anchor(505.0, 580.0), 5, 1500.0)
    assert ev_diff_cls is not None
    assert ev_diff_cls.class_name == "car"

    # Xe #12 ở làn bên cạnh (x=800, cách 300px >> 48px) trong cùng cửa sổ -> KHÔNG bị triệt tiêu!
    counter.update_track(12, 2, 0.9, _box_from_anchor(800.0, 400.0), 3, 1100.0)
    counter.update_track(12, 2, 0.9, _box_from_anchor(800.0, 440.0), 4, 1200.0)
    ev3 = counter.update_track(12, 2, 0.9, _box_from_anchor(800.0, 580.0), 5, 1400.0)
    assert ev3 is not None
    assert counter.total_counts[cfgs.station.virtual_loop.direction_name] == 3

    # Xe #13 chờ quá max_dwell_s (60s) rồi mới qua Exit Gate -> reset về IDLE, không đếm nhầm
    counter.update_track(13, 2, 0.9, _box_from_anchor(300.0, 400.0), 6, 2000.0)
    counter.update_track(13, 2, 0.9, _box_from_anchor(300.0, 440.0), 7, 2500.0)
    ev4 = counter.update_track(13, 2, 0.9, _box_from_anchor(300.0, 580.0), 8, 70000.0)
    assert ev4 is None


def test_5min_utc_bucketing(cfgs) -> None:
    base = datetime(2026, 12, 7, 6, 4, 50, tzinfo=UTC)
    counter = TwoGateCounter(station_cfg=cfgs.station, taxonomy=cfgs.taxonomy, stream_start_utc=base)

    # Xe 1 tại 06:04:55 -> bucket 06:00:00
    counter.update_track(1, 2, 0.9, _box_from_anchor(400.0, 400.0), 0, 0.0)
    counter.update_track(1, 2, 0.9, _box_from_anchor(400.0, 440.0), 1, 2000.0)
    counter.update_track(1, 2, 0.9, _box_from_anchor(400.0, 580.0), 2, 5000.0)

    # Xe 2 tại 06:05:10 -> bucket 06:05:00
    counter.update_track(2, 2, 0.9, _box_from_anchor(700.0, 400.0), 3, 15000.0)
    counter.update_track(2, 2, 0.9, _box_from_anchor(700.0, 440.0), 4, 17000.0)
    counter.update_track(2, 2, 0.9, _box_from_anchor(700.0, 580.0), 5, 20000.0)

    buckets = aggregate_5min_buckets(counter.events, bucket_minutes=5)
    assert len(buckets) == 2
    assert buckets[0]["bucket_start_utc"] == "2026-12-07T06:00:00+00:00"
    assert buckets[1]["bucket_start_utc"] == "2026-12-07T06:05:00+00:00"
    assert buckets[0]["count"] == 1 and buckets[1]["count"] == 1


# ---------------------------------------------------------------------------
# 6. End-to-End StationCountingPipeline + ByteTrackTracker on Synthetic Video
# ---------------------------------------------------------------------------
class _ScriptedDetector(BaseDetector):
    """Detector giả lập có thứ tự frame để kiểm thử ByteTrackTracker + Pipeline đầu-cuối."""

    def __init__(self, taxonomy) -> None:
        self.model_key = "mock_scripted"
        self.class_names = dict(taxonomy.id_to_name)
        self._call_idx = 0

    def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
        idx = self._call_idx
        self._call_idx += 1
        # Tạo 1 ô tô đi thẳng từ y=350 -> y=620 trong 12 frame
        y2 = 350.0 + idx * 25.0
        box = _box_from_anchor(640.0, y2, w=90.0, h=60.0)
        return sv.Detections(
            xyxy=box.reshape(1, 4),
            confidence=np.array([0.92], dtype=np.float32),
            class_id=np.array([2], dtype=np.int64),
        )


def test_station_counting_pipeline_end_to_end(cfgs, tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic_lane.mp4"
    out_video = tmp_path / "out_demo.mp4"
    kf_dir = tmp_path / "keyframes"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (1280, 720))
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(12):
        writer.write(blank)
    writer.release()

    detector = _ScriptedDetector(cfgs.taxonomy)
    pipeline = StationCountingPipeline(
        detector=detector,
        station_cfg=cfgs.station,
        taxonomy=cfgs.taxonomy,
    )
    report = pipeline.run_on_video(
        video_path=video_path,
        output_video_path=out_video,
        save_keyframes_dir=kf_dir,
        show_progress=False,
    )

    assert report["total_frames_processed"] == 12
    assert report["avg_detector_fps"] > 0.0
    assert report["avg_e2e_fps"] > 0.0
    assert report["total_counts"][cfgs.station.virtual_loop.direction_name] == 1
    assert len(report["events"]) == 1
    assert report["events"][0]["class_name"] == "car"
    assert out_video.is_file() and out_video.stat().st_size > 0
    assert len(report["keyframes"]) >= 1
