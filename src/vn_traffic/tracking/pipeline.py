"""Pipeline đếm xe hoàn chỉnh dùng chung cho Offline Prototype (Step 4-6) và FastAPI Worker (Step 7).

Kết nối trọn vẹn chuỗi xử lý chuẩn VN-6:
`BaseDetector` -> `merge_container_trailer_detections` -> `trackers.ByteTrackTracker`
-> `CausalClassSmoother` -> `TwoGateCounter` -> HUD Annotator & 5-min UTC Bucketing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from tqdm.auto import tqdm
from trackers import ByteTrackTracker

from vn_traffic.config import StationConfig, TaxonomyConfig
from vn_traffic.detectors.base import BaseDetector, empty_detections
from vn_traffic.privacy import anonymize_vehicle_regions, is_privacy_blur_enabled
from vn_traffic.tracking.class_smoother import CausalClassSmoother
from vn_traffic.tracking.container_merge import merge_container_trailer_detections
from vn_traffic.tracking.two_gate_counter import (
    CrossingEvent,
    TwoGateCounter,
    aggregate_5min_buckets,
)


@dataclass(slots=True)
class FrameResult:
    """Kết quả xử lý chi tiết cho 1 frame từ `StationCountingPipeline.process_frame`."""

    frame_idx: int
    pts_ms: float
    detections: sv.Detections
    events: list[CrossingEvent]
    container_merges: int
    detector_ms: float = 0.0
    annotated_frame: np.ndarray | None = None


class StationCountingPipeline:
    """Pipeline đếm xe theo trạm/camera chuẩn VN-6 (Zero Training-Serving Skew)."""

    def __init__(
        self,
        detector: BaseDetector,
        station_cfg: StationConfig,
        taxonomy: TaxonomyConfig,
        frame_wh: tuple[int, int] | None = None,
        stream_start_utc: datetime | None = None,
        line_id: str = "virtual_loop_01",
        privacy_blur: bool | None = None,
    ) -> None:
        self.detector = detector
        self.station_cfg = station_cfg
        self.taxonomy = taxonomy
        self.id_to_name = taxonomy.id_to_name
        self.stream_start_utc = stream_start_utc
        self.line_id = line_id
        self.privacy_blur: bool = is_privacy_blur_enabled(privacy_blur)

        self.tracker = ByteTrackTracker(**station_cfg.tracker.to_bytetrack_kwargs())
        self.class_smoother = CausalClassSmoother(
            window_frames=station_cfg.counting.causal_vote_window_frames,
            ttl_s=station_cfg.counting.state_ttl_s,
        )
        self.counter: TwoGateCounter | None = (
            self._build_counter(frame_wh) if frame_wh is not None else None
        )
        self.total_container_merges: int = 0

        self._annotator_scale: int | None = None
        self._box_annotator: sv.BoxAnnotator | None = None
        self._label_annotator: sv.LabelAnnotator | None = None
        self._trace_annotator: sv.TraceAnnotator | None = None
        if frame_wh is not None:
            self._ensure_annotators(frame_wh[1])

    def _ensure_annotators(self, frame_height: int) -> None:
        """Khởi tạo bộ vẽ supervision co giãn theo chiều cao khung hình (`720p -> 1x`, `4K -> 3x`)."""
        scale = max(1, round(frame_height / 720.0))
        if self._annotator_scale == scale and self._box_annotator is not None:
            return
        self._annotator_scale = scale
        self._box_annotator = sv.BoxAnnotator(thickness=scale)
        self._label_annotator = sv.LabelAnnotator(
            text_scale=round(0.55 * scale, 2),
            text_thickness=max(1, scale),
            text_padding=max(4, 3 * scale),
        )
        self._trace_annotator = sv.TraceAnnotator(
            position=sv.Position.BOTTOM_CENTER,
            trace_length=30,
            thickness=scale,
        )

    def _build_counter(self, frame_wh: tuple[int, int]) -> TwoGateCounter:
        return TwoGateCounter(
            station_cfg=self.station_cfg,
            taxonomy=self.taxonomy,
            frame_wh=frame_wh,
            stream_start_utc=self.stream_start_utc,
            line_id=self.line_id,
            class_smoother=self.class_smoother,
        )

    def _ensure_counter(self, frame_bgr: np.ndarray) -> TwoGateCounter:
        h, w = frame_bgr.shape[:2]
        if self.counter is None:
            self.counter = self._build_counter((w, h))
        return self.counter

    def _apply_causal_smoothing(self, detections: sv.Detections, pts_ms: float) -> sv.Detections:
        """Làm mượt nhãn nhân quả cho các track đã kích hoạt (`tracker_id >= 0`)."""
        if len(detections) == 0 or detections.tracker_id is None:
            return detections

        xyxy = np.asarray(detections.xyxy, dtype=np.float32)
        conf = (
            np.asarray(detections.confidence, dtype=np.float32)
            if detections.confidence is not None
            else np.ones((len(detections),), dtype=np.float32)
        )
        cls_ids = (
            np.asarray(detections.class_id, dtype=np.int64).copy()
            if detections.class_id is not None
            else np.zeros((len(detections),), dtype=np.int64)
        )
        tids = np.asarray(detections.tracker_id, dtype=np.int64)

        for i in range(len(detections)):
            tid = int(tids[i])
            if tid < 0:
                continue
            w = max(0.0, float(xyxy[i, 2] - xyxy[i, 0]))
            h = max(0.0, float(xyxy[i, 3] - xyxy[i, 1]))
            smoothed_cls = self.class_smoother.update(
                track_id=tid,
                class_id=int(cls_ids[i]),
                confidence=float(conf[i]),
                area_px=w * h,
                pts_ms=pts_ms,
            )
            cls_ids[i] = smoothed_cls

        detections.class_id = cls_ids
        return detections

    def _draw_annotations(
        self,
        frame_bgr: np.ndarray,
        tracked_det: sv.Detections,
        counter: TwoGateCounter,
        live_fps: float | None = None,
    ) -> np.ndarray:
        """Vẽ bounding box, nhãn `#ID class conf`, quỹ đạo, Two-Gate Loop và bảng HUD."""
        canvas = frame_bgr.copy()
        if self.privacy_blur:
            boxes = tracked_det.xyxy if len(tracked_det) > 0 else None
            cls_ids = tracked_det.class_id if len(tracked_det) > 0 else None
            canvas = anonymize_vehicle_regions(
                canvas,
                bboxes_xyxy=boxes,
                class_ids=cls_ids,
            )
        h, w = canvas.shape[:2]
        scale_thick = max(2, int(round(w / 640.0)))
        font_scale = max(0.55, round(w / 1800.0, 2))

        # 1. Vùng bán trong suốt giữa Entry Gate và Exit Gate
        p_e1, p_e2 = counter.entry_line
        p_x1, p_x2 = counter.exit_line
        loop_poly = np.array(
            [
                [int(round(p_e1[0])), int(round(p_e1[1]))],
                [int(round(p_e2[0])), int(round(p_e2[1]))],
                [int(round(p_x2[0])), int(round(p_x2[1]))],
                [int(round(p_x1[0])), int(round(p_x1[1]))],
            ],
            dtype=np.int32,
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [loop_poly], color=(60, 180, 120))
        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0.0, dst=canvas)

        # Vẽ vạch Entry Gate (xanh lá) & Exit Gate (cam) + mũi tên hướng inbound
        pt_e1 = (int(round(p_e1[0])), int(round(p_e1[1])))
        pt_e2 = (int(round(p_e2[0])), int(round(p_e2[1])))
        pt_x1 = (int(round(p_x1[0])), int(round(p_x1[1])))
        pt_x2 = (int(round(p_x2[0])), int(round(p_x2[1])))

        cv2.line(canvas, pt_e1, pt_e2, (40, 220, 70), thickness=scale_thick)
        cv2.line(canvas, pt_x1, pt_x2, (0, 145, 255), thickness=scale_thick)

        mid_entry = ((pt_e1[0] + pt_e2[0]) // 2, (pt_e1[1] + pt_e2[1]) // 2)
        mid_exit = ((pt_x1[0] + pt_x2[0]) // 2, (pt_x1[1] + pt_x2[1]) // 2)
        cv2.arrowedLine(
            canvas,
            mid_entry,
            mid_exit,
            (255, 255, 0),
            thickness=max(2, scale_thick - 1),
            tipLength=0.18,
        )
        cv2.putText(
            canvas,
            "ENTRY GATE",
            (pt_e1[0] + 10, max(30, pt_e1[1] - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (40, 220, 70),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "EXIT GATE",
            (pt_x1[0] + 10, min(h - 15, pt_x1[1] + int(28 * font_scale))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 145, 255),
            2,
            cv2.LINE_AA,
        )

        # 2. Vẽ quỹ đạo, bounding box & label chỉ cho track hợp lệ (tracker_id >= 0)
        self._ensure_annotators(h)
        assert self._trace_annotator is not None
        assert self._box_annotator is not None
        assert self._label_annotator is not None

        if len(tracked_det) > 0 and tracked_det.tracker_id is not None:
            valid_mask = np.asarray(tracked_det.tracker_id, dtype=np.int64) >= 0
            valid_det = tracked_det[valid_mask] if np.any(valid_mask) else empty_detections()
        else:
            valid_det = empty_detections()

        if len(valid_det) > 0:
            canvas = self._trace_annotator.annotate(scene=canvas, detections=valid_det)
            canvas = self._box_annotator.annotate(scene=canvas, detections=valid_det)
            labels = []
            for tid, cls_id, conf in zip(
                valid_det.tracker_id.tolist(),
                valid_det.class_id.tolist(),
                valid_det.confidence.tolist(),
                strict=False,
            ):
                cls_name = self.id_to_name.get(int(cls_id), str(cls_id))
                labels.append(f"#{int(tid)} {cls_name} {conf:.2f}")
            canvas = self._label_annotator.annotate(
                scene=canvas,
                detections=valid_det,
                labels=labels,
            )

        # 3. Bảng HUD góc trên-trái (Inbound / Outbound / theo lớp / FPS)
        inbound = counter.inbound_direction
        outbound = counter.outbound_direction
        hud_lines = [
            f"Station: {self.station_cfg.station_id} | Model: {self.detector.model_key}",
            f"Inbound ({inbound}): {counter.total_counts.get(inbound, 0)}",
        ]
        if counter.bidirectional:
            hud_lines.append(f"Outbound ({outbound}): {counter.total_counts.get(outbound, 0)}")

        # Gộp tổng theo từng lớp VN-6 trên các hướng
        per_class_totals: dict[str, int] = {name: 0 for name in self.id_to_name.values()}
        for dir_counts in counter.counts_by_direction_and_class.values():
            for cls_name, val in dir_counts.items():
                per_class_totals[cls_name] = per_class_totals.get(cls_name, 0) + val

        class_summary = " | ".join(
            f"{k}:{v}" for k, v in per_class_totals.items() if v > 0
        ) or "waiting..."
        hud_lines.append(f"Classes: {class_summary}")
        hud_lines.append(
            f"SuppressedDup: {counter.suppressed_duplicates} | ContainerMerges: {self.total_container_merges}"
            + (f" | FPS: {live_fps:.1f}" if live_fps is not None else "")
        )

        hud_font_scale = max(0.50, round(w / 2200.0, 2))
        line_h = int(28 * (hud_font_scale / 0.55))
        panel_w = min(w - 24, max(440, int(w * 0.42)))
        panel_h = 18 + line_h * len(hud_lines)

        hud_overlay = canvas.copy()
        cv2.rectangle(hud_overlay, (12, 12), (12 + panel_w, 12 + panel_h), (18, 22, 28), -1)
        cv2.addWeighted(hud_overlay, 0.72, canvas, 0.28, 0.0, dst=canvas)
        cv2.rectangle(canvas, (12, 12), (12 + panel_w, 12 + panel_h), (90, 210, 140), 1)

        for idx, text in enumerate(hud_lines):
            y_pos = 14 + (idx + 1) * line_h - 6
            cv2.putText(
                canvas,
                text,
                (22, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                hud_font_scale,
                (240, 245, 250) if idx != 1 else (90, 245, 130),
                1 if idx > 1 else 2,
                cv2.LINE_AA,
            )

        return canvas

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        pts_ms: float,
        conf_threshold: float = 0.25,
        annotate: bool = False,
        live_fps: float | None = None,
    ) -> FrameResult:
        """Chạy trọn 1 bước frame: Detect -> Container Merge -> ByteTrack -> Smooth -> Two-Gate Count."""
        counter = self._ensure_counter(frame_bgr)
        counting_cfg = self.station_cfg.counting

        t_det0 = time.perf_counter()
        raw_det = self.detector.predict(frame_bgr, conf_threshold=conf_threshold)
        detector_ms = (time.perf_counter() - t_det0) * 1000.0

        merged_det, num_merges = merge_container_trailer_detections(
            raw_det,
            iou_thresh=counting_cfg.container_merge_iou_thresh,
            containment_thresh=counting_cfg.container_merge_containment_thresh,
            gap_ratio=counting_cfg.container_merge_gap_ratio,
        )
        self.total_container_merges += num_merges

        tracked_det = self.tracker.update(merged_det)
        tracked_det = self._apply_causal_smoothing(tracked_det, pts_ms=pts_ms)
        events = counter.update(tracked_det, frame_idx=frame_idx, pts_ms=pts_ms)

        annotated = (
            self._draw_annotations(frame_bgr, tracked_det, counter, live_fps=live_fps)
            if annotate
            else None
        )
        return FrameResult(
            frame_idx=frame_idx,
            pts_ms=pts_ms,
            detections=tracked_det,
            events=events,
            container_merges=num_merges,
            detector_ms=detector_ms,
            annotated_frame=annotated,
        )

    def run_on_video(
        self,
        video_path: str | Path,
        output_video_path: str | Path | None = None,
        max_frames: int | None = None,
        conf_threshold: float = 0.25,
        save_keyframes_dir: str | Path | None = None,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        """Chạy pipeline trên một file video thật, xuất video HUD (nếu cần) và báo cáo chi tiết."""
        src_path = Path(video_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy video đầu vào: {src_path}")

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Không thể mở video bằng OpenCV: {src_path}")

        writer: cv2.VideoWriter | None = None
        pbar: tqdm | None = None
        saved_keyframes: list[str] = []
        processed_frames = 0
        total_detector_s = 0.0
        t_start = time.perf_counter()

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
            fps = raw_fps if raw_fps > 0.0 else float(self.station_cfg.fps_nominal)
            total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if max_frames is not None:
                target_frames = (
                    min(max_frames, total_video_frames)
                    if total_video_frames > 0
                    else max_frames
                )
            else:
                target_frames = total_video_frames if total_video_frames > 0 else None

            if self.counter is None and width > 0 and height > 0:
                self.counter = self._build_counter((width, height))
            if height > 0:
                self._ensure_annotators(height)

            if output_video_path is not None:
                out_path = Path(output_video_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"Không thể khởi tạo VideoWriter cho: {out_path}")

            keyframe_indices: set[int] = set()
            kf_dir: Path | None = None
            if save_keyframes_dir is not None:
                kf_dir = Path(save_keyframes_dir)
                kf_dir.mkdir(parents=True, exist_ok=True)
                total_planned = target_frames or 300
                for ratio in (0.20, 0.45, 0.70, 0.90):
                    keyframe_indices.add(max(0, min(total_planned - 1, int(total_planned * ratio))))

            need_annotate = writer is not None or kf_dir is not None
            prev_pts_ms = -1.0

            pbar = tqdm(
                total=target_frames,
                desc=f"Counting ({src_path.name})",
                disable=not show_progress,
            )
            frame_idx = 0
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                # Tính monotonic pts_ms an toàn: dùng POS_MSEC nếu tăng đơn điệu, ngược lại fallback FPS
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                fallback_pts = frame_idx * (1000.0 / fps)
                if frame_idx == 0:
                    pts_ms = pos_msec if pos_msec >= 0.0 else 0.0
                elif pos_msec > prev_pts_ms and pos_msec > 0.0:
                    pts_ms = pos_msec
                else:
                    pts_ms = max(prev_pts_ms + (1000.0 / fps), fallback_pts)
                prev_pts_ms = pts_ms

                elapsed = max(time.perf_counter() - t_start, 1e-6)
                live_fps = (processed_frames + 1) / elapsed
                res = self.process_frame(
                    frame_bgr=frame_bgr,
                    frame_idx=frame_idx,
                    pts_ms=pts_ms,
                    conf_threshold=conf_threshold,
                    annotate=need_annotate,
                    live_fps=live_fps,
                )
                total_detector_s += res.detector_ms / 1000.0

                if writer is not None and res.annotated_frame is not None:
                    writer.write(res.annotated_frame)

                if kf_dir is not None and frame_idx in keyframe_indices and res.annotated_frame is not None:
                    kf_path = kf_dir / f"keyframe_{frame_idx:05d}.jpg"
                    cv2.imwrite(str(kf_path), res.annotated_frame)
                    saved_keyframes.append(str(kf_path))

                processed_frames += 1
                frame_idx += 1
                pbar.update(1)
        finally:
            if pbar is not None:
                pbar.close()
            cap.release()
            if writer is not None:
                writer.release()

        total_elapsed = max(time.perf_counter() - t_start, 1e-6)
        avg_e2e_fps = processed_frames / total_elapsed
        avg_detector_fps = (processed_frames / total_detector_s) if total_detector_s > 0.0 else 0.0
        counter = self._ensure_counter(np.zeros((max(height, 1), max(width, 1), 3), dtype=np.uint8))
        events = counter.events

        return {
            "video_meta": {
                "path": str(src_path),
                "width": width,
                "height": height,
                "fps": fps,
                "total_video_frames": total_video_frames,
            },
            "total_frames_processed": processed_frames,
            "elapsed_s": round(total_elapsed, 3),
            "avg_detector_fps": round(avg_detector_fps, 2),
            "avg_e2e_fps": round(avg_e2e_fps, 2),
            "total_counts": dict(counter.total_counts),
            "counts_by_direction_and_class": {
                d: dict(c) for d, c in counter.counts_by_direction_and_class.items()
            },
            "container_merges": self.total_container_merges,
            "suppressed_duplicates": counter.suppressed_duplicates,
            "events": [ev.model_dump() for ev in events],
            "buckets_5m": aggregate_5min_buckets(events, bucket_minutes=5),
            "keyframes": saved_keyframes,
        }
