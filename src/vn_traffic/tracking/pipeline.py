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
        # Video-2 style crossing flash timers (track_id -> (frames_left, dir_tag))
        self._track_flash: dict[int, tuple[int, str]] = {}
        self._line_flash_frames: int = 0
        self._class_flash_frames: dict[str, int] = {}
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

    def _update_flash_timers(self, events: list[CrossingEvent], counter: TwoGateCounter) -> None:
        """Cập nhật hiệu ứng nhấp nháy gọn (xe vừa cắt vạch, vạch đếm, ô HUD lớp xe)."""
        if self._line_flash_frames > 0:
            self._line_flash_frames -= 1
        for tid in list(self._track_flash.keys()):
            rem, tag = self._track_flash[tid]
            if rem <= 1:
                del self._track_flash[tid]
            else:
                self._track_flash[tid] = (rem - 1, tag)
        for cls_name in list(self._class_flash_frames.keys()):
            rem = self._class_flash_frames[cls_name]
            if rem <= 1:
                del self._class_flash_frames[cls_name]
            else:
                self._class_flash_frames[cls_name] = rem - 1

        for ev in events:
            dir_tag = "IN" if ev.direction == counter.inbound_direction else "OUT"
            self._track_flash[int(ev.track_id)] = (14, dir_tag)
            self._line_flash_frames = 10
            self._class_flash_frames[ev.class_name] = 16

    def _draw_annotations(
        self,
        frame_bgr: np.ndarray,
        tracked_det: sv.Detections,
        counter: TwoGateCounter,
        live_fps: float | None = None,
    ) -> np.ndarray:
        """Vẽ overlay tối giản kiểu ITS (hộp mảnh phân màu, flash vàng khi cắt vạch, HUD mờ góc trên trái)."""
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
        scale_px = max(1, int(round(h / 720.0)))
        line_thick = max(2, int(round(h / 540.0)))
        font_scale = max(0.48, round(h / 1500.0, 2))
        font_thick = max(1, int(round(h / 900.0)))

        # Bảng màu phân lớp tối giản (BGR) — đường phố sạch, không rác chữ
        class_colors_bgr: dict[int, tuple[int, int, int]] = {
            0: (30, 180, 240),   # motorbike — amber gold
            1: (200, 95, 165),   # bicycle — muted violet
            2: (235, 105, 38),   # car — royal blue
            3: (195, 165, 25),   # bus — teal
            4: (55, 190, 65),    # truck — crisp green
            5: (45, 78, 225),    # container_trailer — vermilion
        }
        short_names: dict[str, str] = {
            "motorbike": "Moto",
            "bicycle": "Bike",
            "car": "Car",
            "bus": "Bus",
            "truck": "Truck",
            "container_trailer": "Cont",
        }

        # 1. Vẽ vùng đệm bán trong suốt & 2 vạch ENTRY GATE / EXIT GATE rõ ràng như cũ
        p_e1, p_e2 = counter.entry_line
        p_x1, p_x2 = counter.exit_line
        pt_e1 = (int(round(p_e1[0])), int(round(p_e1[1])))
        pt_e2 = (int(round(p_e2[0])), int(round(p_e2[1])))
        pt_x1 = (int(round(p_x1[0])), int(round(p_x1[1])))
        pt_x2 = (int(round(p_x2[0])), int(round(p_x2[1])))

        loop_poly = np.array([pt_e1, pt_e2, pt_x2, pt_x1], dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [loop_poly], color=(60, 180, 120))
        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0.0, dst=canvas)

        cv2.line(canvas, pt_e1, pt_e2, (40, 220, 70), thickness=line_thick, lineType=cv2.LINE_AA)
        cv2.line(canvas, pt_x1, pt_x2, (0, 145, 255), thickness=line_thick, lineType=cv2.LINE_AA)

        mid_entry = ((pt_e1[0] + pt_e2[0]) // 2, (pt_e1[1] + pt_e2[1]) // 2)
        mid_exit = ((pt_x1[0] + pt_x2[0]) // 2, (pt_x1[1] + pt_x2[1]) // 2)
        cv2.arrowedLine(
            canvas,
            mid_entry,
            mid_exit,
            (255, 255, 0),
            thickness=max(2, line_thick - 1),
            tipLength=0.18,
            line_type=cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "ENTRY GATE",
            (pt_e1[0] + 10, max(30, pt_e1[1] - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (40, 220, 70),
            max(2, font_thick),
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "EXIT GATE",
            (pt_x1[0] + 10, min(h - 15, pt_x1[1] + int(28 * font_scale))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 145, 255),
            max(2, font_thick),
            cv2.LINE_AA,
        )

        inbound = counter.inbound_direction
        outbound = counter.outbound_direction
        in_total = int(counter.total_counts.get(inbound, 0))
        out_total = int(counter.total_counts.get(outbound, 0))
        all_total = in_total + out_total

        # 2. Vẽ bounding box mảnh sắc nét (KHÔNG rác chữ trên đường); flash nền vàng khi xe vừa cắt vạch
        if len(tracked_det) > 0 and tracked_det.tracker_id is not None:
            valid_mask = np.asarray(tracked_det.tracker_id, dtype=np.int64) >= 0
            valid_det = tracked_det[valid_mask] if np.any(valid_mask) else empty_detections()
        else:
            valid_det = empty_detections()

        if len(valid_det) > 0:
            xyxy = np.asarray(valid_det.xyxy, dtype=np.float32)
            tids = np.asarray(valid_det.tracker_id, dtype=np.int64)
            cids = np.asarray(valid_det.class_id, dtype=np.int64)
            box_thick = max(1, int(round(h / 680.0)))

            # Tách lớp overlay vàng mờ 1 lần cho tất cả xe đang flash
            flash_indices = [i for i, t in enumerate(tids.tolist()) if int(t) in self._track_flash]
            if flash_indices:
                flash_layer = canvas.copy()
                for idx in flash_indices:
                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy[idx]]
                    cv2.rectangle(flash_layer, (x1, y1), (x2, y2), (70, 238, 255), -1)
                cv2.addWeighted(flash_layer, 0.36, canvas, 0.64, 0.0, dst=canvas)

            for idx in range(len(valid_det)):
                x1, y1, x2, y2 = [int(round(v)) for v in xyxy[idx]]
                tid = int(tids[idx])
                cid = int(cids[idx])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                if tid in self._track_flash:
                    _, dir_tag = self._track_flash[tid]
                    outline_col = (35, 90, 245)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), outline_col, thickness=box_thick + 1)
                    cls_short = short_names.get(self.id_to_name.get(cid, ""), "Veh")
                    tag_txt = f"{dir_tag} #{tid} {cls_short}"
                    (tw, th), _ = cv2.getTextSize(
                        tag_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, font_thick
                    )
                    tag_bg = (80, 155, 25) if dir_tag == "IN" else (30, 115, 235)
                    ty1 = max(0, y1 - th - 8 * scale_px)
                    cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 10 * scale_px, y1), tag_bg, -1)
                    cv2.putText(
                        canvas,
                        tag_txt,
                        (x1 + 5 * scale_px, y1 - 4 * scale_px),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale * 0.85,
                        (255, 255, 255),
                        font_thick,
                        cv2.LINE_AA,
                    )
                else:
                    col = class_colors_bgr.get(cid, (235, 105, 38))
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thickness=box_thick)
                    cv2.circle(canvas, (cx, cy), max(2, scale_px + 1), col, -1, lineType=cv2.LINE_AA)

        # 3. Thanh HUD góc trên-trái kiểu Video 2 (mờ sáng tối giản + nhấp nháy vàng ở ô vừa tăng)
        in_by_cls = counter.counts_by_direction_and_class.get(inbound, {})
        out_by_cls = counter.counts_by_direction_and_class.get(outbound, {})

        pad_x = 12 * scale_px
        pad_y = 12 * scale_px
        cell_h = int(26 * scale_px)
        cell_gap = int(4 * scale_px)
        hud_fs = max(0.44, round(h / 1650.0, 2))
        hud_ft = max(1, int(round(h / 950.0)))

        # Hàng 1: Dải ô 6 lớp VN-6 (in/out)
        cells: list[tuple[str, str, bool]] = []
        for cls_name in self.id_to_name.values():
            c_in = int(in_by_cls.get(cls_name, 0))
            c_out = int(out_by_cls.get(cls_name, 0))
            label = f"{short_names.get(cls_name, cls_name)}: {c_in}/{c_out}"
            is_hot = self._class_flash_frames.get(cls_name, 0) > 0
            cells.append((cls_name, label, is_hot))

        hud_layer = canvas.copy()
        cursor_x = pad_x
        row1_boxes: list[tuple[int, int, int, int, str, bool]] = []
        for _, label, is_hot in cells:
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, hud_fs, hud_ft)
            cw = tw + 14 * scale_px
            if cursor_x + cw > w - pad_x:
                break
            fill_bgr = (105, 238, 255) if is_hot else (242, 243, 245)
            cv2.rectangle(hud_layer, (cursor_x, pad_y), (cursor_x + cw, pad_y + cell_h), fill_bgr, -1)
            row1_boxes.append((cursor_x, pad_y, cursor_x + cw, pad_y + cell_h, label, is_hot))
            cursor_x += cw + cell_gap

        # Hàng 2: Thanh tóm tắt IN | OUT | TOTAL | FPS
        row2_y = pad_y + cell_h + cell_gap
        fps_str = f"  |  FPS: {live_fps:.1f}" if live_fps is not None else ""
        summary_text = f"IN: {in_total}   OUT: {out_total}   TOTAL: {all_total}{fps_str}"
        (sw, _), _ = cv2.getTextSize(summary_text, cv2.FONT_HERSHEY_SIMPLEX, hud_fs * 1.05, hud_ft)
        row2_w = min(w - 2 * pad_x, sw + 18 * scale_px)
        cv2.rectangle(hud_layer, (pad_x, row2_y), (pad_x + row2_w, row2_y + cell_h), (248, 249, 250), -1)

        cv2.addWeighted(hud_layer, 0.78, canvas, 0.22, 0.0, dst=canvas)

        for x1, y1, x2, y2, label, is_hot in row1_boxes:
            border_col = (0, 165, 245) if is_hot else (205, 208, 214)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), border_col, 1)
            cv2.putText(
                canvas,
                label,
                (x1 + 7 * scale_px, y2 - 7 * scale_px),
                cv2.FONT_HERSHEY_SIMPLEX,
                hud_fs,
                (22, 24, 28),
                hud_ft,
                cv2.LINE_AA,
            )

        cv2.rectangle(canvas, (pad_x, row2_y), (pad_x + row2_w, row2_y + cell_h), (205, 208, 214), 1)
        cv2.putText(
            canvas,
            summary_text,
            (pad_x + 9 * scale_px, row2_y + cell_h - 7 * scale_px),
            cv2.FONT_HERSHEY_SIMPLEX,
            hud_fs * 1.05,
            (20, 22, 26),
            hud_ft,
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
        self._update_flash_timers(events, counter)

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
