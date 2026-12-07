"""Kiểm định & khởi tạo mẫu chuẩn cho bộ kiểm thử Golden Ground-Truth 3 Tầng (A, B, C)."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from vn_traffic.config import TaxonomyConfig

DEFAULT_STRATA = [
    "day_clear",
    "night_glare",
    "rain_reflection",
    "peak_congestion",
    "high_speed",
]


def _compact_model_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _check_forbidden_prelabel(prelabel_model: str | None, forbidden_models: list[str]) -> None:
    if not prelabel_model:
        raise ValueError(
            "metadata.json bắt buộc phải khai báo `prelabel_model` (ví dụ 'none_manual' hoặc 'florence2_qc') "
            "để kiểm tra quy tắc Blind QC chống confirmation bias."
        )
    compact_used = _compact_model_token(prelabel_model)
    forbidden_tokens = {_compact_model_token(m) for m in forbidden_models} | {
        "rfdetr",
        "dfine",
        "rtdetrv2",
        "yolo26",
    }
    if any(tok and tok in compact_used for tok in forbidden_tokens):
        raise ValueError(
            f"VI PHẠM BLIND QC: `prelabel_model='{prelabel_model}'` khớp với họ mô hình thi đấu "
            f"bị cấm dùng pre-label Golden GT ({forbidden_models})!"
        )


def validate_tier_a_detection(
    tier_a_dir: Path,
    taxonomy: TaxonomyConfig,
    forbidden_prelabel_models: list[str],
    expected_strata: list[str] | None = None,
    min_images_per_stratum: int = 20,
    strict_coverage: bool = False,
) -> dict[str, Any]:
    """Kiểm định Golden Tầng A (Detection tĩnh): chống pre-label bias, chuẩn COCO VN-6, độ phủ 5 lát cắt."""
    tier_a_dir = Path(tier_a_dir)
    meta_path = tier_a_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Thiếu file metadata.json ở Tầng A: {meta_path}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    _check_forbidden_prelabel(metadata.get("prelabel_model"), forbidden_prelabel_models)

    coco_path = tier_a_dir / "_annotations.coco.json"
    if not coco_path.is_file():
        coco_path = tier_a_dir / "annotations.coco.json"
    if not coco_path.is_file():
        raise FileNotFoundError(f"Thiếu file COCO JSON ở Tầng A: {tier_a_dir}")

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    for req_key in ("categories", "images", "annotations"):
        if req_key not in coco:
            raise ValueError(f"COCO JSON Tầng A thiếu khóa bắt buộc '{req_key}'.")

    raw_cat_ids = [int(c["id"]) for c in coco["categories"]]
    if len(raw_cat_ids) != len(set(raw_cat_ids)):
        raise ValueError(f"COCO JSON Tầng A chứa category id bị trùng lặp: {raw_cat_ids}")
    cat_by_id = {int(c["id"]): str(c["name"]) for c in coco["categories"]}
    if cat_by_id != taxonomy.id_to_name:
        raise ValueError(
            f"Danh mục COCO Tầng A không khớp VN-6 (0..5). Nhận được: {cat_by_id}, chuẩn: {taxonomy.id_to_name}"
        )

    strata_list = expected_strata or DEFAULT_STRATA
    stratum_counts: Counter[str] = Counter({s: 0 for s in strata_list})
    stratum_x_class: dict[str, Counter[str]] = {
        s: Counter({c.name: 0 for c in taxonomy.classes}) for s in strata_list
    }
    image_meta_map = metadata.get("images", {})
    img_info_by_id: dict[int, dict[str, Any]] = {}
    img_stratum_by_id: dict[int, str] = {}

    for img in coco["images"]:
        img_id = int(img["id"])
        file_name = str(img["file_name"])
        cand_paths = [tier_a_dir / file_name, tier_a_dir / "images" / file_name]
        if not any(p.is_file() for p in cand_paths):
            raise FileNotFoundError(f"Thiếu ảnh Tầng A được khai báo trong COCO: {file_name}")

        w, h = int(img["width"]), int(img["height"])
        if w <= 0 or h <= 0:
            raise ValueError(f"Kích thước ảnh không hợp lệ ở image_id={img_id}: {w}x{h}")

        stratum = str(
            img.get("stratum")
            or image_meta_map.get(file_name, {}).get("stratum")
            or "unknown"
        )
        stratum_counts[stratum] += 1
        stratum_x_class.setdefault(stratum, Counter({c.name: 0 for c in taxonomy.classes}))
        img_info_by_id[img_id] = img
        img_stratum_by_id[img_id] = stratum

    for ann in coco["annotations"]:
        img_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
        if img_id not in img_info_by_id:
            raise ValueError(f"Annotation id={ann.get('id')} trỏ tới image_id không tồn tại: {img_id}")
        if cat_id not in taxonomy.id_to_name:
            raise ValueError(f"Annotation id={ann.get('id')} có category_id ngoài VN-6 [0..5]: {cat_id}")

        raw_bbox = ann.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            raise ValueError(
                f"BBox không đúng 4 phần tử ở annotation id={ann.get('id')} (image_id={img_id}): {raw_bbox}"
            )
        try:
            bx, by, bw, bh = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"BBox không phải số hợp lệ ở annotation id={ann.get('id')}: {raw_bbox}"
            ) from exc
        if not all(math.isfinite(v) for v in (bx, by, bw, bh)):
            raise ValueError(
                f"BBox chứa giá trị NaN/Inf ở annotation id={ann.get('id')}: {raw_bbox}"
            )
        img_w = float(img_info_by_id[img_id]["width"])
        img_h = float(img_info_by_id[img_id]["height"])
        if bw <= 0 or bh <= 0 or bx < -1e-3 or by < -1e-3 or (bx + bw) > img_w + 1.0 or (by + bh) > img_h + 1.0:
            raise ValueError(
                f"BBox không hợp lệ ở annotation id={ann.get('id')} (image_id={img_id}): {ann['bbox']}"
            )
        cls_name = taxonomy.id_to_name[cat_id]
        stratum_x_class[img_stratum_by_id[img_id]][cls_name] += 1

    coverage_warnings = [
        f"Lát cắt '{s}' mới có {stratum_counts.get(s, 0)}/{min_images_per_stratum} ảnh tối thiểu."
        for s in strata_list
        if stratum_counts.get(s, 0) < min_images_per_stratum
    ]
    if strict_coverage and coverage_warnings:
        raise ValueError("Chưa đủ độ phủ 5 lát cắt Golden Tầng A: " + "; ".join(coverage_warnings))

    return {
        "valid": True,
        "is_template_dryrun": bool(metadata.get("is_template_dryrun", False)),
        "prelabel_model": metadata.get("prelabel_model"),
        "num_images": len(coco["images"]),
        "num_annotations": len(coco["annotations"]),
        "stratum_counts": {s: stratum_counts.get(s, 0) for s in strata_list},
        "stratum_x_class": {s: dict(stratum_x_class[s]) for s in strata_list},
        "meets_min_per_stratum": len(coverage_warnings) == 0,
        "coverage_warnings": coverage_warnings,
    }


def validate_tier_b_mot_burst(
    tier_b_dir: Path,
    min_fps: float = 15.0,
) -> dict[str, Any]:
    """Kiểm định Golden Tầng B (Track-Burst): FPS >= 15, MOTChallenge 1.1 hợp lệ, 0 trùng `(frame, id)`."""
    tier_b_dir = Path(tier_b_dir)
    manifest_path = tier_b_dir / "clips_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Thiếu clips_manifest.json ở Tầng B: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = manifest.get("clips", [])
    if not clips:
        raise ValueError("clips_manifest.json Tầng B không có danh sách `clips` nào.")

    total_rows = 0
    unique_tracks_total = 0
    min_observed_fps = float("inf")
    per_clip: list[dict[str, Any]] = []

    for clip in clips:
        clip_id = str(clip["clip_id"])
        fps = float(clip["fps"])
        min_observed_fps = min(min_observed_fps, fps)
        if fps < min_fps:
            raise ValueError(
                f"Clip '{clip_id}' ở Tầng B có fps={fps} < ngưỡng tối thiểu {min_fps} FPS "
                f"(Kalman/ByteTrack sẽ gãy nếu FPS quá thấp)."
            )

        gt_path = tier_b_dir / str(clip["gt_file"])
        if not gt_path.is_file():
            raise FileNotFoundError(f"Thiếu file MOTChallenge GT cho clip '{clip_id}': {gt_path}")

        seen_frame_id: set[tuple[int, int]] = set()
        track_ids: set[int] = set()
        prev_frame = 0
        clip_rows = 0

        with gt_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            for line_no, row in enumerate(reader, start=1):
                if not row:
                    continue
                if line_no == 1 and row[0].strip().lower() == "frame":
                    continue
                if len(row) < 9:
                    raise ValueError(
                        f"MOTChallenge 1.1 ở {gt_path.name} dòng {line_no} cần đủ 9 cột, có {len(row)}."
                    )
                try:
                    frame = int(float(row[0]))
                    track_id = int(float(row[1]))
                    bb_left, bb_top, bb_w, bb_h = (
                        float(row[2]),
                        float(row[3]),
                        float(row[4]),
                        float(row[5]),
                    )
                    conf = float(row[6])
                    class_id = int(float(row[7]))
                    visibility = float(row[8])
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Giá trị không hợp lệ trong MOTChallenge {gt_path.name} dòng {line_no}: {row}"
                    ) from exc

                if not all(math.isfinite(v) for v in (bb_left, bb_top, bb_w, bb_h, conf, visibility)):
                    raise ValueError(
                        f"Phát hiện NaN/Inf trong MOTChallenge {gt_path.name} dòng {line_no}: {row}"
                    )
                if frame < 1 or frame < prev_frame:
                    raise ValueError(
                        f"Frame không đơn điệu tăng hoặc < 1 tại {gt_path.name} dòng {line_no}: frame={frame}, prev={prev_frame}"
                    )
                prev_frame = frame

                if track_id < 1:
                    raise ValueError(f"track_id phải >= 1 tại {gt_path.name} dòng {line_no}: {track_id}")
                if bb_left < 0 or bb_top < 0:
                    raise ValueError(
                        f"Tọa độ MOT bb_left/bb_top không được âm tại {gt_path.name} dòng {line_no}: left={bb_left}, top={bb_top}"
                    )
                if bb_w <= 0 or bb_h <= 0:
                    raise ValueError(
                        f"Kích thước bbox MOT không hợp lệ tại {gt_path.name} dòng {line_no}: w={bb_w}, h={bb_h}"
                    )
                if class_id not in {0, 1, 2, 3, 4, 5}:
                    raise ValueError(
                        f"class_id ngoài VN-6 [0..5] tại {gt_path.name} dòng {line_no}: {class_id}"
                    )
                if not (0.0 <= visibility <= 1.0):
                    raise ValueError(
                        f"visibility phải trong [0, 1] tại {gt_path.name} dòng {line_no}: {visibility}"
                    )

                key = (frame, track_id)
                if key in seen_frame_id:
                    raise ValueError(
                        f"TRÙNG KHÓA (frame, track_id)={key} trong {gt_path.name} (dòng {line_no})!"
                    )
                seen_frame_id.add(key)
                track_ids.add(track_id)
                clip_rows += 1

        if clip_rows == 0:
            raise ValueError(
                f"File MOTChallenge GT '{gt_path.name}' của clip '{clip_id}' không có dòng dữ liệu nào."
            )

        total_rows += clip_rows
        unique_tracks_total += len(track_ids)
        per_clip.append(
            {
                "clip_id": clip_id,
                "fps": fps,
                "stratum": clip.get("stratum", "unknown"),
                "rows": clip_rows,
                "unique_tracks": len(track_ids),
            }
        )

    return {
        "valid": True,
        "is_template_dryrun": bool(manifest.get("is_template_dryrun", False)),
        "num_clips": len(clips),
        "min_clip_fps": min_observed_fps,
        "total_rows": total_rows,
        "unique_tracks": unique_tracks_total,
        "per_clip": per_clip,
    }


def _parse_strict_iso_utc(ts_raw: str, row_idx: int) -> datetime:
    cleaned = ts_raw.strip()
    if not cleaned or ("T" not in cleaned and " " not in cleaned):
        raise ValueError(
            f"buckets_5m_gt.csv dòng {row_idx}: bucket_start_utc không đúng chuẩn ISO-8601 ('{ts_raw}')."
        )
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            f"buckets_5m_gt.csv dòng {row_idx}: bucket_start_utc không hợp lệ ('{ts_raw}')."
        ) from exc
    if dt.tzinfo is None:
        raise ValueError(
            f"buckets_5m_gt.csv dòng {row_idx}: bucket_start_utc thiếu múi giờ UTC ('{ts_raw}')."
        )
    return dt


def validate_tier_c_long_count(
    tier_c_dir: Path,
    taxonomy: TaxonomyConfig,
    bucket_minutes: int = 5,
) -> dict[str, Any]:
    """Kiểm định Golden Tầng C (Long-Clip đếm xe 5-15 phút): đơn điệu PTS, ISO-8601 & khớp từng bucket 5m."""
    tier_c_dir = Path(tier_c_dir)
    events_path = tier_c_dir / "events_gt.csv"
    buckets_path = tier_c_dir / "buckets_5m_gt.csv"
    if not events_path.is_file():
        raise FileNotFoundError(f"Thiếu events_gt.csv ở Tầng C: {events_path}")
    if not buckets_path.is_file():
        raise FileNotFoundError(f"Thiếu buckets_5m_gt.csv ở Tầng C: {buckets_path}")

    bucket_ms = bucket_minutes * 60_000
    bucket_sec = bucket_minutes * 60
    valid_classes = set(taxonomy.name_to_id.keys())
    event_totals: Counter[tuple[str, str, str, str]] = Counter()
    event_bucket_totals: Counter[tuple[str, int, str, str, str]] = Counter()
    last_pts_by_video: dict[str, int] = {}
    strata_seen: set[str] = set()
    event_count = 0

    with events_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required_ev = {"video_id", "pts_ms", "track_id", "class_name", "direction", "line_id", "stratum"}
        if not reader.fieldnames or not required_ev.issubset(set(reader.fieldnames)):
            raise ValueError(f"events_gt.csv thiếu cột bắt buộc: {sorted(required_ev)}")

        for row_idx, row in enumerate(reader, start=2):
            vid = row["video_id"].strip()
            pts_ms = int(row["pts_ms"])
            track_id = int(row["track_id"])
            cls_name = row["class_name"].strip()
            direction = row["direction"].strip()
            line_id = row["line_id"].strip()
            stratum = row["stratum"].strip()

            if pts_ms < 0:
                raise ValueError(f"events_gt.csv dòng {row_idx}: pts_ms âm ({pts_ms}).")
            if vid in last_pts_by_video and pts_ms < last_pts_by_video[vid]:
                raise ValueError(
                    f"events_gt.csv dòng {row_idx}: pts_ms của '{vid}' không đơn điệu tăng "
                    f"({pts_ms} < {last_pts_by_video[vid]})."
                )
            last_pts_by_video[vid] = pts_ms

            if track_id < 1:
                raise ValueError(f"events_gt.csv dòng {row_idx}: track_id phải >= 1.")
            if cls_name not in valid_classes:
                raise ValueError(f"events_gt.csv dòng {row_idx}: class_name '{cls_name}' không thuộc VN-6.")

            b_idx = pts_ms // bucket_ms
            event_totals[(vid, direction, line_id, cls_name)] += 1
            event_bucket_totals[(vid, b_idx, direction, line_id, cls_name)] += 1
            strata_seen.add(stratum)
            event_count += 1

    if event_count == 0:
        raise ValueError("events_gt.csv Tầng C đang rỗng (0 sự kiện).")

    bucket_totals: Counter[tuple[str, str, str, str]] = Counter()
    parsed_bucket_rows: list[tuple[str, datetime, str, str, str, int, int]] = []
    min_bucket_dt_by_video: dict[str, datetime] = {}

    with buckets_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required_bk = {
            "video_id",
            "bucket_start_utc",
            "direction",
            "line_id",
            "class_name",
            "gt_count",
            "stratum",
        }
        if not reader.fieldnames or not required_bk.issubset(set(reader.fieldnames)):
            raise ValueError(f"buckets_5m_gt.csv thiếu cột bắt buộc: {sorted(required_bk)}")

        for row_idx, row in enumerate(reader, start=2):
            vid = row["video_id"].strip()
            bucket_dt = _parse_strict_iso_utc(row["bucket_start_utc"], row_idx)
            cls_name = row["class_name"].strip()
            direction = row["direction"].strip()
            line_id = row["line_id"].strip()
            stratum = row["stratum"].strip()
            gt_count_float = float(row["gt_count"])
            gt_count = int(gt_count_float)
            if not math.isfinite(gt_count_float) or gt_count < 0 or abs(gt_count_float - gt_count) > 1e-9:
                raise ValueError(
                    f"buckets_5m_gt.csv dòng {row_idx}: gt_count phải là số nguyên >= 0, nhận '{row['gt_count']}'."
                )
            if cls_name not in valid_classes:
                raise ValueError(f"buckets_5m_gt.csv dòng {row_idx}: class_name '{cls_name}' không thuộc VN-6.")

            bucket_totals[(vid, direction, line_id, cls_name)] += gt_count
            if vid not in min_bucket_dt_by_video or bucket_dt < min_bucket_dt_by_video[vid]:
                min_bucket_dt_by_video[vid] = bucket_dt
            parsed_bucket_rows.append((vid, bucket_dt, direction, line_id, cls_name, gt_count, row_idx))
            strata_seen.add(stratum)

    bucket_rows = len(parsed_bucket_rows)
    if bucket_rows == 0:
        raise ValueError("buckets_5m_gt.csv Tầng C đang rỗng (0 dòng).")

    bucket_bucket_totals: Counter[tuple[str, int, str, str, str]] = Counter()
    for vid, bucket_dt, direction, line_id, cls_name, gt_count, row_idx in parsed_bucket_rows:
        offset_sec = int(round((bucket_dt - min_bucket_dt_by_video[vid]).total_seconds()))
        if offset_sec < 0 or (offset_sec % bucket_sec) != 0:
            raise ValueError(
                f"buckets_5m_gt.csv dòng {row_idx}: bucket_start_utc không khớp lưới {bucket_minutes} phút "
                f"so với bucket đầu của '{vid}' (offset={offset_sec}s)."
            )
        b_idx = offset_sec // bucket_sec
        bucket_bucket_totals[(vid, b_idx, direction, line_id, cls_name)] += gt_count

    # 1) Kiểm tra đối khớp tổng theo video
    all_keys = sorted(set(event_totals.keys()) | set(bucket_totals.keys()))
    mismatches = []
    for key in all_keys:
        ev_n = event_totals.get(key, 0)
        bk_n = bucket_totals.get(key, 0)
        if ev_n != bk_n:
            mismatches.append(f"{key}: events={ev_n} != buckets_5m={bk_n}")
    if mismatches:
        raise ValueError(
            "LỆCH TỔNG ĐẾM GIỮA `events_gt.csv` VÀ `buckets_5m_gt.csv`: " + "; ".join(mismatches[:5])
        )

    # 2) Kiểm tra đối khớp từng bucket 5 phút (chống lệch phân bổ giữa các bucket dù tổng bằng nhau)
    all_b_keys = sorted(
        set(event_bucket_totals.keys())
        | {k for k, v in bucket_bucket_totals.items() if v > 0}
    )
    b_mismatches = []
    for b_key in all_b_keys:
        ev_n = event_bucket_totals.get(b_key, 0)
        bk_n = bucket_bucket_totals.get(b_key, 0)
        if ev_n != bk_n:
            b_mismatches.append(f"{b_key}: events={ev_n} != bucket={bk_n}")
    if b_mismatches:
        raise ValueError(
            "LỆCH ĐẾM THEO TỪNG BUCKET 5 PHÚT GIỮA `events_gt.csv` VÀ `buckets_5m_gt.csv`: "
            + "; ".join(b_mismatches[:5])
        )

    return {
        "valid": True,
        "total_events": event_count,
        "total_bucket_rows": bucket_rows,
        "total_bucket_count": sum(bucket_totals.values()),
        "videos": sorted(last_pts_by_video.keys()),
        "strata_seen": sorted(strata_seen),
    }


def _extract_or_create_tier_a_images(
    images_dir: Path,
    strata: list[str],
    video_path: Path | None,
    per_stratum: int = 2,
) -> list[tuple[str, str, int, int]]:
    """Lấy frame thật từ video (hoặc tạo ảnh chuẩn nhẹ nếu offline test) cho template dry-run."""
    images_dir.mkdir(parents=True, exist_ok=True)
    frames: list[np.ndarray] = []

    if video_path is not None and Path(video_path).is_file():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            needed = len(strata) * per_stratum
            step = max(1, total // max(1, needed))
            for i in range(needed):
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, i * step))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
            cap.release()

    records: list[tuple[str, str, int, int]] = []
    idx = 0
    for stratum in strata:
        for k in range(per_stratum):
            fname = f"dryrun_{stratum}_{k:02d}.jpg"
            out_path = images_dir / fname
            if idx < len(frames):
                img_bgr = frames[idx]
                h, w = img_bgr.shape[:2]
                cv2.imwrite(str(out_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            else:
                w, h = 640, 360
                arr = np.full((h, w, 3), 80 + (idx * 11) % 120, dtype=np.uint8)
                Image.fromarray(arr).save(out_path, format="JPEG", quality=85)
            records.append((fname, stratum, w, h))
            idx += 1
    return records


def scaffold_golden_templates(
    golden_dir: Path,
    video_path: Path | None = None,
) -> dict[str, Path]:
    """Khởi tạo bộ dry-run template Golden GT 3 tầng (`is_template_dryrun: true`) đúng chuẩn kiểm định."""
    golden_dir = Path(golden_dir)
    tier_a_dir = golden_dir / "tier_a_detection"
    tier_b_dir = golden_dir / "tier_b_mot_burst"
    tier_c_dir = golden_dir / "tier_c_long_count"
    tier_a_dir.mkdir(parents=True, exist_ok=True)
    tier_b_dir.mkdir(parents=True, exist_ok=True)
    tier_c_dir.mkdir(parents=True, exist_ok=True)

    # --- Tier A: Detection ---
    img_records = _extract_or_create_tier_a_images(
        tier_a_dir / "images", DEFAULT_STRATA, video_path=video_path, per_stratum=2
    )
    vn6_names = ["motorbike", "bicycle", "car", "bus", "truck", "container_trailer"]
    categories = [{"id": i, "name": n, "supercategory": "vehicle"} for i, n in enumerate(vn6_names)]

    coco_images = []
    coco_anns = []
    meta_images = {}
    ann_id = 1
    for img_id, (fname, stratum, w, h) in enumerate(img_records, start=1):
        coco_images.append(
            {
                "id": img_id,
                "file_name": fname,
                "width": w,
                "height": h,
                "stratum": stratum,
            }
        )
        meta_images[fname] = {"stratum": stratum, "annotator": "blind_qc_template"}
        # Đặt 3 box mỗi ảnh để phủ đủ cả 6 lớp VN-6 trên toàn 5 lát cắt
        for box_k in range(3):
            cls_id = (img_id - 1 + box_k * 2) % 6
            bx = round(0.12 * w + box_k * 0.25 * w, 1)
            by = round(0.42 * h + (box_k % 2) * 0.1 * h, 1)
            bw = round(0.12 * w, 1)
            bh = round(0.16 * h, 1)
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [bx, by, bw, bh],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            ann_id += 1

    (tier_a_dir / "metadata.json").write_text(
        json.dumps(
            {
                "is_template_dryrun": True,
                "prelabel_model": "none_manual_blind_qc",
                "annotation_tools": ["X-AnyLabeling", "CVAT"],
                "images": meta_images,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tier_a_dir / "_annotations.coco.json").write_text(
        json.dumps(
            {
                "info": {"description": "Golden Tier A Detection Template (Dry-Run)", "version": "1.0"},
                "categories": categories,
                "images": coco_images,
                "annotations": coco_anns,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # --- Tier B: MOT Burst (>= 15 FPS) ---
    clip_specs = [
        ("burst_day_01", 25.0, "day_clear", "burst_day_01_gt.txt"),
        ("burst_night_01", 30.0, "night_glare", "burst_night_01_gt.txt"),
    ]
    (tier_b_dir / "clips_manifest.json").write_text(
        json.dumps(
            {
                "is_template_dryrun": True,
                "format": "motchallenge_1_1",
                "clips": [
                    {
                        "clip_id": cid,
                        "fps": fps,
                        "duration_s": 12.0,
                        "stratum": st,
                        "gt_file": fname,
                    }
                    for cid, fps, st, fname in clip_specs
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    for clip_idx, (_, _, _, gt_fname) in enumerate(clip_specs):
        rows = []
        for frame in range(1, 11):
            for tid in (1, 2):
                cls_id = (clip_idx * 2 + tid) % 6
                rows.append([frame, tid, 100 + frame * 5, 180 + tid * 30, 64, 48, 1, cls_id, 0.95])
        with (tier_b_dir / gt_fname).open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["frame", "id", "bb_left", "bb_top", "bb_width", "bb_height", "conf", "class_id", "visibility"]
            )
            writer.writerows(rows)

    # --- Tier C: Long Count (5-15 min, 5m buckets) ---
    events_rows = [
        ["long_day_01", 12000, 101, "motorbike", "inbound", "gate_main", "day_clear"],
        ["long_day_01", 45000, 102, "motorbike", "inbound", "gate_main", "day_clear"],
        ["long_day_01", 110000, 103, "car", "inbound", "gate_main", "day_clear"],
        ["long_day_01", 240000, 104, "container_trailer", "inbound", "gate_main", "day_clear"],
        ["long_day_01", 315000, 105, "car", "inbound", "gate_main", "day_clear"],
        ["long_rain_01", 18000, 201, "truck", "outbound", "gate_main", "rain_reflection"],
        ["long_rain_01", 92000, 202, "bus", "outbound", "gate_main", "rain_reflection"],
    ]
    with (tier_c_dir / "events_gt.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video_id", "pts_ms", "track_id", "class_name", "direction", "line_id", "stratum"])
        writer.writerows(events_rows)

    buckets_rows = [
        ["long_day_01", "2026-01-01T08:00:00Z", "inbound", "gate_main", "motorbike", 2, "day_clear"],
        ["long_day_01", "2026-01-01T08:00:00Z", "inbound", "gate_main", "car", 1, "day_clear"],
        ["long_day_01", "2026-01-01T08:00:00Z", "inbound", "gate_main", "container_trailer", 1, "day_clear"],
        ["long_day_01", "2026-01-01T08:05:00Z", "inbound", "gate_main", "car", 1, "day_clear"],
        ["long_rain_01", "2026-01-01T17:30:00Z", "outbound", "gate_main", "truck", 1, "rain_reflection"],
        ["long_rain_01", "2026-01-01T17:30:00Z", "outbound", "gate_main", "bus", 1, "rain_reflection"],
    ]
    with (tier_c_dir / "buckets_5m_gt.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["video_id", "bucket_start_utc", "direction", "line_id", "class_name", "gt_count", "stratum"]
        )
        writer.writerows(buckets_rows)

    return {
        "tier_a": tier_a_dir,
        "tier_b": tier_b_dir,
        "tier_c": tier_c_dir,
    }
