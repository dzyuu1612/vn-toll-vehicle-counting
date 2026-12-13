"""Lightweight crossing evidence snapshot capture, retention pruning, and plate-OCR hook.

Saves compact (~25-60 KB) annotated context JPEGs under:
    ``<base_dir>/data/evidence/<safe_camera_code>/<YYYY-MM-DD>/<safe_event_id>.jpg``
with strict path-traversal guards, atomic file writes, optional privacy blur, and automatic
retention cleanup.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from vn_traffic.plate_ocr import VNPlateOCR
from vn_traffic.privacy import anonymize_vehicle_regions

logger = logging.getLogger(__name__)

DEFAULT_EVIDENCE_SUBDIR: Path = Path("data") / "evidence"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_REGISTERED_PLATE_HOOK: Callable[[np.ndarray], str | None] | None = None


def _sanitize_identifier(value: str, field_name: str) -> str:
    """Validate and sanitize ``camera_code`` or ``event_id`` to alphanumeric/``_``/``-`` only."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")

    raw = value.strip()
    if not raw:
        raise ValueError(f"{field_name} must not be empty.")
    if ".." in raw or "/" in raw or "\\" in raw or "\x00" in raw or Path(raw).is_absolute():
        raise ValueError(
            f"Invalid {field_name}='{value}': path traversal or path separators are forbidden."
        )

    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    if not cleaned or not _SAFE_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid {field_name}='{value}': must contain alphanumeric, '_', or '-' characters."
        )
    return cleaned


def _normalize_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(UTC)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _compute_context_crop_bounds(
    bbox_xyxy: tuple[float, float, float, float] | list[float],
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """Compute a padded context window around a vehicle bbox showing both vehicle and lane/gate."""
    x1 = max(0.0, min(float(frame_w), float(bbox_xyxy[0])))
    y1 = max(0.0, min(float(frame_h), float(bbox_xyxy[1])))
    x2 = max(x1, min(float(frame_w), float(bbox_xyxy[2])))
    y2 = max(y1, min(float(frame_h), float(bbox_xyxy[3])))

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    pad_x = max(bw * 1.35, frame_w * 0.18)
    pad_y = max(bh * 1.15, frame_h * 0.18)
    crop_w = min(float(frame_w), max(bw + 2.0 * pad_x, min(float(frame_w), 360.0)))
    crop_h = min(float(frame_h), max(bh + 2.0 * pad_y, min(float(frame_h), 240.0)))

    left = int(round(cx - 0.5 * crop_w))
    top = int(round(cy - 0.5 * crop_h))
    left = max(0, min(frame_w - int(round(crop_w)), left))
    top = max(0, min(frame_h - int(round(crop_h)), top))
    right = min(frame_w, left + max(1, int(round(crop_w))))
    bottom = min(frame_h, top + max(1, int(round(crop_h))))
    return left, top, right, bottom


def _draw_label_pill(canvas: np.ndarray, text: str, x: int, y: int) -> None:
    """Draw a compact high-contrast label badge on ``canvas`` in-place."""
    if not text.strip():
        return
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    pad_x, pad_y = 6, 4
    box_w = tw + 2 * pad_x
    box_h = th + baseline + 2 * pad_y

    bx1 = max(0, min(max(0, w - box_w), x))
    by1 = max(0, min(max(0, h - box_h), y - box_h))
    bx2 = min(w, bx1 + box_w)
    by2 = min(h, by1 + box_h)
    if bx2 <= bx1 or by2 <= by1:
        return

    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (18, 24, 38), thickness=-1)
    cv2.putText(
        canvas,
        text,
        (bx1 + pad_x, min(h - 2, by1 + pad_y + th)),
        font,
        scale,
        (248, 250, 252),
        thickness,
        lineType=cv2.LINE_AA,
    )


def save_crossing_evidence_snapshot(
    frame_bgr: np.ndarray,
    *,
    event_id: str,
    camera_code: str,
    base_dir: Path,
    bbox_xyxy: tuple[float, float, float, float] | list[float] | None = None,
    anchor_xy: tuple[float, float] | None = None,
    label_text: str | None = None,
    privacy_blur: bool = False,
    max_width: int = 640,
    jpeg_quality: int = 78,
    timestamp_utc: datetime | None = None,
) -> Path:
    """Save a lightweight crossing evidence JPEG and return its path.

    Target path:
        ``<base_dir>/data/evidence/<safe_camera_code>/<YYYY-MM-DD>/<safe_event_id>.jpg``
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.size == 0:
        raise ValueError("frame_bgr must be a non-empty (H, W, 3) BGR image.")
    if max_width <= 0:
        raise ValueError(f"max_width must be > 0, got {max_width}.")
    if not (1 <= int(jpeg_quality) <= 100):
        raise ValueError(f"jpeg_quality must be in 1..100, got {jpeg_quality}.")

    safe_camera = _sanitize_identifier(camera_code, "camera_code")
    safe_event = _sanitize_identifier(event_id, "event_id")

    ts = _normalize_utc(timestamp_utc)
    date_folder = ts.strftime("%Y-%m-%d")

    evidence_root = (Path(base_dir) / DEFAULT_EVIDENCE_SUBDIR).resolve()
    target_path = (evidence_root / safe_camera / date_folder / f"{safe_event}.jpg").resolve()
    if not target_path.is_relative_to(evidence_root):
        raise ValueError(f"Resolved evidence path escapes evidence root: {target_path}")

    frame_h, frame_w = frame_bgr.shape[:2]
    canvas = frame_bgr.copy()

    # 1) Optional privacy-by-design anonymization before highlighting/cropping
    if privacy_blur:
        if bbox_xyxy is not None and len(bbox_xyxy) >= 4:
            canvas = anonymize_vehicle_regions(
                canvas,
                bboxes_xyxy=[[float(bbox_xyxy[i]) for i in range(4)]],
            )
        elif anchor_xy is not None:
            ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
            half_w = max(24.0, frame_w * 0.10)
            half_h = max(24.0, frame_h * 0.10)
            synthetic_box = [
                max(0.0, ax - half_w),
                max(0.0, ay - half_h),
                min(float(frame_w), ax + half_w),
                min(float(frame_h), ay + half_h),
            ]
            canvas = anonymize_vehicle_regions(canvas, bboxes_xyxy=[synthetic_box])
        else:
            canvas = anonymize_vehicle_regions(canvas, bboxes_xyxy=None, blur_upper_band_ratio=0.18)

    # 2) Highlight crossing vehicle and select padded context crop or clean context frame
    if bbox_xyxy is not None and len(bbox_xyxy) >= 4:
        bx1 = max(0, min(frame_w - 1, int(round(float(bbox_xyxy[0])))))
        by1 = max(0, min(frame_h - 1, int(round(float(bbox_xyxy[1])))))
        bx2 = max(bx1 + 1, min(frame_w, int(round(float(bbox_xyxy[2])))))
        by2 = max(by1 + 1, min(frame_h, int(round(float(bbox_xyxy[3])))))
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 215, 255), thickness=2, lineType=cv2.LINE_AA)

        cx1, cy1, cx2, cy2 = _compute_context_crop_bounds(bbox_xyxy, frame_w, frame_h)
        snapshot = canvas[cy1:cy2, cx1:cx2].copy()
        if label_text:
            _draw_label_pill(snapshot, str(label_text), max(4, bx1 - cx1), max(22, by1 - cy1))
    else:
        snapshot = canvas
        if anchor_xy is not None:
            ax = max(0, min(frame_w - 1, int(round(float(anchor_xy[0])))))
            ay = max(0, min(frame_h - 1, int(round(float(anchor_xy[1])))))
            cv2.circle(snapshot, (ax, ay), 6, (0, 215, 255), thickness=2, lineType=cv2.LINE_AA)
            cv2.circle(snapshot, (ax, ay), 2, (0, 215, 255), thickness=-1, lineType=cv2.LINE_AA)
        if label_text:
            _draw_label_pill(snapshot, str(label_text), 8, 28)

    # 3) Downscale to <= max_width while preserving aspect ratio
    snap_h, snap_w = snapshot.shape[:2]
    if snap_w > max_width:
        scale = float(max_width) / float(snap_w)
        out_w = int(max_width)
        out_h = max(1, int(round(snap_h * scale)))
        snapshot = cv2.resize(snapshot, (out_w, out_h), interpolation=cv2.INTER_AREA)

    # 4) Encode JPEG and write atomically via .tmp.jpg + os.replace
    encode_params = [
        int(cv2.IMWRITE_JPEG_QUALITY),
        int(jpeg_quality),
        int(cv2.IMWRITE_JPEG_OPTIMIZE),
        1,
    ]
    ok, encoded = cv2.imencode(".jpg", snapshot, encode_params)
    if not ok:
        raise RuntimeError("Failed to encode evidence snapshot to JPEG.")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(
        f".{target_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.jpg"
    )
    try:
        tmp_path.write_bytes(encoded.tobytes())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return target_path


def _parse_date_folder(folder_name: str) -> date | None:
    if not _DATE_DIR_RE.fullmatch(folder_name):
        return None
    try:
        return datetime.strptime(folder_name, "%Y-%m-%d").date()
    except ValueError:
        return None


def prune_expired_evidence(
    evidence_root: Path,
    retention_days: int = 7,
    now_utc: datetime | None = None,
) -> dict[str, int]:
    """Delete ``.jpg`` evidence snapshots older than ``retention_days`` and prune empty folders.

    Returns ``{"deleted_files": int, "freed_bytes": int}``.
    """
    if retention_days < 0:
        raise ValueError(f"retention_days must be >= 0, got {retention_days}.")

    root = Path(evidence_root).resolve()
    if not root.exists() or not root.is_dir():
        return {"deleted_files": 0, "freed_bytes": 0}

    now = _normalize_utc(now_utc)
    cutoff_dt = now - timedelta(days=int(retention_days))
    cutoff_ts = cutoff_dt.timestamp()
    cutoff_date = cutoff_dt.date()

    deleted_files = 0
    freed_bytes = 0

    for jpg_path in list(root.rglob("*.jpg")):
        try:
            resolved = jpg_path.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(root) or not resolved.is_file():
            continue

        try:
            stat = resolved.stat()
        except OSError:
            continue

        folder_date = _parse_date_folder(resolved.parent.name)
        expired_by_mtime = stat.st_mtime < cutoff_ts
        expired_by_folder = folder_date is not None and folder_date < cutoff_date

        if expired_by_mtime or expired_by_folder:
            file_size = int(stat.st_size)
            try:
                resolved.unlink()
                deleted_files += 1
                freed_bytes += file_size
            except OSError as exc:
                logger.warning("Could not delete expired evidence %s: %s", resolved, exc)

    # Remove empty subdirectories bottom-up without removing evidence_root itself
    subdirs = [p for p in root.rglob("*") if p.is_dir()]
    subdirs.sort(key=lambda p: len(p.parts), reverse=True)
    for subdir in subdirs:
        try:
            if subdir.resolve().is_relative_to(root) and subdir.resolve() != root:
                if not any(subdir.iterdir()):
                    subdir.rmdir()
        except OSError:
            pass

    return {"deleted_files": deleted_files, "freed_bytes": freed_bytes}


def register_plate_recognizer(callback: Callable[[np.ndarray], str | None] | None) -> None:
    """Register or clear a global custom callback for ``recognize_plate_hook``."""
    global _REGISTERED_PLATE_HOOK
    _REGISTERED_PLATE_HOOK = callback


def _resolve_env_plate_hook() -> Callable[[np.ndarray], str | None] | None:
    spec = os.environ.get("VN_TOLL_PLATE_OCR_HOOK", "").strip()
    if not spec or ":" not in spec:
        return None
    module_name, func_name = spec.split(":", 1)
    try:
        module = importlib.import_module(module_name.strip())
        func = getattr(module, func_name.strip(), None)
        if callable(func):
            return func
    except Exception as exc:
        logger.warning("Failed to load VN_TOLL_PLATE_OCR_HOOK='%s': %s", spec, exc)
    return None


def recognize_plate_hook(
    crop_bgr: np.ndarray,
    *,
    callback: Callable[[np.ndarray], str | None] | None = None,
    privacy_blur: bool = False,
) -> str | None:
    """1-shot Vietnamese license plate OCR hook with Privacy-by-Design suppression.

    Returns ``None`` immediately when ``privacy_blur=True`` or the crop is empty.
    Supports explicit ``callback``, ``register_plate_recognizer``, or ``VN_TOLL_PLATE_OCR_HOOK``
    overrides; otherwise delegates to the lazy ``VNPlateOCR`` RapidOCR singleton.
    """
    if privacy_blur or crop_bgr is None or crop_bgr.size == 0:
        return None

    hook = callback or _REGISTERED_PLATE_HOOK or _resolve_env_plate_hook()
    if hook is not None:
        return hook(crop_bgr)
    return VNPlateOCR.get_default().extract_plate(crop_bgr, privacy_blur=privacy_blur)


__all__ = [
    "DEFAULT_EVIDENCE_SUBDIR",
    "prune_expired_evidence",
    "recognize_plate_hook",
    "register_plate_recognizer",
    "save_crossing_evidence_snapshot",
]
