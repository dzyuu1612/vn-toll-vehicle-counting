"""Lightweight 1-shot Vietnamese license plate OCR powered by RapidOCR (ONNX Runtime).

Design guarantees:
- Lazy thread-safe singleton: importing this module or starting the API/worker adds zero startup
  latency; RapidOCR ONNX models are loaded on first ``extract_plate`` call.
- Privacy-by-Design: returns ``None`` immediately when ``privacy_blur=True`` or when
  ``VN_TOLL_PLATE_OCR_ENABLED`` is disabled (``0/false/no/off``).
- Strict Vietnamese plate normalization: supports 1-line and 2-line car, truck, trailer, and
  motorbike formats (e.g. ``51H-123.45``, ``59P1-999.99``, ``30A-1234``, ``61R-012.34``) with
  slot-aware OCR confusion correction and rejection of invalid/garbage text.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_FALSE_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})

# Slot-aware OCR confusion maps applied strictly by character position
_DIGIT_FIX_MAP: dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
}
_LETTER_FIX_MAP: dict[str, str] = {
    "0": "D",
    "1": "I",
    "8": "B",
}

# Known Vietnamese 2-letter series codes (diplomatic, joint-venture, military/special, electric, etc.)
_KNOWN_TWO_LETTER_SERIES: frozenset[str] = frozenset(
    {
        "LD",
        "KT",
        "NG",
        "NN",
        "QT",
        "DA",
        "LB",
        "MK",
        "MD",
        "TD",
        "HC",
        "CD",
        "RM",
        "AB",
        "AA",
        "MĐ",
    }
)

_CLEAN_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_SPLIT_TOKEN_RE = re.compile(r"[\s\-_/|]+")


def is_plate_ocr_enabled(explicit: bool | None = None) -> bool:
    """Return whether 1-shot plate OCR is enabled (default ``True`` unless explicitly disabled)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("VN_TOLL_PLATE_OCR_ENABLED")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in _FALSE_VALUES


def _fix_digits(text: str) -> str | None:
    out: list[str] = []
    for ch in text:
        if ch.isdigit():
            out.append(ch)
        elif ch in _DIGIT_FIX_MAP:
            out.append(_DIGIT_FIX_MAP[ch])
        else:
            return None
    return "".join(out)


def _fix_letter(ch: str) -> str | None:
    if "A" <= ch <= "Z":
        return ch
    return _LETTER_FIX_MAP.get(ch)


def _validate_and_format(prov_raw: str, series_raw: str, serial_raw: str) -> str | None:
    """Validate province (11..99), series ([A-Z] or [A-Z][A-Z0-9]), and 4-5 digit serial."""
    if len(prov_raw) != 2 or len(series_raw) not in (1, 2) or len(serial_raw) not in (4, 5):
        return None

    prov = _fix_digits(prov_raw)
    if prov is None:
        return None
    prov_num = int(prov)
    if not (11 <= prov_num <= 99):
        return None

    first_letter = _fix_letter(series_raw[0])
    if first_letter is None:
        return None

    if len(series_raw) == 2:
        second_ch = series_raw[1]
        if not (("A" <= second_ch <= "Z") or second_ch.isdigit()):
            return None
        series = f"{first_letter}{second_ch}"
    else:
        series = first_letter

    serial = _fix_digits(serial_raw)
    if serial is None:
        return None

    if len(serial) == 5:
        return f"{prov}{series}-{serial[:3]}.{serial[3:]}"
    return f"{prov}{series}-{serial}"


def normalize_vn_plate_text(raw_text: str) -> str | None:
    """Parse and normalize a 1-line or 2-line Vietnamese license plate string.

    Examples:
        - ``"51H-123.45"`` -> ``"51H-123.45"``
        - ``"51H\\n123.45"`` -> ``"51H-123.45"``
        - ``"59P1 999.99"`` -> ``"59P1-999.99"``
        - ``"30A-1234"`` -> ``"30A-1234"``
        - ``"61R-012.34"`` -> ``"61R-012.34"``
        - ``"5IH-I23.4S"`` -> ``"51H-123.45"``
        - ``"INVALID TEXT"`` -> ``None``
    """
    if not isinstance(raw_text, str):
        return None

    text = raw_text.strip().upper()
    if not text:
        return None

    # 1) Try explicit split when separators (space, newline, hyphen, slash) are present
    raw_parts = [
        _CLEAN_ALNUM_RE.sub("", part)
        for part in _SPLIT_TOKEN_RE.split(text)
    ]
    parts = [p for p in raw_parts if p]
    if len(parts) == 2:
        prefix, serial_part = parts[0], parts[1]
        if len(prefix) in (3, 4):
            if len(serial_part) in (4, 5):
                return _validate_and_format(prefix[:2], prefix[2:], serial_part)
            return None
    elif len(parts) >= 3:
        if len(parts[0]) in (3, 4):
            serial_part = "".join(parts[1:])
            if len(serial_part) in (4, 5):
                formatted = _validate_and_format(parts[0][:2], parts[0][2:], serial_part)
                if formatted is not None:
                    return formatted
        elif len(parts[0]) == 2 and len(parts[1]) in (1, 2):
            prefix = parts[0] + parts[1]
            serial_part = "".join(parts[2:])
            if len(serial_part) in (4, 5):
                formatted = _validate_and_format(prefix[:2], prefix[2:], serial_part)
                if formatted is not None:
                    return formatted

    # 2) Fallback to compact alphanumeric stream (7, 8, or 9 chars)
    compact = _CLEAN_ALNUM_RE.sub("", text)
    n = len(compact)
    if n < 7 or n > 9:
        return None

    if n == 7:
        # 2-digit province + 1-letter series + 4-digit serial (e.g. 30A1234)
        return _validate_and_format(compact[:2], compact[2:3], compact[3:])

    if n == 9:
        # 2-digit province + 2-char series + 5-digit serial (e.g. 59P199999, 51LD12345)
        return _validate_and_format(compact[:2], compact[2:4], compact[4:])

    # n == 8: could be (2 + 1 + 5, e.g. 51H12345) OR (2 + 2 + 4, e.g. 59P11234 / 51LD1234)
    # Prefer 2-char series when char[3] is a letter not in digit-confusion or forms a known VN series
    cand_series2 = compact[2:4]
    prefer_two_char_series = (
        ("A" <= compact[3] <= "Z")
        and (compact[3] not in _DIGIT_FIX_MAP or cand_series2 in _KNOWN_TWO_LETTER_SERIES)
    )
    if prefer_two_char_series:
        res = _validate_and_format(compact[:2], compact[2:4], compact[4:])
        if res is not None:
            return res
        return _validate_and_format(compact[:2], compact[2:3], compact[3:])

    res = _validate_and_format(compact[:2], compact[2:3], compact[3:])
    if res is not None:
        return res
    return _validate_and_format(compact[:2], compact[2:4], compact[4:])


def _box_y_center(box: Any) -> float:
    try:
        ys = [float(pt[1]) for pt in box]
        return sum(ys) / max(1, len(ys))
    except Exception:
        return 0.0


def _enhance_plate_roi(bgr: np.ndarray) -> np.ndarray:
    """Apply mild CLAHE contrast enhancement on the luminance channel."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


class VNPlateOCR:
    """Thread-safe lazy singleton wrapping ``rapidocr_onnxruntime.RapidOCR``."""

    _default_instance: VNPlateOCR | None = None
    _default_lock = threading.Lock()

    def __init__(self, engine: Any | None = None) -> None:
        self._engine: Any | None = engine
        self._engine_lock = threading.Lock()
        self._engine_failed = False

    @classmethod
    def get_default(cls) -> VNPlateOCR:
        """Return the process-wide lazy ``VNPlateOCR`` singleton."""
        if cls._default_instance is None:
            with cls._default_lock:
                if cls._default_instance is None:
                    cls._default_instance = cls()
        return cls._default_instance

    def _get_engine(self) -> Any | None:
        if self._engine is not None:
            return self._engine
        if self._engine_failed:
            return None
        with self._engine_lock:
            if self._engine is not None:
                return self._engine
            if self._engine_failed:
                return None
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
            except Exception as exc:
                self._engine_failed = True
                logger.warning("Failed to initialize RapidOCR engine: %s", exc)
                return None
        return self._engine

    def extract_plate(
        self,
        vehicle_crop_bgr: np.ndarray,
        *,
        privacy_blur: bool = False,
    ) -> str | None:
        """Extract and normalize a Vietnamese license plate from a vehicle crop.

        Returns ``None`` immediately if ``privacy_blur=True``, OCR is disabled via
        ``VN_TOLL_PLATE_OCR_ENABLED``, or the crop is smaller than 24x24 px.
        """
        if privacy_blur or not is_plate_ocr_enabled():
            return None
        if (
            vehicle_crop_bgr is None
            or not isinstance(vehicle_crop_bgr, np.ndarray)
            or vehicle_crop_bgr.ndim != 3
            or vehicle_crop_bgr.shape[2] != 3
            or vehicle_crop_bgr.size == 0
        ):
            return None

        h, w = vehicle_crop_bgr.shape[:2]
        if h < 24 or w < 24:
            return None

        engine = self._get_engine()
        if engine is None:
            return None

        try:
            # Focus on lower 65% of the vehicle crop where plates sit; fall back to full crop
            roi_y1 = int(h * 0.35)
            roi = vehicle_crop_bgr[roi_y1:, :]
            if roi.shape[0] < 16 or roi.shape[1] < 24:
                roi = vehicle_crop_bgr

            enhanced = _enhance_plate_roi(roi)
            ocr_result, _ = engine(enhanced)
            if not ocr_result:
                return None

            # Collect valid (box, text, score) detections sorted top-to-bottom
            items: list[tuple[float, str, float]] = []
            for entry in ocr_result:
                if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                    continue
                box, text, score = entry[0], entry[1], entry[2]
                text_str = str(text or "").strip()
                if not text_str:
                    continue
                try:
                    conf = float(score)
                except (TypeError, ValueError):
                    conf = 0.0
                items.append((_box_y_center(box), text_str, conf))

            if not items:
                return None

            items.sort(key=lambda it: it[0])

            best_plate: str | None = None
            best_score: float = -1.0

            # Evaluate individual OCR tokens
            for _, text_str, conf in items:
                norm = normalize_vn_plate_text(text_str)
                if norm is not None and conf > best_score:
                    best_plate = norm
                    best_score = conf

            # Evaluate adjacent 2-line merged pairs (top line + bottom line)
            for idx in range(len(items) - 1):
                _, top_text, top_conf = items[idx]
                _, bot_text, bot_conf = items[idx + 1]
                merged_norm = normalize_vn_plate_text(f"{top_text}\n{bot_text}")
                if merged_norm is not None:
                    pair_conf = min(top_conf, bot_conf)
                    if pair_conf > best_score:
                        best_plate = merged_norm
                        best_score = pair_conf

            return best_plate
        except Exception as exc:
            logger.debug("VNPlateOCR.extract_plate suppressed runtime error: %s", exc)
            return None


__all__ = [
    "VNPlateOCR",
    "is_plate_ocr_enabled",
    "normalize_vn_plate_text",
]
