"""ONNX Runtime & OpenVINO edge inference adapter for all 4 VN-6 detector families.

Supports:
- ``d_fine``, ``rt_detr_v2``, ``rf_detr`` (DETR-family ``logits``/``labels`` + ``pred_boxes``/``dets``)
- ``yolo26`` (NMS-free ``[1, N, 6]`` or standard Ultralytics ``[1, 4+C, N]`` output)
- ``backend="onnxruntime"`` (CUDAExecutionProvider when CUDA requested & available, else CPUExecutionProvider)
- ``backend="openvino"`` (CPU compiled model, pinning ``INFERENCE_PRECISION_HINT="f32"`` for ``rf_detr``)
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

from vn_traffic.config import TaxonomyConfig, get_project_root, load_all_configs
from vn_traffic.detectors.base import (
    BaseDetector,
    empty_detections,
    map_coco_detections_to_vn6,
    normalize_detections,
)

logger = logging.getLogger(__name__)

SUPPORTED_ONNX_BACKENDS: frozenset[str] = frozenset({"onnxruntime", "openvino"})
DETR_FAMILY_KEYS: frozenset[str] = frozenset({"d_fine", "rt_detr_v2", "rf_detr"})

_IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

# Standard 0-indexed COCO-80 vehicle labels (used when coco_to_vn6=True without explicit names)
_COCO80_VEHICLE_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
}

# Sparse 1-indexed COCO-91 vehicle labels (used by RF-DETR COCO pretrained checkpoints)
_COCO91_SPARSE_VEHICLE_NAMES: dict[int, str] = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    7: "train",
    8: "truck",
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x.astype(np.float32, copy=False), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _resolve_onnx_device(device: str) -> str:
    dev = device.strip().lower()
    if dev == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return dev


def discover_onnx_weight(
    model_key: str,
    variant: str = "nano",
    weights: str | None = None,
    project_root: Path | None = None,
) -> Path | None:
    """Locate a matching ``.onnx`` artifact on disk for ``(model_key, variant, weights)``.

    Search order:
    1. Explicit ``.onnx`` path in ``weights``.
    2. Sibling ``.onnx`` file next to ``weights`` (or inside HF checkpoint directory).
    3. ``<project_root>/weights/onnx_exports/<model_key>_<variant>_640.onnx``.
    4. Wildcards ``<project_root>/weights/onnx_exports/<model_key>_<variant>_*.onnx`` and
       ``<project_root>/weights/onnx_exports/<model_key>*.onnx``.
    """
    key = model_key.strip().lower()
    var = variant.strip().lower()
    root = Path(project_root).resolve() if project_root is not None else get_project_root()

    candidates: list[Path] = []
    if weights:
        raw_w = Path(weights)
        resolved_w = raw_w if raw_w.is_absolute() or raw_w.exists() else (root / raw_w)
        if resolved_w.suffix.lower() == ".onnx":
            candidates.append(resolved_w)
        elif resolved_w.is_file():
            candidates.extend(
                [
                    resolved_w.with_suffix(".onnx"),
                    resolved_w.parent / f"{key}_{var}_640.onnx",
                    resolved_w.parent / f"{key}.onnx",
                ]
            )
        elif resolved_w.is_dir():
            candidates.extend(
                [
                    resolved_w / "model.onnx",
                    resolved_w / f"{key}_{var}_640.onnx",
                    resolved_w.parent / f"{key}_{var}_640.onnx",
                    resolved_w.parent / f"{resolved_w.name}.onnx",
                ]
            )

    exports_dir = root / "weights" / "onnx_exports"
    candidates.append(exports_dir / f"{key}_{var}_640.onnx")
    if exports_dir.is_dir():
        candidates.extend(sorted(exports_dir.glob(f"{key}_{var}_*.onnx")))
        candidates.extend(sorted(exports_dir.glob(f"{key}*.onnx")))

    seen: set[Path] = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file() and resolved.suffix.lower() == ".onnx":
            return resolved
    return None


class ONNXEdgeDetector(BaseDetector):
    """Edge detector executing exported ``.onnx`` models via ONNX Runtime or OpenVINO."""

    def __init__(
        self,
        onnx_path: str | Path,
        model_key: str,
        *,
        backend: str = "onnxruntime",
        device: str = "cpu",
        imgsz: int = 640,
        coco_to_vn6: bool = False,
        taxonomy: TaxonomyConfig | None = None,
        raw_class_names: dict[int, str] | None = None,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        openvino_precision: str | None = None,
        nms_iou_threshold: float = 0.50,
    ) -> None:
        resolved_path = Path(onnx_path).resolve()
        if not resolved_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {resolved_path}")

        backend_norm = backend.strip().lower()
        if backend_norm not in SUPPORTED_ONNX_BACKENDS:
            raise ValueError(
                f"Unsupported ONNX backend '{backend}'. Choose from {sorted(SUPPORTED_ONNX_BACKENDS)}."
            )

        self.onnx_path = resolved_path
        self.model_key = model_key.strip().lower()
        self.backend = backend_norm
        self.device = _resolve_onnx_device(device)
        self.imgsz = int(imgsz)
        self.coco_to_vn6 = bool(coco_to_vn6)
        self.taxonomy = taxonomy or load_all_configs().taxonomy
        self.nms_iou_threshold = float(nms_iou_threshold)

        self._raw_class_names_explicit = dict(raw_class_names) if raw_class_names is not None else None
        self._raw_class_names: dict[int, str] = (
            dict(raw_class_names)
            if raw_class_names is not None
            else (dict(_COCO80_VEHICLE_NAMES) if self.coco_to_vn6 else dict(self.taxonomy.id_to_name))
        )
        self.class_names: dict[int, str] = (
            dict(self.taxonomy.id_to_name) if self.coco_to_vn6 else dict(self._raw_class_names)
        )

        self._input_name: str = ""
        self._input_h: int = self.imgsz
        self._input_w: int = self.imgsz
        self._output_names: list[str] = []
        self._ort_session: Any = None
        self._ort_fetch_names: list[str] | None = None
        self._ov_compiled: Any = None
        self._ov_infer_req: Any = None
        self._ov_output_meta: list[tuple[int, str]] = []
        self._ov_lock = threading.Lock()
        self.precision_hint: str = "default"

        if self.backend == "onnxruntime":
            self._init_onnxruntime(
                intra_op_num_threads=intra_op_num_threads,
                inter_op_num_threads=inter_op_num_threads,
            )
        else:
            self._init_openvino(openvino_precision=openvino_precision)

    def _select_preferred_output_names(self, available: list[str]) -> list[str]:
        """Select minimal required outputs (avoids materializing extra HF intermediate tensors)."""
        avail_set = set(available)
        if self.model_key in DETR_FAMILY_KEYS:
            if {"logits", "pred_boxes"}.issubset(avail_set):
                return ["logits", "pred_boxes"]
            if {"dets", "labels"}.issubset(avail_set):
                return ["dets", "labels"]
            if {"pred_logits", "pred_boxes"}.issubset(avail_set):
                return ["pred_logits", "pred_boxes"]
        elif self.model_key == "yolo26":
            if "output0" in avail_set:
                return ["output0"]
            if available:
                return [available[0]]
        return list(available)

    def _init_onnxruntime(self, *, intra_op_num_threads: int, inter_op_num_threads: int) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(intra_op_num_threads))
        so.inter_op_num_threads = max(1, int(inter_op_num_threads))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail_providers = ort.get_available_providers()
        if self.device.startswith("cuda") and "CUDAExecutionProvider" in avail_providers:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self._ort_session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=providers,
        )
        inp = self._ort_session.get_inputs()[0]
        self._input_name = inp.name
        if len(inp.shape) == 4:
            if isinstance(inp.shape[2], int) and inp.shape[2] > 1:
                self._input_h = int(inp.shape[2])
            if isinstance(inp.shape[3], int) and inp.shape[3] > 1:
                self._input_w = int(inp.shape[3])

        all_out_names = [o.name for o in self._ort_session.get_outputs()]
        self._ort_fetch_names = self._select_preferred_output_names(all_out_names)
        self._output_names = list(self._ort_fetch_names)

    def _init_openvino(self, *, openvino_precision: str | None) -> None:
        import openvino as ov

        core = ov.Core()
        ov_config: dict[str, str] = {}
        requested_prec = (openvino_precision or "").strip().lower()
        if self.model_key == "rf_detr" or requested_prec in {"f32", "fp32", "float32"}:
            ov_config["INFERENCE_PRECISION_HINT"] = "f32"
            self.precision_hint = "f32"

        self._ov_compiled = core.compile_model(str(self.onnx_path), "CPU", config=ov_config)
        self._ov_infer_req = self._ov_compiled.create_infer_request()

        inp_port = self._ov_compiled.input(0)
        partial = inp_port.get_partial_shape()
        if partial.rank.is_static and partial.rank.get_length() == 4:
            if partial[2].is_static and int(partial[2].get_length()) > 1:
                self._input_h = int(partial[2].get_length())
            if partial[3].is_static and int(partial[3].get_length()) > 1:
                self._input_w = int(partial[3].get_length())

        out_meta: list[tuple[int, str]] = []
        for idx, port in enumerate(self._ov_compiled.outputs):
            try:
                name = str(port.get_any_name())
            except Exception:
                names = list(getattr(port, "names", []))
                name = str(names[0]) if names else f"output_{idx}"
            out_meta.append((idx, name))

        preferred = set(self._select_preferred_output_names([name for _, name in out_meta]))
        selected = [(idx, name) for idx, name in out_meta if name in preferred]
        self._ov_output_meta = selected if selected else out_meta
        self._output_names = [name for _, name in self._ov_output_meta]

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, int, int]:
        """Convert BGR uint8 image to NCHW float32 tensor matching model requirements."""
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(
                f"frame_bgr must have shape (H, W, 3), got {None if frame_bgr is None else frame_bgr.shape}"
            )

        orig_h, orig_w = frame_bgr.shape[:2]
        resized = cv2.resize(
            frame_bgr,
            (self._input_w, self._input_h),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        if self.model_key == "rf_detr":
            rgb = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD

        nchw = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(nchw, dtype=np.float32), int(orig_w), int(orig_h)

    def _run_raw(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        if self.backend == "onnxruntime":
            raw_list = self._ort_session.run(self._ort_fetch_names, {self._input_name: tensor})
            return {
                name: np.asarray(arr, dtype=np.float32)
                for name, arr in zip(self._output_names, raw_list, strict=True)
            }

        with self._ov_lock:
            self._ov_infer_req.infer({0: tensor})
            return {
                name: np.asarray(self._ov_infer_req.get_output_tensor(idx).data, dtype=np.float32).copy()
                for idx, name in self._ov_output_meta
            }

    def _resolve_detr_tensors(
        self, outputs: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract ``(logits[Q, C], pred_boxes[Q, 4])`` from DETR-family ONNX outputs."""
        logits: np.ndarray | None = None
        boxes: np.ndarray | None = None

        for key in ("logits", "pred_logits", "labels"):
            if key in outputs:
                logits = outputs[key]
                break
        for key in ("pred_boxes", "dets", "boxes"):
            if key in outputs:
                boxes = outputs[key]
                break

        if logits is None or boxes is None:
            candidates = [arr for arr in outputs.values() if arr.ndim in (2, 3)]
            for arr in candidates:
                if boxes is None and arr.shape[-1] == 4:
                    boxes = arr
                elif logits is None:
                    logits = arr

        if logits is None or boxes is None:
            raise RuntimeError(
                f"Could not locate DETR logits/boxes tensors in ONNX outputs: "
                f"{ {k: tuple(v.shape) for k, v in outputs.items()} }"
            )

        if logits.ndim == 3:
            logits = logits[0]
        if boxes.ndim == 3:
            boxes = boxes[0]
        return logits, boxes

    def _finalize_detections(
        self,
        xyxy: np.ndarray,
        confidence: np.ndarray,
        class_id: np.ndarray,
        num_model_classes: int | None = None,
    ) -> sv.Detections:
        if len(xyxy) == 0:
            return empty_detections()

        detections = sv.Detections(
            xyxy=np.asarray(xyxy, dtype=np.float32).reshape(-1, 4),
            confidence=np.asarray(confidence, dtype=np.float32).reshape(-1),
            class_id=np.asarray(class_id, dtype=np.int64).reshape(-1),
        )

        # If model outputs already match VN-6 (6 classes, or 7 with RF-DETR background slot)
        # and no explicit raw_class_names were supplied, avoid mis-mapping through COCO-80.
        n_vn6 = len(self.taxonomy.classes)
        is_already_vn6 = (
            self._raw_class_names_explicit is None
            and num_model_classes is not None
            and (
                num_model_classes == n_vn6
                or (self.model_key == "rf_detr" and num_model_classes == n_vn6 + 1)
            )
        )

        if self.coco_to_vn6 and not is_already_vn6:
            if self._raw_class_names_explicit is not None:
                coco_map = self._raw_class_names_explicit
            elif self.model_key == "rf_detr" and (num_model_classes or 0) > 80:
                coco_map = _COCO91_SPARSE_VEHICLE_NAMES
            else:
                coco_map = _COCO80_VEHICLE_NAMES
            return map_coco_detections_to_vn6(detections, coco_map, self.taxonomy)

        detections = normalize_detections(detections)
        if detections.class_id is not None and self.class_names:
            valid_ids = np.asarray(sorted(self.class_names.keys()), dtype=np.int64)
            keep_mask = np.isin(detections.class_id, valid_ids)
            if not np.all(keep_mask):
                detections = detections[keep_mask]
                if len(detections) == 0:
                    return empty_detections()
                detections = normalize_detections(detections)
        return detections

    def _postprocess_detr(
        self,
        outputs: dict[str, np.ndarray],
        orig_w: int,
        orig_h: int,
        conf_threshold: float,
    ) -> sv.Detections:
        logits, boxes = self._resolve_detr_tensors(outputs)
        if logits.size == 0 or boxes.size == 0:
            return empty_detections()

        num_classes = int(logits.shape[-1])
        probs = _sigmoid(logits)
        class_ids = np.argmax(probs, axis=-1).astype(np.int64)
        scores = np.max(probs, axis=-1).astype(np.float32)

        keep = scores >= float(conf_threshold)
        if not np.any(keep):
            return empty_detections()

        sel_boxes = boxes[keep]
        sel_scores = scores[keep]
        sel_classes = class_ids[keep]

        cx = sel_boxes[:, 0]
        cy = sel_boxes[:, 1]
        bw = sel_boxes[:, 2]
        bh = sel_boxes[:, 3]

        x1 = np.clip((cx - 0.5 * bw) * orig_w, 0.0, float(orig_w))
        y1 = np.clip((cy - 0.5 * bh) * orig_h, 0.0, float(orig_h))
        x2 = np.clip((cx + 0.5 * bw) * orig_w, 0.0, float(orig_w))
        y2 = np.clip((cy + 0.5 * bh) * orig_h, 0.0, float(orig_h))

        valid = (x2 > x1) & (y2 > y1)
        if not np.any(valid):
            return empty_detections()

        xyxy = np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1).astype(np.float32)
        return self._finalize_detections(
            xyxy=xyxy,
            confidence=sel_scores[valid],
            class_id=sel_classes[valid],
            num_model_classes=num_classes,
        )

    def _postprocess_yolo(
        self,
        outputs: dict[str, np.ndarray],
        orig_w: int,
        orig_h: int,
        conf_threshold: float,
    ) -> sv.Detections:
        raw = next(iter(outputs.values()))
        if raw.ndim == 3:
            raw = raw[0]
        if raw.ndim != 2 or raw.size == 0:
            return empty_detections()

        scale_x = float(orig_w) / float(self._input_w)
        scale_y = float(orig_h) / float(self._input_h)

        # Format A: NMS-free end2end [N, 6] -> (x1, y1, x2, y2, conf, cls)
        if raw.shape[1] == 6 and raw.shape[0] != 6 and raw.shape[0] <= 2000:
            scores = raw[:, 4].astype(np.float32)
            keep = scores >= float(conf_threshold)
            if not np.any(keep):
                return empty_detections()

            sel = raw[keep]
            coords = sel[:, :4].astype(np.float32)
            if float(np.max(coords)) <= 1.5:
                sx, sy = float(orig_w), float(orig_h)
            else:
                sx, sy = scale_x, scale_y

            x1 = np.clip(coords[:, 0] * sx, 0.0, float(orig_w))
            y1 = np.clip(coords[:, 1] * sy, 0.0, float(orig_h))
            x2 = np.clip(coords[:, 2] * sx, 0.0, float(orig_w))
            y2 = np.clip(coords[:, 3] * sy, 0.0, float(orig_h))
            valid = (x2 > x1) & (y2 > y1)
            if not np.any(valid):
                return empty_detections()

            xyxy = np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1).astype(np.float32)
            cls_ids = np.rint(sel[valid, 5]).astype(np.int64)
            return self._finalize_detections(
                xyxy=xyxy,
                confidence=sel[valid, 4].astype(np.float32),
                class_id=cls_ids,
                num_model_classes=None,
            )

        # Format B: Standard Ultralytics [4+C, N] (or already transposed [N, 4+C])
        preds = raw.T if (raw.shape[0] < raw.shape[1] and raw.shape[0] >= 5) else raw
        if preds.shape[1] < 5:
            return empty_detections()

        box_cxcywh = preds[:, :4].astype(np.float32)
        cls_raw = preds[:, 4:].astype(np.float32)
        num_classes = int(cls_raw.shape[1])

        if float(np.min(cls_raw)) < 0.0 or float(np.max(cls_raw)) > 1.0:
            cls_probs = _sigmoid(cls_raw)
        else:
            cls_probs = cls_raw

        class_ids = np.argmax(cls_probs, axis=1).astype(np.int64)
        scores = np.max(cls_probs, axis=1).astype(np.float32)

        keep = scores >= float(conf_threshold)
        if not np.any(keep):
            return empty_detections()

        sel_boxes = box_cxcywh[keep]
        sel_scores = scores[keep]
        sel_classes = class_ids[keep]

        if float(np.max(sel_boxes)) <= 1.5:
            sx, sy = float(orig_w), float(orig_h)
        else:
            sx, sy = scale_x, scale_y

        cx = sel_boxes[:, 0] * sx
        cy = sel_boxes[:, 1] * sy
        bw = sel_boxes[:, 2] * sx
        bh = sel_boxes[:, 3] * sy

        x1 = np.clip(cx - 0.5 * bw, 0.0, float(orig_w))
        y1 = np.clip(cy - 0.5 * bh, 0.0, float(orig_h))
        x2 = np.clip(cx + 0.5 * bw, 0.0, float(orig_w))
        y2 = np.clip(cy + 0.5 * bh, 0.0, float(orig_h))

        valid = (x2 > x1) & (y2 > y1)
        if not np.any(valid):
            return empty_detections()

        x1, y1, x2, y2 = x1[valid], y1[valid], x2[valid], y2[valid]
        sel_scores = sel_scores[valid]
        sel_classes = sel_classes[valid]

        # Class-aware NMS for standard [4+C, N] export head
        xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
        kept_indices: list[int] = []
        for cls_val in np.unique(sel_classes):
            cls_idx = np.where(sel_classes == cls_val)[0]
            bboxes_xywh = [
                [float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2] - xyxy[i, 0]), float(xyxy[i, 3] - xyxy[i, 1])]
                for i in cls_idx
            ]
            cls_scores = [float(sel_scores[i]) for i in cls_idx]
            nms_out = cv2.dnn.NMSBoxes(
                bboxes_xywh,
                cls_scores,
                float(conf_threshold),
                self.nms_iou_threshold,
            )
            if len(nms_out) > 0:
                flat = np.asarray(nms_out, dtype=np.int64).reshape(-1)
                kept_indices.extend(int(cls_idx[j]) for j in flat.tolist())

        if not kept_indices:
            return empty_detections()

        idx_arr = np.asarray(kept_indices, dtype=np.int64)
        return self._finalize_detections(
            xyxy=xyxy[idx_arr],
            confidence=sel_scores[idx_arr],
            class_id=sel_classes[idx_arr],
            num_model_classes=num_classes,
        )

    def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
        """Run edge ONNX/OpenVINO inference on a single BGR frame and return ``sv.Detections``."""
        tensor, orig_w, orig_h = self._preprocess(frame_bgr)
        outputs = self._run_raw(tensor)

        if self.model_key == "yolo26":
            return self._postprocess_yolo(outputs, orig_w, orig_h, conf_threshold)
        return self._postprocess_detr(outputs, orig_w, orig_h, conf_threshold)


__all__ = [
    "DETR_FAMILY_KEYS",
    "ONNXEdgeDetector",
    "SUPPORTED_ONNX_BACKENDS",
    "discover_onnx_weight",
]
