"""Adapter hợp nhất cho 4 họ mô hình nhận diện: YOLO26, RF-DETR, D-FINE, RT-DETRv2.

Hỗ trợ cả hai chế độ vận hành qua cờ `coco_to_vn6`:
- `coco_to_vn6=True`: chạy zero-shot bằng trọng số COCO pretrained (Step 4 prototype).
- `coco_to_vn6=False`: chạy trọng số đã fine-tune trực tiếp 6 lớp VN-6 (Step 5–9).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image

from vn_traffic.config import ModelsConfig, TaxonomyConfig, get_project_root, load_all_configs
from vn_traffic.detectors.base import (
    BaseDetector,
    empty_detections,
    map_coco_detections_to_vn6,
    normalize_detections,
)
from vn_traffic.detectors.onnx_runtime import ONNXEdgeDetector, discover_onnx_weight

logger = logging.getLogger(__name__)
SUPPORTED_INFERENCE_BACKENDS: frozenset[str] = frozenset(
    {"auto", "pytorch", "onnxruntime", "openvino"}
)


def resolve_device(device: str = "auto") -> str:
    """Tự động chọn CUDA (ví dụ RTX 5060 `cu128`) nếu sẵn sàng, ngược lại dùng CPU."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _bgr_to_rgb_pil(frame_bgr: np.ndarray) -> Image.Image:
    """Chuyển đổi an toàn ảnh OpenCV BGR (`H, W, 3`) sang `PIL.Image` RGB."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"frame_bgr phải có shape (H, W, 3), nhận được: {frame_bgr.shape}")
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _coerce_id_to_name(raw_names: Any) -> dict[int, str]:
    """Chuẩn hóa thuộc tính `names` / `id2label` / `class_names` thành `dict[int, str]`."""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    return {}


def _resolve_yolo_weights_path(weights: str) -> str:
    """Đặt file trọng số bare filename (như `yolo26n.pt`) vào `<base>/weights/` để không rác thư mục gốc/notebooks."""
    w_path = Path(weights)
    if w_path.parent == Path(".") and not w_path.is_file():
        base_dir = (
            Path("/kaggle/working")
            if os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
            else get_project_root()
        )
        weights_dir = base_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        return str(weights_dir / w_path.name)
    if w_path.parent != Path("."):
        w_path.parent.mkdir(parents=True, exist_ok=True)
    return weights


def _extract_rfdetr_id_to_name(model: Any, coco_to_vn6: bool) -> dict[int, str]:
    """Trích xuất mapping `{class_id: class_name}` chuẩn xác từ `rfdetr` (hỗ trợ sparse 1-indexed COCO IDs)."""
    from rfdetr.utilities.class_names import COCO_CLASS_NAMES, COCO_CLASSES, prediction_labels

    coco_sparse = {int(k): str(v) for k, v in COCO_CLASSES.items()}
    if hasattr(model, "model"):
        try:
            labels = prediction_labels(model)
            mapping = {int(k): str(v) for k, v in labels.class_id_to_name.items()}
            if coco_to_vn6:
                if mapping.get(1) == "person" or labels.num_classes > len(labels.class_names):
                    return coco_sparse if mapping.get(1) != "person" else mapping
                if list(labels.class_names) == list(COCO_CLASS_NAMES):
                    return coco_sparse
            return mapping
        except Exception:
            pass

    raw_names = getattr(model, "class_names", None)
    if coco_to_vn6:
        if raw_names is None or list(raw_names) == list(COCO_CLASS_NAMES):
            return coco_sparse
    return _coerce_id_to_name(raw_names)


class YOLO26Detector(BaseDetector):
    """Adapter cho họ mô hình Ultralytics YOLO26 (NMS-free speed benchmark)."""

    def __init__(
        self,
        weights: str = "yolo26n.pt",
        device: str = "auto",
        imgsz: int = 640,
        coco_to_vn6: bool = True,
        taxonomy: TaxonomyConfig | None = None,
        model_key: str = "yolo26",
    ) -> None:
        from ultralytics import YOLO

        resolved_weights = _resolve_yolo_weights_path(weights)
        self.model_key = model_key
        self.weights = resolved_weights
        self.device = resolve_device(device)
        self.imgsz = imgsz
        self.coco_to_vn6 = coco_to_vn6
        self.taxonomy = taxonomy or load_all_configs().taxonomy

        self._model = YOLO(resolved_weights)
        self._raw_class_names = _coerce_id_to_name(getattr(self._model, "names", {}))
        self.class_names = (
            dict(self.taxonomy.id_to_name) if coco_to_vn6 else dict(self._raw_class_names)
        )

    def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
        """Suy luận một frame BGR bằng YOLO26 dưới `torch.inference_mode()`."""
        with torch.inference_mode():
            results = self._model.predict(
                source=frame_bgr,
                conf=conf_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        if not results:
            return empty_detections()

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return empty_detections()

        detections = sv.Detections(
            xyxy=boxes.xyxy.detach().cpu().numpy().astype(np.float32),
            confidence=boxes.conf.detach().cpu().numpy().astype(np.float32),
            class_id=boxes.cls.detach().cpu().numpy().astype(np.int64),
        )
        if self.coco_to_vn6:
            return map_coco_detections_to_vn6(detections, self._raw_class_names, self.taxonomy)
        return normalize_detections(detections)


class RFDETRDetector(BaseDetector):
    """Adapter cho họ mô hình RF-DETR (DETR-DINOv2, Apache-2.0)."""

    def __init__(
        self,
        variant: str = "nano",
        pretrain_weights: str | None = None,
        device: str = "auto",
        resolution: int = 640,
        coco_to_vn6: bool = True,
        taxonomy: TaxonomyConfig | None = None,
        model_key: str = "rf_detr",
        num_classes: int | None = None,
    ) -> None:
        from rfdetr import RFDETRNano, RFDETRSmall

        variant_map = {"nano": RFDETRNano, "small": RFDETRSmall}
        variant_norm = variant.strip().lower()
        if variant_norm not in variant_map:
            raise ValueError(
                f"Biến thể RF-DETR không hỗ trợ: '{variant}'. Chọn một trong {sorted(variant_map)}."
            )

        self.model_key = model_key
        self.variant = variant_norm
        self.device = resolve_device(device)
        self.resolution = resolution
        self.coco_to_vn6 = coco_to_vn6
        self.taxonomy = taxonomy or load_all_configs().taxonomy

        init_kwargs: dict[str, Any] = {"device": self.device, "resolution": resolution}
        if pretrain_weights is not None:
            init_kwargs["pretrain_weights"] = pretrain_weights
        resolved_num_classes = num_classes if num_classes is not None else (
            None if coco_to_vn6 else len(self.taxonomy.classes)
        )
        if resolved_num_classes is not None:
            init_kwargs["num_classes"] = resolved_num_classes

        self._model = variant_map[variant_norm](**init_kwargs)
        self._raw_class_names = _extract_rfdetr_id_to_name(self._model, coco_to_vn6=coco_to_vn6)
        self.class_names = (
            dict(self.taxonomy.id_to_name)
            if coco_to_vn6 or not self._raw_class_names
            else dict(self._raw_class_names)
        )

    def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
        """Chuyển BGR -> RGB PIL rồi suy luận RF-DETR dưới `torch.inference_mode()`."""
        pil_rgb = _bgr_to_rgb_pil(frame_bgr)
        with torch.inference_mode():
            raw_out = self._model.predict(pil_rgb, threshold=conf_threshold)

        detections = raw_out[0] if isinstance(raw_out, list) else raw_out
        if detections is None or len(detections) == 0:
            return empty_detections()

        detections = normalize_detections(detections)
        if self.coco_to_vn6:
            return map_coco_detections_to_vn6(detections, self._raw_class_names, self.taxonomy)
        if detections.class_id is not None and self.class_names:
            valid_ids = np.asarray(sorted(self.class_names.keys()), dtype=np.int64)
            keep_mask = np.isin(detections.class_id, valid_ids)
            if not np.all(keep_mask):
                detections = detections[keep_mask]
                if len(detections) == 0:
                    return empty_detections()
                detections = normalize_detections(detections)
        return detections


class HFTransformersDetector(BaseDetector):
    """Adapter dùng chung cho D-FINE (`ustc-community/dfine-*`) và RT-DETRv2 (`PekingU/rtdetr_v2_*`)."""

    def __init__(
        self,
        model_key: str,
        checkpoint_id: str,
        device: str = "auto",
        coco_to_vn6: bool = True,
        taxonomy: TaxonomyConfig | None = None,
    ) -> None:
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.model_key = model_key
        self.checkpoint_id = checkpoint_id
        self.device = resolve_device(device)
        self.coco_to_vn6 = coco_to_vn6
        self.taxonomy = taxonomy or load_all_configs().taxonomy

        # Tắt `use_kernels` trên transformers 5.x để tránh gọi HTTP tới kernels-community mỗi lần eval/train
        try:
            self._processor = AutoImageProcessor.from_pretrained(checkpoint_id, local_files_only=True)
        except OSError:
            self._processor = AutoImageProcessor.from_pretrained(checkpoint_id)

        def _load_hf_model(local_only: bool) -> Any:
            try:
                return AutoModelForObjectDetection.from_pretrained(
                    checkpoint_id,
                    use_kernels=False,
                    local_files_only=local_only,
                )
            except TypeError:
                return AutoModelForObjectDetection.from_pretrained(
                    checkpoint_id,
                    local_files_only=local_only,
                )

        try:
            self._model = _load_hf_model(local_only=True)
        except OSError:
            self._model = _load_hf_model(local_only=False)
        self._model.to(self.device)
        self._model.eval()

        self._raw_class_names = _coerce_id_to_name(getattr(self._model.config, "id2label", {}))
        self.class_names = (
            dict(self.taxonomy.id_to_name) if coco_to_vn6 else dict(self._raw_class_names)
        )

    def predict(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> sv.Detections:
        """Tiền xử lý RGB + suy luận HuggingFace Object Detection + hậu xử lý về `sv.Detections`."""
        pil_rgb = _bgr_to_rgb_pil(frame_bgr)
        inputs = self._processor(images=pil_rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self._model(**inputs)

        target_sizes = torch.tensor(
            [[frame_bgr.shape[0], frame_bgr.shape[1]]],
            device=self.device,
        )
        processed = self._processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=conf_threshold,
        )[0]

        boxes = processed["boxes"].detach().cpu().numpy().astype(np.float32)
        scores = processed["scores"].detach().cpu().numpy().astype(np.float32)
        labels = processed["labels"].detach().cpu().numpy().astype(np.int64)
        if len(boxes) == 0:
            return empty_detections()

        detections = sv.Detections(xyxy=boxes, confidence=scores, class_id=labels)
        if self.coco_to_vn6:
            return map_coco_detections_to_vn6(detections, self._raw_class_names, self.taxonomy)
        return normalize_detections(detections)


def _try_create_onnx_detector(
    *,
    onnx_path: Path,
    model_key: str,
    backend: str,
    device: str,
    imgsz: int,
    coco_to_vn6: bool,
    taxonomy: TaxonomyConfig,
    openvino_precision: str | None,
) -> BaseDetector | None:
    try:
        return ONNXEdgeDetector(
            onnx_path=onnx_path,
            model_key=model_key,
            backend=backend,
            device=device,
            imgsz=imgsz,
            coco_to_vn6=coco_to_vn6,
            taxonomy=taxonomy,
            openvino_precision=openvino_precision,
        )
    except Exception as exc:
        logger.warning(
            "Không thể khởi tạo ONNXEdgeDetector(model_key=%s, backend=%s, path=%s): %s. "
            "Tự động fallback sang PyTorch.",
            model_key,
            backend,
            onnx_path,
            exc,
        )
        return None


def create_detector(
    model_key: str,
    variant: str = "nano",
    weights: str | None = None,
    device: str = "auto",
    imgsz: int | None = None,
    coco_to_vn6: bool = True,
    taxonomy: TaxonomyConfig | None = None,
    models_cfg: ModelsConfig | None = None,
    inference_backend: str = "auto",
) -> BaseDetector:
    """Factory khởi tạo đúng `BaseDetector` cho cả 4 họ mô hình (`yolo26`, `rf_detr`, `d_fine`, `rt_detr_v2`)."""
    if taxonomy is None or models_cfg is None:
        all_cfg = load_all_configs()
        taxonomy = taxonomy or all_cfg.taxonomy
        models_cfg = models_cfg or all_cfg.models

    key = model_key.strip().lower()
    if key not in models_cfg.models:
        raise ValueError(
            f"model_key='{model_key}' không hợp lệ. Chọn một trong {sorted(models_cfg.models)}."
        )

    backend_norm = inference_backend.strip().lower()
    if backend_norm not in SUPPORTED_INFERENCE_BACKENDS:
        raise ValueError(
            f"inference_backend='{inference_backend}' không hợp lệ. "
            f"Chọn một trong {sorted(SUPPORTED_INFERENCE_BACKENDS)}."
        )

    spec = models_cfg.models[key]
    if variant not in spec.variants:
        raise ValueError(
            f"Biến thể '{variant}' không tồn tại cho '{key}'. Chọn một trong {sorted(spec.variants)}."
        )
    variant_spec = spec.variants[variant]
    resolved_imgsz = imgsz if imgsz is not None else variant_spec.input_size
    resolved_dev = resolve_device(device)

    explicit_onnx = bool(weights and Path(weights).suffix.lower() == ".onnx")
    if backend_norm in {"onnxruntime", "openvino"}:
        onnx_path = discover_onnx_weight(key, variant=variant, weights=weights)
        if onnx_path is not None:
            edge_detector = _try_create_onnx_detector(
                onnx_path=onnx_path,
                model_key=key,
                backend=backend_norm,
                device=resolved_dev,
                imgsz=resolved_imgsz,
                coco_to_vn6=coco_to_vn6,
                taxonomy=taxonomy,
                openvino_precision=spec.export.openvino_precision,
            )
            if edge_detector is not None:
                return edge_detector
        else:
            logger.warning(
                "Không tìm thấy trọng số ONNX cho model_key='%s' (variant='%s', backend='%s'). "
                "Fallback về PyTorch.",
                key,
                variant,
                backend_norm,
            )
    elif backend_norm == "auto" and (resolved_dev == "cpu" or explicit_onnx):
        onnx_path = discover_onnx_weight(key, variant=variant, weights=weights)
        if onnx_path is not None:
            auto_backend = "openvino" if resolved_dev == "cpu" else "onnxruntime"
            edge_detector = _try_create_onnx_detector(
                onnx_path=onnx_path,
                model_key=key,
                backend=auto_backend,
                device=resolved_dev,
                imgsz=resolved_imgsz,
                coco_to_vn6=coco_to_vn6,
                taxonomy=taxonomy,
                openvino_precision=spec.export.openvino_precision,
            )
            if edge_detector is not None:
                return edge_detector

    if key == "yolo26":
        return YOLO26Detector(
            weights=weights or variant_spec.checkpoint_id,
            device=device,
            imgsz=resolved_imgsz,
            coco_to_vn6=coco_to_vn6,
            taxonomy=taxonomy,
            model_key=key,
        )
    if key == "rf_detr":
        return RFDETRDetector(
            variant=variant,
            pretrain_weights=weights,
            device=device,
            resolution=resolved_imgsz,
            coco_to_vn6=coco_to_vn6,
            taxonomy=taxonomy,
            model_key=key,
        )
    if key in {"d_fine", "rt_detr_v2"}:
        return HFTransformersDetector(
            model_key=key,
            checkpoint_id=weights or variant_spec.checkpoint_id,
            device=device,
            coco_to_vn6=coco_to_vn6,
            taxonomy=taxonomy,
        )
    raise ValueError(f"Chưa hỗ trợ factory cho model_key='{model_key}'.")
