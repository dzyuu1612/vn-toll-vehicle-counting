"""Chuẩn hóa dữ liệu đa nguồn về Taxonomy VN-6, làm sạch box và khống chế tỷ lệ VisDrone."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from pydantic import BaseModel, Field

from vn_traffic.config import TaxonomyConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_FRAME_PATTERN = re.compile(r"^(?P<prefix>.+?)_(?:frame|f)_?(?P<idx>\d+)$", re.IGNORECASE)


class CanonicalBox(BaseModel):
    """Bounding box chuẩn hóa ở hệ tọa độ tương đối `[0, 1]` theo Taxonomy VN-6."""

    class_id: int = Field(ge=0, le=5)
    class_name: str
    x_min: float = Field(ge=0.0, le=1.0)
    y_min: float = Field(ge=0.0, le=1.0)
    x_max: float = Field(ge=0.0, le=1.0)
    y_max: float = Field(ge=0.0, le=1.0)

    def pixel_width(self, width: int) -> float:
        """Chiều rộng box theo pixel."""
        return (self.x_max - self.x_min) * width

    def pixel_height(self, height: int) -> float:
        """Chiều cao box theo pixel."""
        return (self.y_max - self.y_min) * height

    def pixel_area(self, width: int, height: int) -> float:
        """Diện tích box theo pixel^2."""
        return self.pixel_width(width) * self.pixel_height(height)

    def to_yolo_line(self) -> str:
        """Xuất 1 dòng nhãn YOLO: `class_id cx cy w h`."""
        cx = (self.x_min + self.x_max) / 2.0
        cy = (self.y_min + self.y_max) / 2.0
        w = self.x_max - self.x_min
        h = self.y_max - self.y_min
        return f"{self.class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

    def to_coco_bbox(self, width: int, height: int) -> list[float]:
        """Xuất bbox chuẩn COCO `[x_min_px, y_min_px, w_px, h_px]`."""
        x_px = round(self.x_min * width, 2)
        y_px = round(self.y_min * height, 2)
        w_px = round((self.x_max - self.x_min) * width, 2)
        h_px = round((self.y_max - self.y_min) * height, 2)
        return [x_px, y_px, w_px, h_px]


class CanonicalSample(BaseModel):
    """Một mẫu ảnh đã chuẩn hóa đầy đủ metadata chống rò rỉ và nhãn VN-6."""

    sample_id: str
    image_path: Path
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_dataset: str
    camera_id: str
    clip_id: str
    frame_idx: int = Field(ge=0)
    stratum: str = "day_clear"
    image_sha256: str
    boxes: list[CanonicalBox] = Field(default_factory=list)
    is_bootstrap_demo: bool = False


def compute_file_sha256(path: Path) -> str:
    """Tính mã băm SHA-256 của file để phát hiện ảnh trùng lặp giữa các tập."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_label_name(raw_label: str) -> str:
    """Chuẩn hóa tên nhãn thô (lowercase, thay khoảng trắng/gạch ngang bằng `_`)."""
    cleaned = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    return re.sub(r"_+", "_", cleaned).strip("_")


def _resolve_mapping_key(source_dataset: str, taxonomy: TaxonomyConfig) -> str:
    if source_dataset in taxonomy.dataset_mappings:
        return source_dataset
    norm_ds = normalize_label_name(source_dataset)
    if norm_ds.startswith("roboflow_vn") and "roboflow_vn" in taxonomy.dataset_mappings:
        return "roboflow_vn"
    if norm_ds in taxonomy.dataset_mappings:
        return norm_ds
    raise KeyError(
        f"Không tìm thấy bảng ánh xạ cho '{source_dataset}' trong configs/taxonomy_vn6.yaml."
    )


def map_label_to_vn6(
    raw_label: str,
    source_dataset: str,
    taxonomy: TaxonomyConfig,
    audit: dict[str, int] | None = None,
) -> tuple[int, str] | None:
    """Ánh xạ 1 nhãn thô từ dataset nguồn sang `(class_id, vn6_name)` hoặc `None` nếu bỏ qua."""
    mapping_key = _resolve_mapping_key(source_dataset, taxonomy)
    raw_mapping = taxonomy.dataset_mappings[mapping_key]
    normalized_map = {normalize_label_name(k): v for k, v in raw_mapping.items()}
    norm_label = normalize_label_name(raw_label)

    if norm_label in normalized_map:
        target = normalized_map[norm_label]
        if target is None:
            if audit is not None:
                audit["dropped_ignored"] = audit.get("dropped_ignored", 0) + 1
            return None
        return taxonomy.name_to_id[target], target

    if norm_label in taxonomy.name_to_id:
        return taxonomy.name_to_id[norm_label], norm_label

    if audit is not None:
        audit["dropped_unmapped"] = audit.get("dropped_unmapped", 0) + 1
    return None


def sanitize_boxes(
    boxes: list[CanonicalBox],
    width: int,
    height: int,
    min_box_px: float = 6.0,
    tiny_warn_px: float = 16.0,
) -> tuple[list[CanonicalBox], dict[str, int]]:
    """Cắt box vào `[0, 1]`, loại box suy biến/quá nhỏ và ghi nhận cảnh báo box siêu nhỏ."""
    valid_boxes: list[CanonicalBox] = []
    stats = {
        "dropped_invalid_boxes": 0,
        "dropped_tiny_boxes": 0,
        "tiny_box_warnings": 0,
        "tiny_motorbike_warnings": 0,
    }

    for box in boxes:
        x_min = max(0.0, min(1.0, box.x_min))
        y_min = max(0.0, min(1.0, box.y_min))
        x_max = max(0.0, min(1.0, box.x_max))
        y_max = max(0.0, min(1.0, box.y_max))

        if x_max <= x_min or y_max <= y_min:
            stats["dropped_invalid_boxes"] += 1
            continue

        px_w = (x_max - x_min) * width
        px_h = (y_max - y_min) * height
        if px_w < min_box_px or px_h < min_box_px:
            stats["dropped_tiny_boxes"] += 1
            continue

        if min(px_w, px_h) < tiny_warn_px:
            stats["tiny_box_warnings"] += 1
            if box.class_name == "motorbike":
                stats["tiny_motorbike_warnings"] += 1

        valid_boxes.append(
            CanonicalBox(
                class_id=box.class_id,
                class_name=box.class_name,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
            )
        )

    return valid_boxes, stats


def _infer_camera_clip_frame(
    stem: str, source_dataset: str, meta_entry: dict[str, Any] | None = None
) -> tuple[str, str, int, str, bool]:
    if meta_entry:
        return (
            str(meta_entry.get("camera_id", source_dataset)),
            str(meta_entry.get("clip_id", f"{source_dataset}_clip0")),
            int(meta_entry.get("frame_idx", 0)),
            str(meta_entry.get("stratum", "day_clear")),
            bool(meta_entry.get("is_bootstrap_demo", False)),
        )

    match = _FRAME_PATTERN.match(stem)
    if match:
        prefix = match.group("prefix")
        frame_idx = int(match.group("idx"))
        parts = prefix.split("_", maxsplit=1)
        camera_id = parts[0] if len(parts) > 1 else source_dataset
        clip_id = prefix
        return camera_id, clip_id, frame_idx, "day_clear", False

    return source_dataset, stem, 0, "day_clear", False


def _load_optional_metadata(source_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[int, str] | None, bool]:
    meta_path = source_dir / "metadata.json"
    if not meta_path.is_file():
        return {}, None, False

    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    is_bootstrap = bool(raw.get("is_bootstrap_demo", False))
    class_names_raw = raw.get("class_names")
    class_names: dict[int, str] | None = None
    if isinstance(class_names_raw, list):
        class_names = {i: str(name) for i, name in enumerate(class_names_raw)}
    elif isinstance(class_names_raw, dict):
        class_names = {int(k): str(v) for k, v in class_names_raw.items()}

    samples_meta: dict[str, dict[str, Any]] = {}
    raw_samples = raw.get("samples", {})
    if isinstance(raw_samples, dict):
        for k, v in raw_samples.items():
            samples_meta[Path(k).stem] = {**v, "is_bootstrap_demo": v.get("is_bootstrap_demo", is_bootstrap)}
            samples_meta[k] = samples_meta[Path(k).stem]
    elif isinstance(raw_samples, list):
        for item in raw_samples:
            key = str(item.get("filename") or item.get("sample_id") or "")
            if key:
                entry = {**item, "is_bootstrap_demo": item.get("is_bootstrap_demo", is_bootstrap)}
                samples_meta[Path(key).stem] = entry
                samples_meta[key] = entry
    return samples_meta, class_names, is_bootstrap


def _resolve_yolo_class_names(source_dir: Path, taxonomy: TaxonomyConfig, meta_names: dict[int, str] | None) -> dict[int, str]:
    if meta_names is not None:
        return meta_names

    for yaml_name in ("data.yaml", "dataset.yaml"):
        yaml_path = source_dir / yaml_name
        if yaml_path.is_file():
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            names = data.get("names")
            if isinstance(names, list):
                return {i: str(n) for i, n in enumerate(names)}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}

    classes_txt = source_dir / "classes.txt"
    if classes_txt.is_file():
        lines = [ln.strip() for ln in classes_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return {i: name for i, name in enumerate(lines)}

    return dict(taxonomy.id_to_name)


def _find_yolo_image_label_pairs(source_dir: Path) -> list[tuple[Path, Path | None]]:
    pairs: list[tuple[Path, Path | None]] = []
    images_root = source_dir / "images"
    labels_root = source_dir / "labels"

    if images_root.is_dir():
        for img_path in sorted(p for p in images_root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
            rel = img_path.relative_to(images_root)
            lbl_path = (labels_root / rel).with_suffix(".txt")
            pairs.append((img_path, lbl_path if lbl_path.is_file() else None))
        return pairs

    # Hỗ trợ layout Roboflow YOLO: train/images, valid/images, test/images
    for split_dir in sorted(p for p in source_dir.iterdir() if p.is_dir()):
        sub_images = split_dir / "images"
        sub_labels = split_dir / "labels"
        if sub_images.is_dir():
            for img_path in sorted(p for p in sub_images.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
                rel = img_path.relative_to(sub_images)
                lbl_path = (sub_labels / rel).with_suffix(".txt")
                pairs.append((img_path, lbl_path if lbl_path.is_file() else None))

    if pairs:
        return pairs

    for img_path in sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        lbl_path = img_path.with_suffix(".txt")
        pairs.append((img_path, lbl_path if lbl_path.is_file() else None))
    return pairs


def _merge_audit(target: dict[str, int], delta: dict[str, int]) -> None:
    for k, v in delta.items():
        target[k] = target.get(k, 0) + v


def load_yolo_source(
    source_dir: Path,
    source_dataset: str,
    taxonomy: TaxonomyConfig,
    mapping_name: str | None = None,
    default_stratum: str = "day_clear",
    min_box_px: float = 6.0,
) -> tuple[list[CanonicalSample], dict[str, Any]]:
    """Nạp dataset YOLO (`images/` + `labels/` + `data.yaml`/`metadata.json`) về chuẩn VN-6."""
    source_dir = Path(source_dir)
    map_key = mapping_name or source_dataset
    samples_meta, meta_names, dir_is_bootstrap = _load_optional_metadata(source_dir)
    class_names = _resolve_yolo_class_names(source_dir, taxonomy, meta_names)
    pairs = _find_yolo_image_label_pairs(source_dir)

    audit: dict[str, int] = {
        "total_images": len(pairs),
        "dropped_ignored": 0,
        "dropped_unmapped": 0,
        "dropped_invalid_boxes": 0,
        "dropped_tiny_boxes": 0,
        "tiny_box_warnings": 0,
        "tiny_motorbike_warnings": 0,
        "kept_boxes": 0,
    }
    samples: list[CanonicalSample] = []

    for idx, (img_path, lbl_path) in enumerate(pairs):
        with Image.open(img_path) as im:
            width, height = im.size

        raw_boxes: list[CanonicalBox] = []
        if lbl_path is not None and lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    if parts:
                        audit["dropped_invalid_boxes"] += 1
                    continue
                try:
                    src_cls_float = float(parts[0])
                    cx, cy, bw, bh = (
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                except (ValueError, TypeError):
                    audit["dropped_invalid_boxes"] += 1
                    continue

                if not all(math.isfinite(v) for v in (src_cls_float, cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
                    audit["dropped_invalid_boxes"] += 1
                    continue

                src_cls_id = int(src_cls_float)
                raw_name = class_names.get(src_cls_id, str(src_cls_id))
                mapped = map_label_to_vn6(raw_name, map_key, taxonomy, audit=audit)
                if mapped is None:
                    continue
                vn_id, vn_name = mapped
                raw_boxes.append(
                    CanonicalBox(
                        class_id=vn_id,
                        class_name=vn_name,
                        x_min=max(0.0, min(1.0, cx - bw / 2.0)),
                        y_min=max(0.0, min(1.0, cy - bh / 2.0)),
                        x_max=max(0.0, min(1.0, cx + bw / 2.0)),
                        y_max=max(0.0, min(1.0, cy + bh / 2.0)),
                    )
                )

        clean_boxes, box_stats = sanitize_boxes(raw_boxes, width, height, min_box_px=min_box_px)
        _merge_audit(audit, box_stats)
        audit["kept_boxes"] += len(clean_boxes)

        meta_entry = samples_meta.get(img_path.name) or samples_meta.get(img_path.stem)
        cam_id, clip_id, frame_idx, stratum, is_boot = _infer_camera_clip_frame(
            img_path.stem, source_dataset, meta_entry
        )
        if not meta_entry:
            stratum = default_stratum
            is_boot = dir_is_bootstrap

        samples.append(
            CanonicalSample(
                sample_id=f"{source_dataset}_{idx:06d}_{img_path.stem}",
                image_path=img_path.resolve(),
                width=width,
                height=height,
                source_dataset=source_dataset,
                camera_id=cam_id,
                clip_id=clip_id,
                frame_idx=frame_idx,
                stratum=stratum,
                image_sha256=compute_file_sha256(img_path),
                boxes=clean_boxes,
                is_bootstrap_demo=is_boot or dir_is_bootstrap,
            )
        )

    return samples, audit


def load_coco_source(
    coco_json_path: Path,
    images_dir: Path,
    source_dataset: str,
    taxonomy: TaxonomyConfig,
    mapping_name: str | None = None,
    default_stratum: str = "day_clear",
    min_box_px: float = 6.0,
) -> tuple[list[CanonicalSample], dict[str, Any]]:
    """Nạp dataset định dạng COCO JSON về danh sách `CanonicalSample` VN-6."""
    coco_json_path = Path(coco_json_path)
    images_dir = Path(images_dir)
    map_key = mapping_name or source_dataset

    coco_data = json.loads(coco_json_path.read_text(encoding="utf-8"))
    cat_map = {int(c["id"]): str(c["name"]) for c in coco_data.get("categories", [])}

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco_data.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    audit: dict[str, int] = {
        "total_images": len(coco_data.get("images", [])),
        "dropped_ignored": 0,
        "dropped_unmapped": 0,
        "dropped_invalid_boxes": 0,
        "dropped_tiny_boxes": 0,
        "tiny_box_warnings": 0,
        "tiny_motorbike_warnings": 0,
        "kept_boxes": 0,
    }
    samples: list[CanonicalSample] = []

    for idx, img_info in enumerate(coco_data.get("images", [])):
        file_name = str(img_info["file_name"])
        img_path = images_dir / file_name
        if not img_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh COCO: {img_path}")

        width = int(img_info.get("width") or 0)
        height = int(img_info.get("height") or 0)
        if width <= 0 or height <= 0:
            with Image.open(img_path) as im:
                width, height = im.size

        raw_boxes: list[CanonicalBox] = []
        for ann in anns_by_img[int(img_info["id"])]:
            raw_bbox = ann.get("bbox")
            if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                audit["dropped_invalid_boxes"] += 1
                continue
            try:
                bx, by, bw, bh = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            except (ValueError, TypeError):
                audit["dropped_invalid_boxes"] += 1
                continue
            if not all(math.isfinite(v) for v in (bx, by, bw, bh)) or bw <= 0 or bh <= 0:
                audit["dropped_invalid_boxes"] += 1
                continue

            cat_name = cat_map.get(int(ann["category_id"]), str(ann["category_id"]))
            mapped = map_label_to_vn6(cat_name, map_key, taxonomy, audit=audit)
            if mapped is None:
                continue
            vn_id, vn_name = mapped
            raw_boxes.append(
                CanonicalBox(
                    class_id=vn_id,
                    class_name=vn_name,
                    x_min=max(0.0, min(1.0, bx / width)),
                    y_min=max(0.0, min(1.0, by / height)),
                    x_max=max(0.0, min(1.0, (bx + bw) / width)),
                    y_max=max(0.0, min(1.0, (by + bh) / height)),
                )
            )

        clean_boxes, box_stats = sanitize_boxes(raw_boxes, width, height, min_box_px=min_box_px)
        _merge_audit(audit, box_stats)
        audit["kept_boxes"] += len(clean_boxes)

        cam_id, clip_id, frame_idx, stratum, is_boot = _infer_camera_clip_frame(
            img_path.stem, source_dataset, img_info if "camera_id" in img_info or "clip_id" in img_info else None
        )
        stratum = str(img_info.get("stratum", stratum or default_stratum))
        is_boot = bool(img_info.get("is_bootstrap_demo", is_boot))

        samples.append(
            CanonicalSample(
                sample_id=f"{source_dataset}_{idx:06d}_{img_path.stem}",
                image_path=img_path.resolve(),
                width=width,
                height=height,
                source_dataset=source_dataset,
                camera_id=cam_id,
                clip_id=clip_id,
                frame_idx=frame_idx,
                stratum=stratum,
                image_sha256=compute_file_sha256(img_path),
                boxes=clean_boxes,
                is_bootstrap_demo=is_boot,
            )
        )

    return samples, audit


def _find_image_by_id(images_dir: Path, image_id: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        for base in (images_dir, images_dir / "train"):
            cand = base / f"{image_id}{ext}"
            if cand.is_file():
                return cand
    direct = images_dir / image_id
    if direct.is_file():
        return direct
    raise FileNotFoundError(f"Không tìm thấy ảnh MIO-TCD cho image_id='{image_id}' trong {images_dir}")


def load_miotcd_localization_source(
    gt_csv_path: Path,
    images_dir: Path,
    taxonomy: TaxonomyConfig,
    source_dataset: str = "mio_tcd_localization",
    default_stratum: str = "day_clear",
    min_box_px: float = 6.0,
) -> tuple[list[CanonicalSample], dict[str, Any]]:
    """Nạp MIO-TCD Localization (`gt_train.csv`: `image_id,class_name,x1,y1,x2,y2`) sang VN-6."""
    gt_csv_path = Path(gt_csv_path)
    images_dir = Path(images_dir)

    rows_by_img: dict[str, list[tuple[str, str, str, str, str]]] = defaultdict(list)
    with gt_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or len(row) < 6:
                continue
            if row[0].strip().lower() == "image_id" and row[2].strip().lower() in {"x1", "xmin"}:
                continue
            img_id = row[0].strip()
            cls_name = row[1].strip()
            rows_by_img[img_id].append((cls_name, row[2], row[3], row[4], row[5]))

    audit: dict[str, int] = {
        "total_images": len(rows_by_img),
        "dropped_ignored": 0,
        "dropped_unmapped": 0,
        "dropped_invalid_boxes": 0,
        "dropped_tiny_boxes": 0,
        "tiny_box_warnings": 0,
        "tiny_motorbike_warnings": 0,
        "kept_boxes": 0,
    }
    samples: list[CanonicalSample] = []

    for idx, (img_id, ann_rows) in enumerate(sorted(rows_by_img.items())):
        img_path = _find_image_by_id(images_dir, img_id)
        with Image.open(img_path) as im:
            width, height = im.size

        raw_boxes: list[CanonicalBox] = []
        for cls_name, s_x1, s_y1, s_x2, s_y2 in ann_rows:
            try:
                x1, y1, x2, y2 = float(s_x1), float(s_y1), float(s_x2), float(s_y2)
            except (ValueError, TypeError):
                audit["dropped_invalid_boxes"] += 1
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                audit["dropped_invalid_boxes"] += 1
                continue
            mapped = map_label_to_vn6(cls_name, "mio_tcd_localization", taxonomy, audit=audit)
            if mapped is None:
                continue
            vn_id, vn_name = mapped
            raw_boxes.append(
                CanonicalBox(
                    class_id=vn_id,
                    class_name=vn_name,
                    x_min=max(0.0, min(1.0, x1 / width)),
                    y_min=max(0.0, min(1.0, y1 / height)),
                    x_max=max(0.0, min(1.0, x2 / width)),
                    y_max=max(0.0, min(1.0, y2 / height)),
                )
            )

        clean_boxes, box_stats = sanitize_boxes(raw_boxes, width, height, min_box_px=min_box_px)
        _merge_audit(audit, box_stats)
        audit["kept_boxes"] += len(clean_boxes)

        cam_id, clip_id, frame_idx, _, _ = _infer_camera_clip_frame(img_id, source_dataset)
        samples.append(
            CanonicalSample(
                sample_id=f"{source_dataset}_{idx:06d}_{img_id}",
                image_path=img_path.resolve(),
                width=width,
                height=height,
                source_dataset=source_dataset,
                camera_id=cam_id,
                clip_id=clip_id,
                frame_idx=frame_idx,
                stratum=default_stratum,
                image_sha256=compute_file_sha256(img_path),
                boxes=clean_boxes,
                is_bootstrap_demo=False,
            )
        )

    return samples, audit


def enforce_source_ratio_cap(
    samples: list[CanonicalSample],
    capped_source: str = "visdrone",
    max_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[CanonicalSample], dict[str, Any]]:
    """Khống chế tỷ lệ ảnh của `capped_source` <= `max_ratio` theo từng `clip_id` nguyên vẹn."""
    if not (0.0 < max_ratio <= 1.0):
        raise ValueError(f"max_ratio phải nằm trong (0, 1], nhận được: {max_ratio}")

    non_capped = [s for s in samples if s.source_dataset != capped_source]
    capped = [s for s in samples if s.source_dataset == capped_source]

    if not capped:
        return list(samples), {
            "capped_source": capped_source,
            "max_ratio": max_ratio,
            "before_count": 0,
            "after_count": 0,
            "total_after": len(samples),
            "actual_ratio": 0.0,
            "dropped_clips": [],
        }

    if len(non_capped) == 0:
        # Không có mẫu nền từ nguồn khác -> loại toàn bộ để tránh vòng lặp vô hạn và giữ tỷ lệ <= max_ratio
        return [], {
            "capped_source": capped_source,
            "max_ratio": max_ratio,
            "before_count": len(capped),
            "after_count": 0,
            "total_after": 0,
            "actual_ratio": 0.0,
            "dropped_clips": sorted({f"{s.camera_id}:{s.clip_id}" for s in capped}),
            "warning": "Không có mẫu non-capped nên toàn bộ nguồn bị giới hạn được bỏ qua.",
        }

    max_allowed = int((max_ratio * len(non_capped)) / (1.0 - max_ratio) + 1e-9) if max_ratio < 1.0 else len(capped)

    clips: dict[tuple[str, str], list[CanonicalSample]] = defaultdict(list)
    for sample in capped:
        clips[(sample.camera_id, sample.clip_id)].append(sample)

    clip_keys = sorted(clips.keys())
    rng = random.Random(seed)
    rng.shuffle(clip_keys)

    kept_capped: list[CanonicalSample] = []
    dropped_clips: list[str] = []
    for ckey in clip_keys:
        grp = clips[ckey]
        if len(kept_capped) + len(grp) <= max_allowed:
            kept_capped.extend(grp)
        else:
            dropped_clips.append(f"{ckey[0]}:{ckey[1]}")

    merged = non_capped + kept_capped
    total_after = len(merged)
    actual_ratio = (len(kept_capped) / total_after) if total_after > 0 else 0.0

    return merged, {
        "capped_source": capped_source,
        "max_ratio": max_ratio,
        "before_count": len(capped),
        "after_count": len(kept_capped),
        "total_after": total_after,
        "actual_ratio": round(actual_ratio, 6),
        "dropped_clips": sorted(dropped_clips),
    }


def audit_duplicates(
    samples: list[CanonicalSample],
) -> tuple[list[CanonicalSample], dict[str, Any]]:
    """Phát hiện và loại bỏ ảnh trùng SHA-256 trên toàn bộ các clip/nguồn."""
    seen: dict[str, CanonicalSample] = {}
    unique_samples: list[CanonicalSample] = []
    duplicate_records: list[dict[str, str]] = []

    for sample in samples:
        digest = sample.image_sha256
        if digest not in seen:
            seen[digest] = sample
            unique_samples.append(sample)
        else:
            first = seen[digest]
            duplicate_records.append(
                {
                    "sha256": digest,
                    "kept_sample_id": first.sample_id,
                    "kept_group": f"{first.source_dataset}:{first.camera_id}:{first.clip_id}",
                    "dropped_sample_id": sample.sample_id,
                    "dropped_group": f"{sample.source_dataset}:{sample.camera_id}:{sample.clip_id}",
                }
            )

    return unique_samples, {
        "total_before": len(samples),
        "total_after": len(unique_samples),
        "duplicates_removed": len(duplicate_records),
        "duplicate_examples": duplicate_records[:20],
    }
