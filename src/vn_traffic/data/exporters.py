"""Xuất song song 2 định dạng chuẩn: YOLO (`vn6_yolo`) cho YOLO26 và COCO (`vn6_coco` với `valid/`) cho RF-DETR/D-FINE/RT-DETRv2."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import yaml

from vn_traffic.config import TaxonomyConfig
from vn_traffic.data.harmonizer import CanonicalSample


def _safe_filename(sample: CanonicalSample) -> str:
    raw = f"{sample.source_dataset}_{sample.camera_id}_{sample.clip_id}_{sample.sample_id}"
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)
    ext = sample.image_path.suffix.lower() if sample.image_path.suffix else ".jpg"
    return f"{cleaned}{ext}"


def export_vn6_yolo(
    splits: dict[str, list[CanonicalSample]],
    output_dir: Path,
    taxonomy: TaxonomyConfig,
) -> Path:
    """Xuất tập dữ liệu chuẩn YOLO (`images/{train,val,test}`, `labels/{train,val,test}`, `dataset.yaml`)."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for split_name in ("train", "val", "test"):
        img_dir = output_dir / "images" / split_name
        lbl_dir = output_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for sample in splits.get(split_name, []):
            fname = _safe_filename(sample)
            dst_img = img_dir / fname
            dst_lbl = (lbl_dir / fname).with_suffix(".txt")
            shutil.copy2(sample.image_path, dst_img)
            lines = [box.to_yolo_line() for box in sample.boxes]
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    dataset_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(taxonomy.classes),
        "names": taxonomy.id_to_name,
    }
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return output_dir


def export_vn6_coco(
    splits: dict[str, list[CanonicalSample]],
    output_dir: Path,
    taxonomy: TaxonomyConfig,
) -> Path:
    """Xuất tập COCO tương thích 100% Roboflow/RF-DETR (`train/`, `valid/`, `test/` + `_annotations.coco.json`)."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": c.id, "name": c.name, "supercategory": "vehicle"}
        for c in taxonomy.classes
    ]

    split_folder_map = {
        "train": "train",
        "val": "valid",
        "test": "test",
    }

    next_image_id = 1
    next_ann_id = 1

    for src_split, coco_folder in split_folder_map.items():
        split_dir = output_dir / coco_folder
        split_dir.mkdir(parents=True, exist_ok=True)

        images_list = []
        annotations_list = []

        for sample in splits.get(src_split, []):
            fname = _safe_filename(sample)
            shutil.copy2(sample.image_path, split_dir / fname)

            img_id = next_image_id
            next_image_id += 1
            images_list.append(
                {
                    "id": img_id,
                    "file_name": fname,
                    "width": sample.width,
                    "height": sample.height,
                    "source_dataset": sample.source_dataset,
                    "camera_id": sample.camera_id,
                    "clip_id": sample.clip_id,
                    "stratum": sample.stratum,
                    "is_bootstrap_demo": sample.is_bootstrap_demo,
                }
            )

            for box in sample.boxes:
                bx, by, bw, bh = box.to_coco_bbox(sample.width, sample.height)
                if bw <= 0 or bh <= 0:
                    continue
                annotations_list.append(
                    {
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": box.class_id,
                        "bbox": [bx, by, bw, bh],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                        "segmentation": [],
                    }
                )
                next_ann_id += 1

        coco_payload = {
            "info": {
                "description": f"VN-6 Vehicle Counting Dataset ({src_split})",
                "version": taxonomy.version,
            },
            "licenses": [],
            "categories": categories,
            "images": images_list,
            "annotations": annotations_list,
        }
        (split_dir / "_annotations.coco.json").write_text(
            json.dumps(coco_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return output_dir
