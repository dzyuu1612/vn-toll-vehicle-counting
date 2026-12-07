"""Chia tập Train/Val/Test không rò rỉ theo `(source_dataset, camera_id, clip_id)` và kiểm định SHA-256."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from vn_traffic.data.harmonizer import CanonicalSample

GroupKey = tuple[str, str, str]


def split_by_camera_clip(
    samples: list[CanonicalSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[CanonicalSample]]:
    """Chia tập dữ liệu theo nhóm nguyên vẹn `(source_dataset, camera_id, clip_id)` có cân bằng lớp hiếm."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Tổng train_ratio + val_ratio + test_ratio phải bằng 1.0.")

    if not samples:
        return {"train": [], "val": [], "test": []}

    groups: dict[GroupKey, list[CanonicalSample]] = defaultdict(list)
    global_cls_counts: Counter[int] = Counter()
    for sample in samples:
        key: GroupKey = (sample.source_dataset, sample.camera_id, sample.clip_id)
        groups[key].append(sample)
        for box in sample.boxes:
            global_cls_counts[box.class_id] += 1

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    def _group_priority(gk: GroupKey) -> tuple[int, int]:
        grp_classes = {b.class_id for s in groups[gk] for b in s.boxes}
        rarest_global = min((global_cls_counts[c] for c in grp_classes), default=10**9)
        return (rarest_global, -len(groups[gk]))

    # Nhóm chứa lớp hiếm được xếp trước để rải đều sang train/val/test
    ordered_keys = sorted(group_keys, key=_group_priority)

    total_images = len(samples)
    targets = {
        "train": total_images * train_ratio,
        "val": total_images * val_ratio,
        "test": total_images * test_ratio,
    }
    split_names = ("train", "val", "test")
    splits: dict[str, list[CanonicalSample]] = {k: [] for k in split_names}
    split_counts: dict[str, int] = {k: 0 for k in split_names}
    split_cls_counts: dict[str, Counter[int]] = {k: Counter() for k in split_names}
    split_groups_count: dict[str, int] = {k: 0 for k in split_names}

    for gk in ordered_keys:
        grp_samples = groups[gk]
        grp_cls = Counter(b.class_id for s in grp_samples for b in s.boxes)

        def _score_split(sp: str, grp_cls: Counter[int] = grp_cls) -> tuple[int, float, float]:
            # 1) Nếu còn split rỗng khi có >= 3 nhóm, ưu tiên lấp đầy mỗi split ít nhất 1 nhóm
            empty_bonus = 1 if (len(ordered_keys) >= 3 and split_groups_count[sp] == 0) else 0
            # 2) Thưởng mạnh nếu nhóm bổ sung lớp đang thiếu ở split `sp` (ưu tiên lớp hiếm hơn)
            missing_cls_bonus = sum(
                10.0 / max(1, global_cls_counts[c])
                for c in grp_cls
                if split_cls_counts[sp][c] == 0
            )
            # 3) Độ thiếu hụt tương đối so với tỷ lệ mục tiêu 70/15/15
            deficit = (targets[sp] - split_counts[sp]) / max(1.0, targets[sp])
            return (empty_bonus, round(missing_cls_bonus, 6), deficit)

        best_split = max(split_names, key=_score_split)
        splits[best_split].extend(grp_samples)
        split_counts[best_split] += len(grp_samples)
        split_cls_counts[best_split].update(grp_cls)
        split_groups_count[best_split] += 1

    return splits


def assert_zero_leakage(splits: dict[str, list[CanonicalSample]]) -> dict[str, Any]:
    """Kiểm định cứng: 0 giao cắt `(source_dataset, camera_id, clip_id)` và 0 trùng `image_sha256` giữa các split."""
    split_names = list(splits.keys())
    groups_by_split: dict[str, set[GroupKey]] = {}
    hashes_by_split: dict[str, set[str]] = {}

    for sp in split_names:
        groups_by_split[sp] = {(s.source_dataset, s.camera_id, s.clip_id) for s in splits[sp]}
        hashes_by_split[sp] = {s.image_sha256 for s in splits[sp]}

    for i, sp_a in enumerate(split_names):
        for sp_b in split_names[i + 1 :]:
            group_overlap = groups_by_split[sp_a] & groups_by_split[sp_b]
            if group_overlap:
                sample_bad = sorted(group_overlap)[:5]
                raise ValueError(
                    f"RÒ RỈ NHÓM CAMERA/CLIP giữa '{sp_a}' và '{sp_b}': {sample_bad}"
                )
            hash_overlap = hashes_by_split[sp_a] & hashes_by_split[sp_b]
            if hash_overlap:
                sample_bad_h = sorted(hash_overlap)[:5]
                raise ValueError(
                    f"RÒ RỈ ẢNH TRÙNG SHA-256 giữa '{sp_a}' và '{sp_b}': {sample_bad_h}"
                )

    return {
        "zero_group_overlap": True,
        "zero_hash_overlap": True,
        "split_groups": {sp: len(groups_by_split[sp]) for sp in split_names},
        "split_images": {sp: len(splits[sp]) for sp in split_names},
        "total_images": sum(len(splits[sp]) for sp in split_names),
    }


def write_split_manifest(
    splits: dict[str, list[CanonicalSample]],
    manifest_dir: Path,
) -> dict[str, Path]:
    """Ghi `split_manifest.json` và `split_manifest.csv` phục vụ truy vết chống rò rỉ."""
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for split_name, split_samples in splits.items():
        for s in split_samples:
            rows.append(
                {
                    "split": split_name,
                    "sample_id": s.sample_id,
                    "source_dataset": s.source_dataset,
                    "camera_id": s.camera_id,
                    "clip_id": s.clip_id,
                    "frame_idx": s.frame_idx,
                    "stratum": s.stratum,
                    "width": s.width,
                    "height": s.height,
                    "num_boxes": len(s.boxes),
                    "image_sha256": s.image_sha256,
                    "image_path": str(s.image_path),
                    "is_bootstrap_demo": s.is_bootstrap_demo,
                }
            )

    json_path = manifest_dir / "split_manifest.json"
    csv_path = manifest_dir / "split_manifest.csv"

    json_path.write_text(
        json.dumps({"total_samples": len(rows), "samples": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    fieldnames = [
        "split",
        "sample_id",
        "source_dataset",
        "camera_id",
        "clip_id",
        "frame_idx",
        "stratum",
        "width",
        "height",
        "num_boxes",
        "image_sha256",
        "image_path",
        "is_bootstrap_demo",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {"json": json_path, "csv": csv_path}
