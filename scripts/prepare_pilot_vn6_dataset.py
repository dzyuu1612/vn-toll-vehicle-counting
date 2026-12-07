"""Script tải & chuẩn hóa bộ dữ liệu thật ~3,300+ ảnh đa nguồn VN-6 + nâng cấp Golden Tier A."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pycocotools.coco import COCO
from rfdetr.datasets.coco import _train_split_cat2label

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vn_traffic.config import load_all_configs, load_datasets_config  # noqa: E402
from vn_traffic.data import (  # noqa: E402
    assert_zero_leakage,
    assign_deterministic_strata,
    audit_duplicates,
    build_real_golden_tier_a,
    enforce_source_ratio_cap,
    ensure_tier_b_and_c_golden,
    export_vn6_coco,
    export_vn6_yolo,
    ingest_all_pilot_hf_sources,
    load_pilot_hf_sources,
    run_visual_bbox_sanity_check,
    split_by_camera_clip,
    verify_split_class_coverage,
    write_split_manifest,
)


def main() -> None:
    """Chạy trọn vẹn quy trình ingest -> harmonize -> split -> export -> Golden Tier A."""
    configs = load_all_configs(PROJECT_ROOT)
    ds_cfg = load_datasets_config(PROJECT_ROOT)
    tax = configs.taxonomy

    raw_root = PROJECT_ROOT / "data" / "raw"
    print("1. Ingesting 5 real CC-BY HuggingFace sources into data/raw/ ...")
    ingested_dirs = ingest_all_pilot_hf_sources(raw_root, datasets_cfg=ds_cfg)
    for k, p in ingested_dirs.items():
        print(f"   - {k:20s}: {p}")

    print("2. Loading & harmonizing to VN-6 taxonomy ...")
    raw_samples, source_audits = load_pilot_hf_sources(raw_root, taxonomy=tax, datasets_cfg=ds_cfg)
    print(f"   Total raw samples: {len(raw_samples)}")
    for src, aud in source_audits.items():
        print(
            f"   - {src:20s}: images={aud['total_images']}, kept_boxes={aud['kept_boxes']}, "
            f"ignored={aud['dropped_ignored']}, unmapped={aud['dropped_unmapped']}"
        )

    print("3. Assigning deterministic 5-strata labels & running visual bbox sanity check (3/source) ...")
    stratified_samples, _ = assign_deterministic_strata(raw_samples)
    sanity = run_visual_bbox_sanity_check(stratified_samples, samples_per_source=3)
    print(f"   Sanity check PASS: {sanity['num_samples_checked']} samples across {sanity['sources_checked']}")

    print("4. Deduplicating SHA-256 & capping VisDrone <= 15% ...")
    dedup_samples, dup_report = audit_duplicates(stratified_samples)
    print(f"   Duplicates removed: {dup_report['duplicates_removed']}")

    sp = ds_cfg.split_policy
    harmonized_samples, cap_report = enforce_source_ratio_cap(
        dedup_samples,
        capped_source="visdrone",
        max_ratio=sp.max_visdrone_ratio,
        seed=sp.seed,
    )
    print(f"   VisDrone cap report: {json.dumps(cap_report, ensure_ascii=False)}")
    assert cap_report["actual_ratio"] <= sp.max_visdrone_ratio + 1e-9

    print("5. Splitting zero-leakage (train/val/test) & verifying class coverage ...")
    splits = split_by_camera_clip(
        harmonized_samples,
        train_ratio=sp.train,
        val_ratio=sp.val,
        test_ratio=sp.test,
        seed=sp.seed,
    )
    leak_rep = assert_zero_leakage(splits)
    print(f"   Leakage check PASS: {json.dumps(leak_rep, ensure_ascii=False)}")

    class_counts = verify_split_class_coverage(splits, min_train=80, min_val=15, min_test=15)
    for sp_name, counts in class_counts.items():
        named = {tax.id_to_name[cid]: n for cid, n in counts.items()}
        print(f"   {sp_name:5s} boxes: {named}")

    manifest_paths = write_split_manifest(splits, PROJECT_ROOT / "data" / "manifests")
    print(f"   Manifests written: {manifest_paths}")

    print("6. Exporting vn6_yolo & vn6_coco ...")
    yolo_dir = export_vn6_yolo(splits, PROJECT_ROOT / "data" / "processed" / "vn6_yolo", tax)
    coco_dir = export_vn6_coco(splits, PROJECT_ROOT / "data" / "processed" / "vn6_coco", tax)
    assert _train_split_cat2label(coco_dir) == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    for folder in ("train", "valid", "test"):
        coco_api = COCO(str(coco_dir / folder / "_annotations.coco.json"))
        print(f"   COCO {folder:5s}: images={len(coco_api.imgs)}, anns={len(coco_api.anns)}")
    print(f"   YOLO exported: {yolo_dir}")

    print("7. Building real Golden Tier A (held-out test split only, >= 25/stratum) & validating Tier B/C ...")
    golden_root = PROJECT_ROOT / "data" / "golden"
    tier_a_res = build_real_golden_tier_a(
        splits=splits,
        tier_a_dir=golden_root / "tier_a_detection",
        taxonomy=tax,
        forbidden_prelabel_models=ds_cfg.golden_spec.forbidden_prelabel_models,
        per_stratum=30,
        min_per_stratum=25,
    )
    tier_bc_res = ensure_tier_b_and_c_golden(
        golden_root=golden_root,
        taxonomy=tax,
        min_fps=ds_cfg.golden_spec.tier_b_mot_burst.min_fps,
        bucket_minutes=ds_cfg.golden_spec.tier_c_long_count.bucket_minutes,
    )
    print(f"   Golden Tier A PASS: images={tier_a_res['num_images']}, strata={tier_a_res['stratum_counts']}")
    print(f"   Golden Tier B PASS: clips={tier_bc_res['tier_b']['num_clips']}, fps={tier_bc_res['tier_b']['min_clip_fps']}")
    print(f"   Golden Tier C PASS: events={tier_bc_res['tier_c']['total_events']}")


if __name__ == "__main__":
    main()
