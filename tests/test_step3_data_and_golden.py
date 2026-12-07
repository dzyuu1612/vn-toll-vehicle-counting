"""Unit tests cho Step 3: VN-6 Harmonization, Zero-Leakage Split, YOLO+COCO Export, Downloader & Golden 3-Tier GT."""

from __future__ import annotations

import csv
import json
import shutil
import stat
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import requests
import yaml
from PIL import Image
from pycocotools.coco import COCO
from rfdetr.datasets.coco import _train_split_cat2label

from vn_traffic.config import get_project_root, load_all_configs, load_datasets_config
from vn_traffic.data import (
    CanonicalBox,
    CanonicalSample,
    assert_zero_leakage,
    audit_duplicates,
    build_real_frame_bootstrap_dataset,
    compute_file_sha256,
    download_kaggle_dataset,
    download_roboflow_dataset,
    enforce_source_ratio_cap,
    export_vn6_coco,
    export_vn6_yolo,
    load_coco_source,
    load_miotcd_localization_source,
    load_yolo_source,
    map_label_to_vn6,
    sanitize_boxes,
    scaffold_golden_templates,
    split_by_camera_clip,
    validate_tier_a_detection,
    validate_tier_b_mot_burst,
    validate_tier_c_long_count,
    write_split_manifest,
)
from vn_traffic.data.downloader import _safe_extract_zip


@pytest.fixture(scope="module")
def configs():
    root = get_project_root()
    return load_all_configs(root), load_datasets_config(root)


def _make_dummy_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    Image.fromarray(arr).save(path, format="JPEG", quality=90)
    return path


def test_datasets_config_and_taxonomy_mappings_loaded(configs) -> None:
    proj_cfg, ds_cfg = configs
    tax = proj_cfg.taxonomy
    assert set(ds_cfg.public_sources.keys()) == {
        "roboflow_vn_traffic",
        "roboflow_vn_cantho",
        "roboflow_vn_mixed",
        "uit_vinadeves22",
        "mio_tcd_localization",
        "ua_detrac",
        "visdrone",
    }
    assert ds_cfg.public_sources["visdrone"].max_ratio == 0.15
    assert ds_cfg.split_policy.max_visdrone_ratio == 0.15
    assert ds_cfg.golden_spec.tier_b_mot_burst.min_fps == 15.0
    assert set(ds_cfg.golden_spec.forbidden_prelabel_models) == {
        "rf_detr",
        "d_fine",
        "rt_detr_v2",
        "yolo26",
    }
    assert "roboflow_vn" in tax.dataset_mappings
    assert "uit_vinadeves22" in tax.dataset_mappings


def test_vn6_label_mapping_variants_and_audit(configs) -> None:
    proj_cfg, _ = configs
    tax = proj_cfg.taxonomy
    audit: dict[str, int] = {}

    assert map_label_to_vn6("Xe May", "roboflow_vn", tax, audit) == (0, "motorbike")
    assert map_label_to_vn6("xe-ba-gac", "roboflow_vn", tax, audit) == (0, "motorbike")
    assert map_label_to_vn6("xe_dap", "uit_vinadeves22", tax, audit) == (1, "bicycle")
    assert map_label_to_vn6("pickup_truck", "roboflow_vn", tax, audit) == (2, "car")
    assert map_label_to_vn6("xe_khach", "uit_vinadeves22", tax, audit) == (3, "bus")
    assert map_label_to_vn6("xe_tai", "roboflow_vn", tax, audit) == (4, "truck")
    assert map_label_to_vn6("articulated_truck", "mio_tcd_localization", tax, audit) == (5, "container_trailer")
    assert map_label_to_vn6("dau_keo", "roboflow_vn", tax, audit) == (5, "container_trailer")
    assert map_label_to_vn6("tricycle", "visdrone", tax, audit) == (0, "motorbike")
    assert map_label_to_vn6("pedestrian", "visdrone", tax, audit) is None
    assert map_label_to_vn6("Person", "roboflow_vn", tax, audit) is None
    assert map_label_to_vn6("unknown_ufo", "roboflow_vn", tax, audit) is None
    assert audit["dropped_ignored"] == 2
    assert audit["dropped_unmapped"] == 1


def test_sanitize_boxes_and_tiny_motorbike_warning() -> None:
    boxes = [
        CanonicalBox(class_id=0, class_name="motorbike", x_min=0.1, y_min=0.1, x_max=0.13, y_max=0.14),  # 9.6x9.6px -> tiny warn (<16)
        CanonicalBox(class_id=2, class_name="car", x_min=0.2, y_min=0.2, x_max=0.21, y_max=0.21),  # 3.2x2.4px -> dropped (<6)
        CanonicalBox(class_id=4, class_name="truck", x_min=0.5, y_min=0.5, x_max=0.5, y_max=0.6),  # degenerate -> dropped
    ]
    cleaned, stats = sanitize_boxes(boxes, width=320, height=240, min_box_px=6.0, tiny_warn_px=16.0)
    assert len(cleaned) == 1
    assert cleaned[0].class_name == "motorbike"
    assert stats["dropped_invalid_boxes"] == 1
    assert stats["dropped_tiny_boxes"] == 1
    assert stats["tiny_motorbike_warnings"] == 1


def test_loaders_yolo_coco_and_miotcd(tmp_path: Path, configs) -> None:
    proj_cfg, _ = configs
    tax = proj_cfg.taxonomy

    # 1) YOLO source
    yolo_dir = tmp_path / "yolo_src"
    img_y = _make_dummy_image(yolo_dir / "images" / "camA_clip1_frame_0001.jpg", (10, 20, 30))
    (yolo_dir / "labels").mkdir(parents=True)
    (yolo_dir / "labels" / "camA_clip1_frame_0001.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    (yolo_dir / "data.yaml").write_text(yaml.safe_dump({"names": ["xe_may", "person"]}), encoding="utf-8")

    y_samples, y_audit = load_yolo_source(yolo_dir, "roboflow_vn_traffic", tax, mapping_name="roboflow_vn")
    assert len(y_samples) == 1
    assert y_samples[0].camera_id == "camA"
    assert y_samples[0].clip_id == "camA_clip1"
    assert y_samples[0].frame_idx == 1
    assert [b.class_name for b in y_samples[0].boxes] == ["motorbike"]
    assert y_audit["dropped_ignored"] == 1

    # 2) COCO source
    coco_dir = tmp_path / "coco_src"
    _make_dummy_image(coco_dir / "images" / "c1_f002.jpg", (40, 50, 60))
    coco_payload = {
        "categories": [{"id": 10, "name": "pickup"}, {"id": 11, "name": "dau_keo"}],
        "images": [{"id": 1, "file_name": "c1_f002.jpg", "width": 320, "height": 240, "camera_id": "camC", "clip_id": "clipC"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [10, 20, 60, 40]},
            {"id": 2, "image_id": 1, "category_id": 11, "bbox": [100, 50, 120, 80]},
        ],
    }
    coco_json = coco_dir / "ann.coco.json"
    coco_json.write_text(json.dumps(coco_payload), encoding="utf-8")
    c_samples, _ = load_coco_source(coco_json, coco_dir / "images", "uit_vinadeves22", tax)
    assert len(c_samples) == 1
    assert [b.class_name for b in c_samples[0].boxes] == ["car", "container_trailer"]

    # 3) MIO-TCD Localization source
    mio_dir = tmp_path / "mio_src"
    _make_dummy_image(mio_dir / "images" / "00001234.jpg", (70, 80, 90))
    gt_csv = mio_dir / "gt_train.csv"
    gt_csv.write_text("00001234,articulated_truck,20,30,180,150\n00001234,pedestrian,5,5,25,45\n", encoding="utf-8")
    m_samples, m_audit = load_miotcd_localization_source(gt_csv, mio_dir / "images", tax)
    assert len(m_samples) == 1
    assert [b.class_name for b in m_samples[0].boxes] == ["container_trailer"]
    assert m_audit["dropped_ignored"] == 1
    assert img_y.is_file()


def test_visdrone_cap_by_clip_and_edge_cases(tmp_path: Path) -> None:
    samples: list[CanonicalSample] = []
    # 17 non-visdrone images + 10 visdrone images across 5 clips (2 each) -> max allowed ~3, so 1 clip (2 images) fits (2/19 = 10.5% <= 15%)
    for i in range(17):
        img = _make_dummy_image(tmp_path / f"vn_{i}.jpg", (i * 10 % 250, 10, 20))
        samples.append(
            CanonicalSample(
                sample_id=f"vn_{i}",
                image_path=img,
                width=320,
                height=240,
                source_dataset="roboflow_vn_traffic",
                camera_id=f"cam_{i % 3}",
                clip_id=f"clip_{i % 3}",
                frame_idx=i,
                image_sha256=compute_file_sha256(img),
                boxes=[],
            )
        )
    for c_idx in range(5):
        for j in range(2):
            img = _make_dummy_image(tmp_path / f"vis_{c_idx}_{j}.jpg", (200, c_idx * 30, j * 50))
            samples.append(
                CanonicalSample(
                    sample_id=f"vis_{c_idx}_{j}",
                    image_path=img,
                    width=320,
                    height=240,
                    source_dataset="visdrone",
                    camera_id="drone_cam",
                    clip_id=f"vis_clip_{c_idx}",
                    frame_idx=j,
                    image_sha256=compute_file_sha256(img),
                    boxes=[],
                )
            )

    capped, report = enforce_source_ratio_cap(samples, capped_source="visdrone", max_ratio=0.15, seed=42)
    assert report["actual_ratio"] <= 0.15
    # Kiểm tra không cắt đôi bất kỳ clip nào của visdrone
    kept_vis_clips = {s.clip_id for s in capped if s.source_dataset == "visdrone"}
    for cid in kept_vis_clips:
        assert sum(1 for s in capped if s.clip_id == cid) == 2

    # Edge case: chỉ có visdrone (non_capped == 0) -> không treo vòng lặp, trả về rỗng an toàn
    only_vis = [s for s in samples if s.source_dataset == "visdrone"]
    empty_res, empty_rep = enforce_source_ratio_cap(only_vis, capped_source="visdrone", max_ratio=0.15)
    assert empty_res == []
    assert empty_rep["actual_ratio"] == 0.0


def test_zero_leakage_split_rare_class_spread_and_exports(tmp_path: Path, configs) -> None:
    proj_cfg, _ = configs
    tax = proj_cfg.taxonomy

    samples: list[CanonicalSample] = []
    # Tạo 6 clip riêng biệt; tất cả đều có motorbike/car, và 4 clip có lớp hiếm container_trailer
    for clip_i in range(6):
        for f_i in range(4):
            img = _make_dummy_image(tmp_path / "src" / f"c{clip_i}_f{f_i}.jpg", (clip_i * 35 + f_i * 5, 60, 90))
            boxes = [
                CanonicalBox(class_id=0, class_name="motorbike", x_min=0.1, y_min=0.2, x_max=0.2, y_max=0.35),
                CanonicalBox(class_id=2, class_name="car", x_min=0.3, y_min=0.3, x_max=0.5, y_max=0.55),
                CanonicalBox(class_id=1, class_name="bicycle", x_min=0.6, y_min=0.2, x_max=0.7, y_max=0.35),
                CanonicalBox(class_id=3, class_name="bus", x_min=0.1, y_min=0.6, x_max=0.35, y_max=0.85),
                CanonicalBox(class_id=4, class_name="truck", x_min=0.45, y_min=0.6, x_max=0.7, y_max=0.85),
            ]
            if clip_i < 4:
                boxes.append(
                    CanonicalBox(class_id=5, class_name="container_trailer", x_min=0.72, y_min=0.55, x_max=0.95, y_max=0.85)
                )
            samples.append(
                CanonicalSample(
                    sample_id=f"s_{clip_i}_{f_i}",
                    image_path=img,
                    width=320,
                    height=240,
                    source_dataset="roboflow_vn_traffic",
                    camera_id=f"cam_{clip_i}",
                    clip_id=f"clip_{clip_i}",
                    frame_idx=f_i,
                    image_sha256=compute_file_sha256(img),
                    boxes=boxes,
                )
            )

    splits = split_by_camera_clip(samples, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    leak_rep = assert_zero_leakage(splits)
    assert leak_rep["zero_group_overlap"] is True
    assert leak_rep["zero_hash_overlap"] is True

    # Lớp hiếm container_trailer phải xuất hiện ở cả train, val và test
    for sp_name in ("train", "val", "test"):
        assert any(b.class_name == "container_trailer" for s in splits[sp_name] for b in s.boxes)

    # Kiểm tra audit_duplicates phát hiện ảnh trùng SHA-256
    dup_clone = samples[0].model_copy(update={"sample_id": "dup_clone", "camera_id": "cam_other", "clip_id": "clip_other"})
    deduped, dup_info = audit_duplicates(samples + [dup_clone])
    assert len(deduped) == len(samples)
    assert dup_info["duplicates_removed"] == 1

    # Negative test: rò rỉ nhóm camera/clip
    bad_splits = {"train": list(splits["train"]), "val": list(splits["val"]) + [splits["train"][0]], "test": list(splits["test"])}
    with pytest.raises(ValueError, match="RÒ RỈ"):
        assert_zero_leakage(bad_splits)

    # Negative test: rò rỉ SHA-256 khác group
    bad_hash_splits = {"train": list(splits["train"]), "val": list(splits["val"]) + [dup_clone], "test": list(splits["test"])}
    with pytest.raises(ValueError, match="SHA-256"):
        assert_zero_leakage(bad_hash_splits)

    # Export manifest, YOLO và COCO (layout valid/ cho RF-DETR)
    manifest_paths = write_split_manifest(splits, tmp_path / "interim")
    assert manifest_paths["json"].is_file()
    assert manifest_paths["csv"].is_file()

    yolo_out = export_vn6_yolo(splits, tmp_path / "vn6_yolo", tax)
    yolo_cfg = yaml.safe_load((yolo_out / "dataset.yaml").read_text(encoding="utf-8"))
    assert yolo_cfg["nc"] == 6
    assert yolo_cfg["names"][5] == "container_trailer"
    assert (yolo_out / "images" / "val").is_dir()

    coco_out = export_vn6_coco(splits, tmp_path / "vn6_coco", tax)
    for folder in ("train", "valid", "test"):
        ann_file = coco_out / folder / "_annotations.coco.json"
        assert ann_file.is_file()
        coco_api = COCO(str(ann_file))
        assert [c["id"] for c in coco_api.loadCats(coco_api.getCatIds())] == [0, 1, 2, 3, 4, 5]
    # Kiểm chứng 1-1 với helper của RF-DETR
    assert _train_split_cat2label(coco_out) == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


def test_downloader_zip_slip_missing_key_and_bootstrap(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ROBOFLOW_API_KEY"):
        download_roboflow_dataset("ws", "proj", 1, tmp_path / "rf_out")

    # Zip-slip protection test
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside_evil.txt", "pwned")
    with pytest.raises(ValueError, match="Zip-Slip"):
        _safe_extract_zip(evil_zip, tmp_path / "extract_here")

    # Bootstrap từ video mp4 thật (synthetic 24 frames)
    vid_path = tmp_path / "tiny_traffic.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for i in range(24):
        frame = np.full((240, 320, 3), (i * 8 % 255, 100, 140), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    boot_dir = build_real_frame_bootstrap_dataset(vid_path, tmp_path / "bootstrap", num_frames=12, seed=42)
    manifest = json.loads((boot_dir / "bootstrap_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_mode"] == "bootstrap_demo"
    assert manifest["is_bootstrap_demo"] is True
    rf_meta = json.loads((boot_dir / "roboflow_vn_traffic" / "metadata.json").read_text(encoding="utf-8"))
    assert rf_meta["is_bootstrap_demo"] is True


def test_golden_3tier_validation_pass_and_negative_cases(tmp_path: Path, configs) -> None:
    proj_cfg, ds_cfg = configs
    tax = proj_cfg.taxonomy
    golden_spec = ds_cfg.golden_spec

    golden_dir = tmp_path / "golden_dryrun"
    paths = scaffold_golden_templates(golden_dir, video_path=None)

    res_a = validate_tier_a_detection(
        paths["tier_a"],
        taxonomy=tax,
        forbidden_prelabel_models=golden_spec.forbidden_prelabel_models,
        expected_strata=golden_spec.strata,
        min_images_per_stratum=golden_spec.tier_a_detection.min_images_per_stratum,
    )
    assert res_a["valid"] is True
    assert res_a["num_images"] == 10

    res_b = validate_tier_b_mot_burst(paths["tier_b"], min_fps=golden_spec.tier_b_mot_burst.min_fps)
    assert res_b["valid"] is True
    assert res_b["min_clip_fps"] >= 15.0

    res_c = validate_tier_c_long_count(paths["tier_c"], taxonomy=tax)
    assert res_c["valid"] is True
    assert res_c["total_events"] == res_c["total_bucket_count"]

    # Negative Tier A: biased prelabel_model ("RF-DETR" / "yolo26")
    bad_a = tmp_path / "bad_a"
    shutil.copytree(paths["tier_a"], bad_a)
    meta = json.loads((bad_a / "metadata.json").read_text(encoding="utf-8"))
    meta["prelabel_model"] = "RF-DETR"
    (bad_a / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="BLIND QC"):
        validate_tier_a_detection(bad_a, tax, golden_spec.forbidden_prelabel_models)

    # Negative Tier B: FPS < 15.0
    bad_b = tmp_path / "bad_b"
    shutil.copytree(paths["tier_b"], bad_b)
    man_b = json.loads((bad_b / "clips_manifest.json").read_text(encoding="utf-8"))
    man_b["clips"][0]["fps"] = 10.0
    (bad_b / "clips_manifest.json").write_text(json.dumps(man_b), encoding="utf-8")
    with pytest.raises(ValueError, match="15.0 FPS"):
        validate_tier_b_mot_burst(bad_b, min_fps=15.0)

    # Negative Tier B: duplicate (frame, id)
    bad_b_dup = tmp_path / "bad_b_dup"
    shutil.copytree(paths["tier_b"], bad_b_dup)
    gt_file = bad_b_dup / "burst_day_01_gt.txt"
    with gt_file.open("a", encoding="utf-8") as fh:
        fh.write("10,2,150,240,64,48,1,2,0.95\n")
    with pytest.raises(ValueError, match="TRÙNG KHÓA"):
        validate_tier_b_mot_burst(bad_b_dup, min_fps=15.0)

    # Negative Tier C: event vs bucket mismatch
    bad_c = tmp_path / "bad_c"
    shutil.copytree(paths["tier_c"], bad_c)
    bk_path = bad_c / "buckets_5m_gt.csv"
    rows = list(csv.reader(bk_path.open("r", encoding="utf-8")))
    rows[1][5] = "99"
    with bk_path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    with pytest.raises(ValueError, match="LỆCH TỔNG ĐẾM"):
        validate_tier_c_long_count(bad_c, tax)


def test_step3_notebooks_valid_nbformat() -> None:
    root = get_project_root()
    for nb_name in (
        "01_data_audit_and_vn_harmonization.ipynb",
        "02_golden_dataset_validation_and_eda.ipynb",
    ):
        nb_path = root / "notebooks" / nb_name
        assert nb_path.is_file()
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert data["nbformat_minor"] == 5
        assert len(data["cells"]) >= 8


def test_security_and_edge_case_regressions(tmp_path: Path, monkeypatch, configs) -> None:
    proj_cfg, ds_cfg = configs
    tax = proj_cfg.taxonomy
    golden_spec = ds_cfg.golden_spec

    # 1) Roboflow RequestException không bao giờ làm lộ api_key hay query URL
    secret_key = "rf_super_secret_token_999"

    def _boom(*args, **kwargs):
        raise requests.ConnectionError(f"Failed connecting to https://api.roboflow.com?api_key={secret_key}")

    monkeypatch.setattr(requests, "get", _boom)
    with pytest.raises(RuntimeError) as exc_info:
        download_roboflow_dataset("ws", "proj", 1, tmp_path / "rf", api_key=secret_key)
    assert secret_key not in str(exc_info.value)
    assert "api_key=" not in str(exc_info.value)

    # 2) Kaggle slug injection rejection
    with pytest.raises(ValueError, match="slug"):
        download_kaggle_dataset("bad/slug; rm -rf /", tmp_path / "kg")

    # 3) Zip-slip symlink and Windows drive letter rejection
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("link_to_etc")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        _safe_extract_zip(sym_zip, tmp_path / "out_sym")

    drv_zip = tmp_path / "drive.zip"
    with zipfile.ZipFile(drv_zip, "w") as zf:
        zf.writestr("C:evil.txt", "bad")
    with pytest.raises(ValueError, match="drive letter"):
        _safe_extract_zip(drv_zip, tmp_path / "out_drv")

    # 4) NaN/Inf/malformed YOLO row không bị clamp lặng lẽ về 1.0
    yolo_bad = tmp_path / "yolo_nan"
    _make_dummy_image(yolo_bad / "images" / "cam1_clip1_frame_0001.jpg", (50, 60, 70))
    (yolo_bad / "labels").mkdir(parents=True)
    (yolo_bad / "labels" / "cam1_clip1_frame_0001.txt").write_text(
        "0 nan 0.5 0.2 0.2\n0 0.5 inf 0.2 0.2\n0 badfloat 0.5 0.2 0.2\n0 0.5 0.5 0.3 0.3\n",
        encoding="utf-8",
    )
    (yolo_bad / "data.yaml").write_text(yaml.safe_dump({"names": ["car"]}), encoding="utf-8")
    y_samples, y_audit = load_yolo_source(yolo_bad, "roboflow_vn_traffic", tax, mapping_name="roboflow_vn")
    assert len(y_samples[0].boxes) == 1
    assert y_audit["dropped_invalid_boxes"] == 3

    # 5) VisDrone cap nhóm theo (camera_id, clip_id): cùng clip_id ở 2 camera khác nhau là 2 nhóm riêng
    cap_samples: list[CanonicalSample] = []
    for i in range(17):
        img = _make_dummy_image(tmp_path / "cap" / f"vn_{i}.jpg", (i * 12 % 250, 20, 30))
        cap_samples.append(
            CanonicalSample(
                sample_id=f"vn_{i}",
                image_path=img,
                width=320,
                height=240,
                source_dataset="roboflow_vn_traffic",
                camera_id="cam_vn",
                clip_id=f"clip_{i}",
                frame_idx=i,
                image_sha256=compute_file_sha256(img),
                boxes=[],
            )
        )
    for cam in ("drone_A", "drone_B"):
        for j in range(2):
            img = _make_dummy_image(tmp_path / "cap" / f"vis_{cam}_{j}.jpg", (180, 30 if cam == "drone_A" else 90, j * 40))
            cap_samples.append(
                CanonicalSample(
                    sample_id=f"vis_{cam}_{j}",
                    image_path=img,
                    width=320,
                    height=240,
                    source_dataset="visdrone",
                    camera_id=cam,
                    clip_id="shared_clip_name",
                    frame_idx=j,
                    image_sha256=compute_file_sha256(img),
                    boxes=[],
                )
            )
    capped, cap_rep = enforce_source_ratio_cap(cap_samples, capped_source="visdrone", max_ratio=0.15, seed=42)
    assert cap_rep["after_count"] == 2
    assert len({s.camera_id for s in capped if s.source_dataset == "visdrone"}) == 1

    # 6) Golden Tier A: các biến thể model bị cấm ("YOLO26s", "rf-detr-nano", "d-fine-s", "rt-detr-v2-l") đều bị chặn
    golden_dir = tmp_path / "golden_reg"
    paths = scaffold_golden_templates(golden_dir, video_path=None)
    for bad_model in ("YOLO26s", "rf-detr-nano", "d-fine-s", "rt-detr-v2-l"):
        bad_a = tmp_path / f"bad_a_{bad_model}"
        shutil.copytree(paths["tier_a"], bad_a)
        meta = json.loads((bad_a / "metadata.json").read_text(encoding="utf-8"))
        meta["prelabel_model"] = bad_model
        (bad_a / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="BLIND QC"):
            validate_tier_a_detection(bad_a, tax, golden_spec.forbidden_prelabel_models)

    # 7) Golden Tier B: bb_left < 0 và CSV rỗng đều bị chặn
    bad_b_neg = tmp_path / "bad_b_neg"
    shutil.copytree(paths["tier_b"], bad_b_neg)
    (bad_b_neg / "burst_day_01_gt.txt").write_text("1,1,-5,10,40,40,1,2,0.9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="không được âm"):
        validate_tier_b_mot_burst(bad_b_neg, min_fps=15.0)

    bad_b_empty = tmp_path / "bad_b_empty"
    shutil.copytree(paths["tier_b"], bad_b_empty)
    (bad_b_empty / "burst_day_01_gt.txt").write_text("frame,id,bb_left,bb_top,bb_width,bb_height,conf,class_id,visibility\n", encoding="utf-8")
    with pytest.raises(ValueError, match="không có dòng dữ liệu"):
        validate_tier_b_mot_burst(bad_b_empty, min_fps=15.0)

    # 8) Golden Tier C: lệch phân bổ 5-min bucket (tổng video vẫn bằng nhau!) & timestamp không phải ISO UTC
    bad_c_bucket = tmp_path / "bad_c_bucket"
    shutil.copytree(paths["tier_c"], bad_c_bucket)
    # long_day_01 có 1 car ở bucket 0 (110000ms) và 1 car ở bucket 1 (315000ms) -> tổng=2.
    # Cố tình gộp cả 2 car vào bucket 08:00:00Z và đặt 08:05:00Z = 0 -> tổng vẫn=2 nhưng sai lệch từng bucket!
    bk_path = bad_c_bucket / "buckets_5m_gt.csv"
    rows = list(csv.reader(bk_path.open("r", encoding="utf-8")))
    for r in rows[1:]:
        if r[0] == "long_day_01" and r[4] == "car" and r[1].endswith("08:00:00Z"):
            r[5] = "2"
        elif r[0] == "long_day_01" and r[4] == "car" and r[1].endswith("08:05:00Z"):
            r[5] = "0"
    with bk_path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    with pytest.raises(ValueError, match="BUCKET 5 PHÚT"):
        validate_tier_c_long_count(bad_c_bucket, tax)

    bad_c_iso = tmp_path / "bad_c_iso"
    shutil.copytree(paths["tier_c"], bad_c_iso)
    bk_iso = bad_c_iso / "buckets_5m_gt.csv"
    rows_iso = list(csv.reader(bk_iso.open("r", encoding="utf-8")))
    rows_iso[1][1] = "not-a-timestamp"
    with bk_iso.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows_iso)
    with pytest.raises(ValueError, match="ISO-8601"):
        validate_tier_c_long_count(bad_c_iso, tax)
