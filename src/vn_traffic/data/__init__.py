"""Package xử lý dữ liệu Step 3 cho hệ thống nhận diện phương tiện VN-6.

Bao gồm: tải video mẫu & dataset công khai, chuẩn hóa nhãn VN-6,
chia tập không rò rỉ theo camera/clip, xuất YOLO+COCO và kiểm định Golden GT 3 tầng.
"""

from vn_traffic.data.downloader import (
    build_real_frame_bootstrap_dataset,
    download_kaggle_dataset,
    download_roboflow_dataset,
    download_sample_videos,
)
from vn_traffic.data.exporters import export_vn6_coco, export_vn6_yolo
from vn_traffic.data.golden import (
    scaffold_golden_templates,
    validate_tier_a_detection,
    validate_tier_b_mot_burst,
    validate_tier_c_long_count,
)
from vn_traffic.data.harmonizer import (
    CanonicalBox,
    CanonicalSample,
    audit_duplicates,
    compute_file_sha256,
    enforce_source_ratio_cap,
    load_coco_source,
    load_miotcd_localization_source,
    load_yolo_source,
    map_label_to_vn6,
    normalize_label_name,
    sanitize_boxes,
)
from vn_traffic.data.splitter import (
    assert_zero_leakage,
    split_by_camera_clip,
    write_split_manifest,
)

__all__ = [
    "CanonicalBox",
    "CanonicalSample",
    "assert_zero_leakage",
    "audit_duplicates",
    "build_real_frame_bootstrap_dataset",
    "compute_file_sha256",
    "download_kaggle_dataset",
    "download_roboflow_dataset",
    "download_sample_videos",
    "enforce_source_ratio_cap",
    "export_vn6_coco",
    "export_vn6_yolo",
    "load_coco_source",
    "load_miotcd_localization_source",
    "load_yolo_source",
    "map_label_to_vn6",
    "normalize_label_name",
    "sanitize_boxes",
    "scaffold_golden_templates",
    "split_by_camera_clip",
    "validate_tier_a_detection",
    "validate_tier_b_mot_burst",
    "validate_tier_c_long_count",
    "write_split_manifest",
]
