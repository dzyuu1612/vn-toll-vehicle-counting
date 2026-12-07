"""Core shared package cho hệ thống nhận diện, theo dõi và đếm xe Việt Nam.

Package `vn_traffic` là nguồn chân lý duy nhất (Single Source of Truth) dùng chung
giữa bước nghiên cứu/huấn luyện (Notebooks), đánh giá (Evaluation), và phục vụ
thực tế (FastAPI Backend / Video Worker) nhằm loại bỏ Training-Serving Skew.
"""

from vn_traffic.config import (
    DatasetsConfig,
    ProjectConfigs,
    detect_hardware_profile,
    get_project_root,
    load_all_configs,
    load_datasets_config,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "DatasetsConfig",
    "ProjectConfigs",
    "detect_hardware_profile",
    "get_project_root",
    "load_all_configs",
    "load_datasets_config",
]
