"""Schema cấu hình Pydantic v2 và hàm nạp cấu hình chuẩn cho `vn-toll-vehicle-counting`.

Tất cả file YAML trong `configs/` đều được validate chặt chẽ khi khởi động để
phát hiện sớm sai lệch lớp nhãn, bản quyền mô hình hoặc bất bình đẳng batch size.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# 1. Taxonomy VN-6 Schema (configs/taxonomy_vn6.yaml)
# ---------------------------------------------------------------------------
class TaxonomyClass(BaseModel):
    """Định nghĩa một lớp phương tiện trong chuẩn VN-6."""

    id: int = Field(ge=0)
    name: str
    vi_name: str
    description: str


class TaxonomyPolicy(BaseModel):
    """Quy tắc chuẩn hóa nhãn cho trường hợp biên đặc thù Việt Nam."""

    enabled: bool = True
    rule: str


class TaxonomyConfig(BaseModel):
    """Cấu hình toàn bộ taxonomy 6 lớp phương tiện & ánh xạ từ public datasets."""

    version: str
    taxonomy_name: str
    classes: list[TaxonomyClass]
    policies: dict[str, TaxonomyPolicy]
    dataset_mappings: dict[str, dict[str, str | None]]

    @model_validator(mode="after")
    def validate_contiguous_six_classes(self) -> TaxonomyConfig:
        """Đảm bảo đúng 6 lớp có ID liên tục từ 0 đến 5 và mapping trỏ đúng tên lớp."""
        ids = [c.id for c in self.classes]
        if ids != [0, 1, 2, 3, 4, 5]:
            raise ValueError(f"Taxonomy classes phải có ID liên tục [0..5], nhận được: {ids}")

        valid_names = {c.name for c in self.classes}
        for ds_name, mapping in self.dataset_mappings.items():
            for src_cls, dst_cls in mapping.items():
                if dst_cls is not None and dst_cls not in valid_names:
                    raise ValueError(
                        f"Mapping '{ds_name}.{src_cls}' trỏ tới lớp không hợp lệ '{dst_cls}'."
                    )
        return self

    @property
    def id_to_name(self) -> dict[int, str]:
        """Trả về dictionary ánh xạ ID -> tên tiếng Anh chuẩn."""
        return {c.id: c.name for c in self.classes}

    @property
    def name_to_id(self) -> dict[str, int]:
        """Trả về dictionary ánh xạ tên tiếng Anh chuẩn -> ID."""
        return {c.name: c.id for c in self.classes}


# ---------------------------------------------------------------------------
# 2. 4-Way Models Schema (configs/models_4way.yaml)
# ---------------------------------------------------------------------------
class ModelVariant(BaseModel):
    """Thông tin một biến thể kích thước (nano / small) của mô hình."""

    checkpoint_id: str
    input_size: int = Field(gt=0)


class ModelExportSpec(BaseModel):
    """Thông số xuất ONNX / OpenVINO / TensorRT cho mô hình."""

    onnx_opset: int = Field(ge=11)
    openvino_precision: str
    openvino_note: str
    tensorrt_supported: bool = True


class ModelSpec(BaseModel):
    """Đặc tả đầy đủ của 1 họ mô hình trong benchmark 4-way."""

    key: str
    display_name: str
    family: str
    repo_url: str
    license: str
    commercial_safe: bool
    commercial_note: str
    pip_package: str
    variants: dict[str, ModelVariant]
    export: ModelExportSpec


class ModelsConfig(BaseModel):
    """Danh sách 4 họ mô hình chuẩn benchmark."""

    version: str
    models: dict[str, ModelSpec]

    @model_validator(mode="after")
    def validate_four_expected_models(self) -> ModelsConfig:
        """Khóa đúng 4 họ mô hình đã thống nhất ở Step 1."""
        expected = {"rf_detr", "d_fine", "rt_detr_v2", "yolo26"}
        actual = set(self.models.keys())
        if actual != expected:
            raise ValueError(f"Cần đúng 4 mô hình {sorted(expected)}, nhận được: {sorted(actual)}")
        return self


# ---------------------------------------------------------------------------
# 3. Hardware Parity & Fair Training Schema (configs/hardware_profiles.yaml)
# ---------------------------------------------------------------------------
class PerModelBatch(BaseModel):
    """Cấu hình micro-batch và gradient accumulation cho từng mô hình."""

    micro_batch_size: int = Field(gt=0)
    grad_accum_steps: int = Field(gt=0)


class FairTrainingSpec(BaseModel):
    """Siêu tham số huấn luyện chung bất biến giữa các môi trường phần cứng."""

    seed: int = 42
    epochs: int = Field(gt=0)
    smoke_epochs: int = Field(gt=0)
    patience: int = Field(gt=0)
    imgsz: int = Field(gt=0)
    high_res_sweep: int = Field(gt=0)
    effective_batch_size: int = Field(gt=0)
    optimizer: str
    lr_scheduler: str
    notes: str = ""


class HardwareProfile(BaseModel):
    """Hồ sơ phần cứng GPU (Local RTX 5060 cu128 hoặc Kaggle T4 x2)."""

    name: str
    environment: str
    distributed_mode: str = "single_gpu"
    gpu_name: str
    compute_capability: str
    cuda_toolkit: str
    avoid_gpus: list[str] = Field(default_factory=list)
    num_gpus: int = Field(gt=0)
    vram_gb_per_gpu: int = Field(gt=0)
    precision: str
    num_workers: int = Field(ge=0)
    pin_memory: bool = True
    per_model_batch: dict[str, PerModelBatch]

    def effective_batch_for(self, model_key: str) -> int:
        """Tính effective batch size thực tế: micro_batch * grad_accum * num_gpus."""
        cfg = self.per_model_batch[model_key]
        return cfg.micro_batch_size * cfg.grad_accum_steps * self.num_gpus


class CpuInferenceSpec(BaseModel):
    """Thông số benchmark suy luận CPU batch=1."""

    cpu_name: str
    batch_size: int = 1
    intra_op_num_threads: int = Field(gt=0)
    inter_op_num_threads: int = Field(gt=0)
    runtimes: list[str]
    notes: str = ""


class HardwareConfig(BaseModel):
    """Cấu hình phần cứng tổng hợp kèm kiểm định công bằng effective_batch_size."""

    version: str
    fair_training_spec: FairTrainingSpec
    profiles: dict[str, HardwareProfile]
    cpu_inference_i7: CpuInferenceSpec

    @model_validator(mode="after")
    def validate_effective_batch_parity(self) -> HardwareConfig:
        """Kiểm tra mọi mô hình trên mọi GPU profile đều đạt đúng effective_batch_size."""
        target = self.fair_training_spec.effective_batch_size
        for profile_name, profile in self.profiles.items():
            for model_key in profile.per_model_batch:
                eff = profile.effective_batch_for(model_key)
                if eff != target:
                    raise ValueError(
                        f"Sai lệch parity ở profile='{profile_name}', model='{model_key}': "
                        f"effective_batch_size={eff} != {target}"
                    )
        return self


# ---------------------------------------------------------------------------
# 4. Station & Tracking Schema (configs/station_default.yaml)
# ---------------------------------------------------------------------------
class VirtualLoopConfig(BaseModel):
    """Tọa độ 2 cổng (Entry Gate & Exit Gate) cho Two-Gate State Machine."""

    direction_name: str
    entry_line: list[list[int]] = Field(min_length=2, max_length=2)
    exit_line: list[list[int]] = Field(min_length=2, max_length=2)


class CountingConfig(BaseModel):
    """Tham số chống đếm trùng và ổn định nhãn trực tuyến."""

    spatial_suppression_radius_px: float = Field(gt=0)
    spatial_suppression_window_s: float = Field(gt=0)
    causal_vote_window_frames: int = Field(gt=0)
    lock_class_at_entry_gate: bool = True
    bidirectional: bool = True
    outbound_direction_name: str = "outbound_south_to_north"
    max_dwell_s: float = Field(default=60.0, gt=0)
    state_ttl_s: float = Field(default=90.0, gt=0)
    container_merge_iou_thresh: float = Field(default=0.20, ge=0.0, le=1.0)
    container_merge_containment_thresh: float = Field(default=0.35, ge=0.0, le=1.0)
    container_merge_gap_ratio: float = Field(default=0.15, ge=0.0, le=1.0)


class TrackerConfig(BaseModel):
    """Siêu tham số cố định cho `trackers.ByteTrackTracker` (Apache-2.0)."""

    type: str = "trackers.ByteTrackTracker"
    lost_track_buffer: int = Field(ge=0)
    frame_rate: float = Field(gt=0)
    track_activation_threshold: float = Field(ge=0.0, le=1.0)
    minimum_consecutive_frames: int = Field(ge=1)
    minimum_iou_threshold: float = Field(ge=0.0, le=1.0)
    high_conf_det_threshold: float = Field(ge=0.0, le=1.0)

    def to_bytetrack_kwargs(self) -> dict[str, Any]:
        """Trả về dict tham số khớp 1-1 với constructor `trackers.ByteTrackTracker`."""
        return {
            "lost_track_buffer": self.lost_track_buffer,
            "frame_rate": self.frame_rate,
            "track_activation_threshold": self.track_activation_threshold,
            "minimum_consecutive_frames": self.minimum_consecutive_frames,
            "minimum_iou_threshold": self.minimum_iou_threshold,
            "high_conf_det_threshold": self.high_conf_det_threshold,
        }


class StationConfig(BaseModel):
    """Cấu hình hoàn chỉnh cho một camera/trạm đếm xe."""

    version: str
    station_id: str
    camera_id: str
    fps_nominal: float = Field(gt=0)
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
    virtual_loop: VirtualLoopConfig
    counting: CountingConfig
    tracker: TrackerConfig


class ProjectConfigs(BaseModel):
    """Gói toàn bộ 4 cấu hình đã validate của dự án."""

    root_dir: Path
    taxonomy: TaxonomyConfig
    models: ModelsConfig
    hardware: HardwareConfig
    station: StationConfig


# ---------------------------------------------------------------------------
# 4b. Datasets Registry & Golden 3-Tier Spec (configs/datasets_vn.yaml)
# ---------------------------------------------------------------------------
class PublicSourceSpec(BaseModel):
    """Đặc tả một nguồn dữ liệu công khai (Roboflow / Kaggle / Local drop-in)."""

    source_type: str
    priority: str
    weight: float = Field(default=1.0, gt=0.0)
    taxonomy_mapping: str
    local_dir: str
    workspace: str | None = None
    project: str | None = None
    version: int | None = None
    export_format: str = "yolov8"
    slug: str | None = None
    portal: str | None = None
    max_ratio: float | None = Field(default=None, gt=0.0, le=1.0)
    note: str = ""


class SampleVideosSpec(BaseModel):
    """Cấu hình tải video giao thông mẫu từ `supervision.assets`."""

    output_dir: str
    assets: dict[str, str]


class SplitPolicySpec(BaseModel):
    """Chính sách chia dữ liệu không rò rỉ theo `(source_dataset, camera_id, clip_id)`."""

    train: float = Field(gt=0.0, lt=1.0)
    val: float = Field(gt=0.0, lt=1.0)
    test: float = Field(gt=0.0, lt=1.0)
    seed: int = 42
    group_by: list[str]
    max_visdrone_ratio: float = Field(default=0.15, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_split_sum(self) -> SplitPolicySpec:
        """Đảm bảo tổng train + val + test bằng 1.0."""
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Tổng train+val+test phải bằng 1.0, nhận được: {total:.6f}")
        return self


class TierADetectionSpec(BaseModel):
    """Đặc tả Tầng A (Detection tĩnh) của Golden Ground-Truth."""

    min_images_per_stratum: int = Field(ge=1)
    format: str


class TierBMotBurstSpec(BaseModel):
    """Đặc tả Tầng B (Track-Burst >= 15 FPS) của Golden Ground-Truth."""

    min_fps: float = Field(gt=0.0)
    recommended_clip_sec: list[int] = Field(min_length=2, max_length=2)
    format: str


class TierCLongCountSpec(BaseModel):
    """Đặc tả Tầng C (Long-Clip đếm xe 5-15 phút) của Golden Ground-Truth."""

    recommended_clip_min: list[int] = Field(min_length=2, max_length=2)
    bucket_minutes: int = Field(ge=1)
    time_basis: str


class GoldenSpec(BaseModel):
    """Đặc tả toàn bộ bộ kiểm thử Golden Ground-Truth 3 tầng."""

    strata: list[str] = Field(min_length=1)
    forbidden_prelabel_models: list[str] = Field(min_length=1)
    tier_a_detection: TierADetectionSpec
    tier_b_mot_burst: TierBMotBurstSpec
    tier_c_long_count: TierCLongCountSpec


class DatasetsConfig(BaseModel):
    """Cấu hình đăng ký nguồn dữ liệu Việt Nam & Golden Ground-Truth 3 tầng."""

    version: str
    public_sources: dict[str, PublicSourceSpec]
    pilot_hf_sources: dict[str, Any] = Field(default_factory=dict)
    sample_videos: SampleVideosSpec
    split_policy: SplitPolicySpec
    golden_spec: GoldenSpec


# ---------------------------------------------------------------------------
# 4c. 3 Training Recipes Schema (configs/training_recipes.yaml)
# ---------------------------------------------------------------------------
class DetrRecipeSpec(BaseModel):
    """Siêu tham số huấn luyện dành riêng cho họ DETR (RF-DETR, D-FINE, RT-DETRv2)."""

    lr: float = Field(gt=0.0)
    lr_backbone: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    warmup_epochs: int = Field(ge=0)
    lr_scheduler: str = "cosine"
    max_grad_norm: float = Field(gt=0.0)
    use_ema: bool = True
    ema_decay: float = Field(gt=0.0, lt=1.0)
    drop_path: float = Field(ge=0.0, lt=1.0)
    freeze_backbone_epochs: int = Field(ge=0)
    aug_profile: str


class YoloRecipeSpec(BaseModel):
    """Siêu tham số huấn luyện dành riêng cho họ YOLO (YOLO26 Ultralytics)."""

    lr0: float = Field(gt=0.0)
    lrf: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    warmup_epochs: float = Field(ge=0.0)
    cos_lr: bool = True
    freeze_layers: int = Field(ge=0)
    mosaic: float = Field(ge=0.0, le=1.0)
    mixup: float = Field(ge=0.0, le=1.0)
    hsv_h: float = Field(ge=0.0, le=1.0)
    hsv_s: float = Field(ge=0.0, le=1.0)
    hsv_v: float = Field(ge=0.0, le=1.0)


class TrainingRecipeSpec(BaseModel):
    """Đặc tả hoàn chỉnh của một Cách Train (Training Recipe)."""

    recipe_id: str
    vi_title: str
    description: str
    full_seeds: list[int] = Field(min_length=1)
    smoke_seeds: list[int] = Field(min_length=1)
    imgsz: int = Field(gt=0)
    rfdetr_resolution: int = Field(gt=0)
    high_res_max: int | None = Field(default=None, gt=0)
    detr_family: DetrRecipeSpec
    yolo_family: YoloRecipeSpec
    conf_sweep: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_recipe_constraints(self) -> TrainingRecipeSpec:
        """Kiểm tra chia hết cho 32 (RF-DETR windowed attention) và ngưỡng confidence hợp lệ."""
        if self.rfdetr_resolution % 32 != 0:
            raise ValueError(
                f"Recipe '{self.recipe_id}': rfdetr_resolution={self.rfdetr_resolution} "
                f"phải chia hết cho 32."
            )
        if self.imgsz % 32 != 0:
            raise ValueError(f"Recipe '{self.recipe_id}': imgsz={self.imgsz} phải chia hết cho 32.")
        for conf in self.conf_sweep:
            if not (0.0 < conf < 1.0):
                raise ValueError(
                    f"Recipe '{self.recipe_id}': ngưỡng confidence={conf} phải nằm trong (0, 1)."
                )
        return self


class TrainingRecipesConfig(BaseModel):
    """Cấu hình toàn bộ 3 Training Recipes (Multi-Seed, Multi-LR, Multi-Threshold)."""

    version: str
    recipes: dict[str, TrainingRecipeSpec]

    @model_validator(mode="after")
    def validate_expected_recipes(self) -> TrainingRecipesConfig:
        """Đảm bảo có đủ 3 recipe chuẩn và key khớp `recipe_id`."""
        expected = {
            "recipe_a_baseline_balanced",
            "recipe_b_small_obj_vn_dense",
            "recipe_c_fast_regularized_edge",
        }
        actual = set(self.recipes.keys())
        if actual != expected:
            raise ValueError(
                f"Cần đúng 3 training recipes {sorted(expected)}, nhận được: {sorted(actual)}"
            )
        for key, spec in self.recipes.items():
            if spec.recipe_id != key:
                raise ValueError(f"Recipe key '{key}' không khớp recipe_id='{spec.recipe_id}'.")
        return self


# ---------------------------------------------------------------------------
# 5. Helper Functions
# ---------------------------------------------------------------------------
def get_project_root(start_path: Path | None = None) -> Path:
    """Tìm thư mục gốc dự án dựa trên `configs/taxonomy_vn6.yaml` hoặc `pyproject.toml`."""
    candidates = [
        (start_path or Path(__file__)).resolve(),
        Path.cwd().resolve(),
    ]
    for base in candidates:
        cur = base if base.is_dir() else base.parent
        for parent in (cur, *cur.parents):
            if (parent / "configs" / "taxonomy_vn6.yaml").is_file() or (
                parent / "pyproject.toml"
            ).is_file():
                return parent
    raise FileNotFoundError(
        "Không tìm thấy thư mục gốc dự án chứa `configs/taxonomy_vn6.yaml` hoặc `pyproject.toml`."
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"File YAML không hợp lệ (cần mapping ở root): {path}")
    return data


def load_all_configs(root: Path | None = None) -> ProjectConfigs:
    """Nạp và validate toàn bộ 4 file cấu hình trong `configs/`."""
    project_root = Path(root).resolve() if root is not None else get_project_root()
    cfg_dir = project_root / "configs"

    taxonomy = TaxonomyConfig.model_validate(_load_yaml(cfg_dir / "taxonomy_vn6.yaml"))
    models = ModelsConfig.model_validate(_load_yaml(cfg_dir / "models_4way.yaml"))
    hardware = HardwareConfig.model_validate(_load_yaml(cfg_dir / "hardware_profiles.yaml"))
    station = StationConfig.model_validate(_load_yaml(cfg_dir / "station_default.yaml"))

    # Kiểm tra chéo: mọi model trong models_4way phải có mặt trong per_model_batch
    model_keys = set(models.models.keys())
    for profile_name, profile in hardware.profiles.items():
        missing = model_keys - set(profile.per_model_batch.keys())
        if missing:
            raise ValueError(
                f"Profile '{profile_name}' thiếu cấu hình batch cho model: {sorted(missing)}"
            )

    return ProjectConfigs(
        root_dir=project_root,
        taxonomy=taxonomy,
        models=models,
        hardware=hardware,
        station=station,
    )


def load_datasets_config(root: Path | None = None) -> DatasetsConfig:
    """Nạp và validate `configs/datasets_vn.yaml` (Step 3 data registry & Golden spec)."""
    project_root = Path(root).resolve() if root is not None else get_project_root()
    cfg_path = project_root / "configs" / "datasets_vn.yaml"
    datasets_cfg = DatasetsConfig.model_validate(_load_yaml(cfg_path))

    # Kiểm tra chéo: mỗi taxonomy_mapping phải tồn tại trong taxonomy_vn6.yaml
    tax_path = project_root / "configs" / "taxonomy_vn6.yaml"
    if tax_path.is_file():
        taxonomy = TaxonomyConfig.model_validate(_load_yaml(tax_path))
        for src_name, src_spec in datasets_cfg.public_sources.items():
            if src_spec.taxonomy_mapping not in taxonomy.dataset_mappings:
                raise ValueError(
                    f"Nguồn '{src_name}' trỏ tới taxonomy_mapping='{src_spec.taxonomy_mapping}' "
                    f"không tồn tại trong taxonomy_vn6.yaml."
                )
    return datasets_cfg


def load_training_recipes_config(root: Path | None = None) -> TrainingRecipesConfig:
    """Nạp và validate `configs/training_recipes.yaml` (Step 5 — 3 Cách Train)."""
    project_root = Path(root).resolve() if root is not None else get_project_root()
    cfg_path = project_root / "configs" / "training_recipes.yaml"
    return TrainingRecipesConfig.model_validate(_load_yaml(cfg_path))


def detect_hardware_profile() -> str:
    """Tự động nhận diện profile phần cứng hiện tại: Kaggle vs Local CUDA GPU vs CPU."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle_t4x2"

    try:
        import torch

        if torch.cuda.is_available():
            return "local_rtx5060_cu128"
    except ImportError:
        pass

    return "cpu_inference_i7"


def build_fair_training_plan(
    configs: ProjectConfigs,
    profile_name: str | None = None,
    smoke: bool = False,
    actual_num_gpus: int | None = None,
) -> dict[str, Any]:
    """Sinh kế hoạch huấn luyện công bằng (effective_batch_size=16) cho cả 4 mô hình.

    Nếu `actual_num_gpus` được truyền vào (ví dụ: chạy single-GPU trên Kaggle mà không
    bật DDP `torchrun`), hàm tự động nhân lại `grad_accum_steps` để giữ nguyên
    `effective_batch_size == 16`, đồng thời xuất `ultralytics_global_batch` và
    `ultralytics_nominal_batch_size` (`nbs=16`) tránh nhầm lẫn per-GPU vs global batch.
    """
    active_profile = profile_name or detect_hardware_profile()
    if active_profile not in configs.hardware.profiles:
        # Nếu đang ở CPU fallback, tham chiếu profile local để hiển thị plan chuẩn
        active_profile = "local_rtx5060_cu128"

    profile = configs.hardware.profiles[active_profile]
    fair = configs.hardware.fair_training_spec
    epochs = fair.smoke_epochs if smoke else fair.epochs

    active_gpus = actual_num_gpus if actual_num_gpus is not None else profile.num_gpus
    if active_gpus <= 0:
        raise ValueError(f"actual_num_gpus phải > 0, nhận được: {active_gpus}")

    effective_distributed_mode = (
        profile.distributed_mode
        if active_gpus == profile.num_gpus
        else ("single_gpu" if active_gpus == 1 else f"ddp_{active_gpus}gpu")
    )

    per_model: dict[str, dict[str, Any]] = {}
    for model_key, model_spec in configs.models.models.items():
        batch_cfg = profile.per_model_batch[model_key]
        step_batch = batch_cfg.micro_batch_size * active_gpus
        if fair.effective_batch_size % step_batch != 0:
            raise ValueError(
                f"Không thể giữ parity effective_batch_size={fair.effective_batch_size} cho "
                f"model='{model_key}' với micro_batch_size={batch_cfg.micro_batch_size} "
                f"và active_gpus={active_gpus}."
            )
        grad_accum_steps = fair.effective_batch_size // step_batch
        eff_batch = step_batch * grad_accum_steps

        per_model[model_key] = {
            "display_name": model_spec.display_name,
            "license": model_spec.license,
            "commercial_safe": model_spec.commercial_safe,
            "micro_batch_size": batch_cfg.micro_batch_size,
            "grad_accum_steps": grad_accum_steps,
            "num_gpus": active_gpus,
            "distributed_mode": effective_distributed_mode,
            "effective_batch_size": eff_batch,
            "ultralytics_global_batch": step_batch,
            "ultralytics_nominal_batch_size": fair.effective_batch_size,
            "precision": profile.precision,
            "epochs": epochs,
            "imgsz": fair.imgsz,
            "seed": fair.seed,
        }

    return {
        "hardware_profile": profile.name,
        "distributed_mode": effective_distributed_mode,
        "configured_num_gpus": profile.num_gpus,
        "active_num_gpus": active_gpus,
        "gpu_name": profile.gpu_name,
        "compute_capability": profile.compute_capability,
        "precision": profile.precision,
        "seed": fair.seed,
        "epochs": epochs,
        "imgsz": fair.imgsz,
        "effective_batch_size": fair.effective_batch_size,
        "models": per_model,
    }
