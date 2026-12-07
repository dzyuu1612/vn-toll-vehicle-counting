"""Bộ unit tests cho Step 2: kiểm định YAML configs, hardware parity và env diagnostics."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from vn_traffic.config import (
    build_fair_training_plan,
    detect_hardware_profile,
    get_project_root,
    load_all_configs,
)
from vn_traffic.env_check import (
    check_kaggle_credentials,
    check_packages,
    check_system_and_python,
    check_torch_and_cuda,
)


@pytest.fixture(scope="module")
def configs():
    """Nạp toàn bộ 4 file cấu hình từ thư mục gốc dự án."""
    return load_all_configs(get_project_root())


def test_taxonomy_vn6_contiguous_classes_and_mappings(configs) -> None:
    """Xác minh đúng 6 lớp VN liên tục 0..5 và các bảng ánh xạ public dataset."""
    tax = configs.taxonomy
    assert [c.id for c in tax.classes] == [0, 1, 2, 3, 4, 5]
    assert tax.id_to_name == {
        0: "motorbike",
        1: "bicycle",
        2: "car",
        3: "bus",
        4: "truck",
        5: "container_trailer",
    }
    for required_ds in ("coco", "mio_tcd_localization", "ua_detrac", "visdrone"):
        assert required_ds in tax.dataset_mappings
    assert tax.policies["container_trailer_single_box"].enabled is True
    assert tax.policies["pickup_to_car"].enabled is True


def test_models_4way_licenses_and_metadata(configs) -> None:
    """Xác minh 4 họ mô hình, license thương mại và cấu hình export OpenVINO."""
    models = configs.models.models
    assert set(models.keys()) == {"rf_detr", "d_fine", "rt_detr_v2", "yolo26"}

    for apache_key in ("rf_detr", "d_fine", "rt_detr_v2"):
        assert models[apache_key].license == "Apache-2.0"
        assert models[apache_key].commercial_safe is True

    assert models["yolo26"].license == "AGPL-3.0"
    assert models["yolo26"].commercial_safe is False
    assert models["rf_detr"].export.openvino_precision == "float32"


def test_hardware_parity_effective_batch_16(configs) -> None:
    """Mọi mô hình trên cả Local RTX 5060 và Kaggle T4 x2 đều phải đạt effective_batch=16."""
    hw = configs.hardware
    fair = hw.fair_training_spec

    assert fair.seed == 42
    assert fair.epochs == 50
    assert fair.smoke_epochs == 2
    assert fair.imgsz == 640
    assert fair.high_res_sweep == 960
    assert fair.effective_batch_size == 16

    assert set(hw.profiles.keys()) == {"local_rtx5060_cu128", "kaggle_t4x2"}

    local = hw.profiles["local_rtx5060_cu128"]
    assert local.num_gpus == 1
    assert local.distributed_mode == "single_gpu"
    assert local.precision == "bf16"
    assert local.compute_capability == "sm_120"

    kaggle = hw.profiles["kaggle_t4x2"]
    assert kaggle.num_gpus == 2
    assert kaggle.distributed_mode == "ddp_2gpu"
    assert kaggle.precision == "fp16"
    assert kaggle.compute_capability == "sm_75"

    for profile in (local, kaggle):
        for model_key in ("rf_detr", "d_fine", "rt_detr_v2", "yolo26"):
            assert profile.effective_batch_for(model_key) == 16

    plan_local = build_fair_training_plan(configs, profile_name="local_rtx5060_cu128")
    plan_kaggle_ddp = build_fair_training_plan(configs, profile_name="kaggle_t4x2", actual_num_gpus=2)
    plan_kaggle_1gpu = build_fair_training_plan(configs, profile_name="kaggle_t4x2", actual_num_gpus=1)

    assert plan_local["effective_batch_size"] == 16
    assert plan_kaggle_ddp["distributed_mode"] == "ddp_2gpu"
    assert plan_kaggle_1gpu["distributed_mode"] == "single_gpu"

    # Kiểm tra DDP (2 GPUs) và single-GPU fallback (1 GPU) giữ nguyên effective_batch_size=16
    assert plan_kaggle_ddp["models"]["yolo26"]["grad_accum_steps"] == 1
    assert plan_kaggle_ddp["models"]["yolo26"]["ultralytics_global_batch"] == 16
    assert plan_kaggle_ddp["models"]["yolo26"]["ultralytics_nominal_batch_size"] == 16

    assert plan_kaggle_1gpu["models"]["yolo26"]["grad_accum_steps"] == 2
    assert plan_kaggle_1gpu["models"]["yolo26"]["effective_batch_size"] == 16
    assert plan_kaggle_1gpu["models"]["yolo26"]["ultralytics_global_batch"] == 8
    assert plan_kaggle_1gpu["models"]["yolo26"]["ultralytics_nominal_batch_size"] == 16

    for model_key in ("rf_detr", "d_fine", "rt_detr_v2", "yolo26"):
        assert plan_kaggle_ddp["models"][model_key]["effective_batch_size"] == 16
        assert plan_kaggle_1gpu["models"][model_key]["effective_batch_size"] == 16


def test_station_default_config(configs) -> None:
    """Xác minh cấu hình trạm mặc định và thông số Two-Gate + `trackers.ByteTrackTracker`."""
    st = configs.station
    assert st.fps_nominal > 0
    assert len(st.virtual_loop.entry_line) == 2
    assert len(st.virtual_loop.exit_line) == 2
    assert st.counting.lock_class_at_entry_gate is True
    assert st.tracker.type == "trackers.ByteTrackTracker"
    kwargs = st.tracker.to_bytetrack_kwargs()
    assert set(kwargs.keys()) == {
        "lost_track_buffer",
        "frame_rate",
        "track_activation_threshold",
        "minimum_consecutive_frames",
        "minimum_iou_threshold",
        "high_conf_det_threshold",
    }


def test_detect_hardware_profile_kaggle_override(monkeypatch) -> None:
    """Đảm bảo biến môi trường Kaggle kích hoạt đúng profile `kaggle_t4x2`."""
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert detect_hardware_profile() == "kaggle_t4x2"


def test_env_check_diagnostics_run_cleanly() -> None:
    """Các hàm chẩn đoán chạy an toàn và trả về cấu trúc khóa chuẩn."""
    sys_info = check_system_and_python()
    assert "python_version" in sys_info
    assert "cpu_cores_logical" in sys_info

    cuda_info = check_torch_and_cuda()
    assert "torch_installed" in cuda_info
    assert "matmul_kernel_test" in cuda_info

    pkgs = check_packages(("pydantic", "yaml"))
    assert pkgs["pydantic"]["installed"] is True
    assert pkgs["yaml"]["installed"] is True

    kaggle_creds = check_kaggle_credentials()
    assert "configured" in kaggle_creds
    assert "api_token_env_set" in kaggle_creds
    assert "access_token_exists" in kaggle_creds


def test_kaggle_credentials_supports_api_token_and_access_token(tmp_path, monkeypatch) -> None:
    """Xác minh hỗ trợ cả `KAGGLE_API_TOKEN` lẫn `~/.kaggle/access_token`."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)

    assert check_kaggle_credentials()["configured"] is False

    monkeypatch.setenv("KAGGLE_API_TOKEN", "dummy-token-value")
    creds_env = check_kaggle_credentials()
    assert creds_env["configured"] is True
    assert creds_env["api_token_env_set"] is True

    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir(parents=True)
    (kaggle_dir / "access_token").write_text("dummy", encoding="utf-8")
    creds_file = check_kaggle_credentials()
    assert creds_file["configured"] is True
    assert creds_file["access_token_exists"] is True


def test_kaggle_sync_helper_guards_paths_and_excludes_secrets(tmp_path) -> None:
    """Xác minh `kaggle_sync_helper` chặn đường dẫn ngoài root và loại trừ secret files."""
    helper_path = get_project_root() / "scripts" / "kaggle_sync_helper.py"
    spec = importlib.util.spec_from_file_location("kaggle_sync_helper", helper_path)
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    fake_root = tmp_path / "proj"
    (fake_root / "src" / "vn_traffic").mkdir(parents=True)
    (fake_root / "configs").mkdir(parents=True)
    (fake_root / "notebooks").mkdir(parents=True)
    (fake_root / "src" / "vn_traffic" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "src" / "vn_traffic" / ".env").write_text("SECRET=1", encoding="utf-8")
    (fake_root / "src" / "vn_traffic" / "kaggle.json").write_text("{}", encoding="utf-8")
    (fake_root / "src" / "vn_traffic" / "access_token").write_text("tok", encoding="utf-8")
    (fake_root / "src" / "vn_traffic" / "priv.key").write_text("key", encoding="utf-8")
    (fake_root / "configs" / "a.yaml").write_text("k: v\n", encoding="utf-8")
    (fake_root / "requirements-kaggle-t4.txt").write_text("pyyaml\n", encoding="utf-8")
    (fake_root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (fake_root / "notebooks" / "nb.ipynb").write_text("{}", encoding="utf-8")

    # Đường dẫn ngoài project_root phải bị từ chối trước mọi rmtree/copy
    outside_dir = tmp_path / "outside_bundle"
    with pytest.raises(ValueError):
        helper.prepare_dataset_bundle(fake_root, outside_dir, "user1", "ds-slug")

    ds_dir = helper.prepare_dataset_bundle(
        fake_root, fake_root / "build" / "ds", "user1", "ds-slug"
    )
    assert (ds_dir / "src" / "vn_traffic" / "__init__.py").is_file()
    for secret in (".env", "kaggle.json", "access_token", "priv.key"):
        assert not (ds_dir / "src" / "vn_traffic" / secret).exists()

    kn_dir = helper.prepare_kernel_bundle(
        fake_root,
        fake_root / "build" / "kn",
        "notebooks/nb.ipynb",
        "user1",
        "ds-slug",
        "vn-toll-00-smoke-test",
    )
    meta = json.loads((kn_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    assert meta["is_private"] is True
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert meta["title"].lower().replace(" ", "-") == "vn-toll-00-smoke-test"


def test_step2_notebook_valid_nbformat() -> None:
    """Đảm bảo Notebook 00 đúng chuẩn JSON nbformat 4.5 và có đủ 6 phần."""
    nb_path = Path(get_project_root()) / "notebooks" / "00_env_hardware_and_4model_smoke_test.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert data["nbformat_minor"] == 5
    assert len(data["cells"]) >= 10
