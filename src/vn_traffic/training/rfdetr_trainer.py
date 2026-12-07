"""Runner huấn luyện **RF-DETR** (`rfdetr==1.13.0`, Apache-2.0) cho cả Local RTX 5060 & Kaggle T4 x2.

Đặc điểm kỹ thuật:
- Kiểm tra động `rfdetr.config.TrainConfig.model_fields` trước khi truyền tham số vào `model.train(...)`.
- Bắt buộc `resolution % 32 == 0` (512 / 640 / 768) theo `patch_size * num_windows = 32` của DINOv2 windowed attention.
- Tự động hỗ trợ **2 chế độ thực thi**:
  1. Nếu `pytorch_lightning` có sẵn (`rfdetr[train]`): dùng stack Lightning chính thức (`model.train(...)` hoặc `build_trainer` kèm callback đóng băng backbone theo `freeze_backbone_epochs`), bật `compute_val_loss=True`, tắt logger phụ (`tensorboard=False, wandb=False`), và đọc `metrics.csv` / `log.txt`.
  2. Nếu chưa cài `pytorch_lightning`: ép `actual_num_gpus=1` khi lập plan (giữ `effective_batch_size == 16` ngay cả trên `kaggle_t4x2`), chạy vòng lặp PyTorch thuần với `multi_scale="off"` (đúng kích thước `512/640/768`) và gọi `model.update_drop_path(...)`.
- Luôn nạp lại checkpoint 6 lớp với `num_classes=len(taxonomy.classes)` và quét đa ngưỡng `val`.
"""

from __future__ import annotations

import copy
import csv
import gc
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from vn_traffic.config import ProjectConfigs, TrainingRecipesConfig, load_all_configs
from vn_traffic.detectors.adapters import RFDETRDetector, resolve_device
from vn_traffic.training.common import (
    get_peak_vram_mb,
    reset_peak_vram_stats,
    resolve_recipe_training_plan,
    save_run_artifacts,
    seed_everything,
)
from vn_traffic.training.threshold_eval import run_val_threshold_sweep


def filter_rfdetr_train_kwargs(raw_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Lọc kwargs theo đúng `rfdetr.config.TrainConfig.model_fields` + 2 tham số đặc biệt của `train()`."""
    from rfdetr.config import TrainConfig

    allowed_fields = set(TrainConfig.model_fields.keys()) | {"resolution", "device"}
    filtered: dict[str, Any] = {}
    for k, v in raw_kwargs.items():
        if k not in allowed_fields:
            continue
        if v is not None or k == "progress_bar":
            filtered[k] = v
    return filtered


def _parse_rfdetr_logs(run_dir: Path) -> list[dict[str, Any]]:
    """Đọc lịch sử epoch từ `metrics.csv` (Lightning CSVLogger) hoặc `log.txt` (JSON lines)."""
    records_by_epoch: dict[int, dict[str, Any]] = {}

    log_txt = run_dir / "log.txt"
    if log_txt.is_file():
        for line in log_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            ep = int(row.get("epoch", len(records_by_epoch))) + 1
            rec = records_by_epoch.setdefault(ep, {"epoch": ep})
            if "train_loss" in row:
                rec["train_loss"] = float(row["train_loss"])
            if "test_loss" in row or "val_loss" in row:
                rec["eval_loss"] = float(row.get("val_loss", row.get("test_loss")))
            if "train_lr" in row:
                rec["lr"] = float(row["train_lr"])

    for csv_path in sorted(run_dir.rglob("metrics.csv")):
        with csv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if not row.get("epoch"):
                    continue
                ep = int(float(row["epoch"])) + 1
                rec = records_by_epoch.setdefault(ep, {"epoch": ep})
                for tk in ("train/loss_epoch", "train/loss", "train_loss"):
                    if row.get(tk):
                        rec["train_loss"] = float(row[tk])
                        break
                for vk in ("val/loss", "val_loss"):
                    if row.get(vk):
                        rec["eval_loss"] = float(row[vk])
                        break
                for lk in ("train/lr", "train/lr_max", "lr", "lr-AdamW"):
                    if row.get(lk):
                        rec["lr"] = float(row[lk])
                        break

    return [records_by_epoch[ep] for ep in sorted(records_by_epoch.keys())]


def _set_rfdetr_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    """Đóng băng hoặc mở khóa backbone DINOv2 của RF-DETR theo `freeze_backbone_epochs`."""
    for name, param in model.named_parameters():
        if "backbone" in name:
            param.requires_grad = trainable


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters(), strict=True):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for ema_b, b in zip(ema_model.buffers(), model.buffers(), strict=True):
            ema_b.data.copy_(b.data)


def _find_or_extract_rfdetr_checkpoint(
    run_dir: Path,
    class_names_list: list[str],
    resolution: int,
) -> Path:
    """Tìm checkpoint `.pth` tốt nhất của RF-DETR, hoặc trích từ Lightning `.ckpt` nếu cần."""
    preferred_pth = [
        run_dir / "checkpoint_best_total.pth",
        run_dir / "checkpoint_best_ema.pth",
        run_dir / "checkpoint_best_regular.pth",
        run_dir / "checkpoint.pth",
        run_dir / "last_ema.pth",
        run_dir / "last.pth",
    ]
    for cand in preferred_pth:
        if cand.is_file():
            return cand

    any_pth = sorted(run_dir.rglob("*.pth"))
    if any_pth:
        return any_pth[0]

    ckpt_candidates = [run_dir / "last.ckpt", *sorted(run_dir.rglob("*.ckpt"))]
    ckpt_file = next((p for p in ckpt_candidates if p.is_file()), None)
    if ckpt_file is None:
        raise FileNotFoundError(f"RF-DETR không tạo checkpoint (.pth/.ckpt) trong {run_dir}")

    raw_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    raw_sd = raw_ckpt.get("state_dict", raw_ckpt.get("model", {}))
    clean_sd = {
        (k.removeprefix("model.") if k.startswith("model.") else k): v
        for k, v in raw_sd.items()
    }
    extracted = run_dir / "extracted_best.pth"
    torch.save(
        {
            "model": clean_sd,
            "args": {
                "class_names": class_names_list,
                "num_classes": len(class_names_list),
                "resolution": resolution,
            },
        },
        extracted,
    )
    return extracted


def _run_rfdetr_lightning(
    rf_wrapper: Any,
    valid_kwargs: dict[str, Any],
    freeze_backbone_epochs: int,
) -> None:
    """Chạy RF-DETR bằng PyTorch Lightning (hỗ trợ `freeze_backbone_epochs` qua Callback)."""
    if freeze_backbone_epochs <= 0:
        rf_wrapper.train(**valid_kwargs)
        return

    from pytorch_lightning import Callback
    from rfdetr.detr import _prepare_run_config
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    class _BackboneFreezeCallback(Callback):
        def __init__(self, freeze_epochs: int) -> None:
            super().__init__()
            self.freeze_epochs = int(freeze_epochs)
            self._frozen = False

        def on_fit_start(self, trainer, pl_module) -> None:
            if self.freeze_epochs > 0:
                _set_rfdetr_backbone_trainable(pl_module.model, False)
                self._frozen = True

        def on_train_epoch_start(self, trainer, pl_module) -> None:
            if self._frozen and int(trainer.current_epoch) >= self.freeze_epochs:
                _set_rfdetr_backbone_trainable(pl_module.model, True)
                self._frozen = False

    config, _accelerator, _devices = _prepare_run_config(rf_wrapper, **valid_kwargs)
    module = RFDETRModelModule(rf_wrapper.model_config, config)
    datamodule = RFDETRDataModule(rf_wrapper.model_config, config)
    trainer_kwargs: dict[str, Any] = {
        "extra_callbacks": [_BackboneFreezeCallback(freeze_backbone_epochs)],
    }
    if _accelerator is not None:
        trainer_kwargs["accelerator"] = _accelerator
    if _devices is not None:
        trainer_kwargs["devices"] = _devices
    trainer = build_trainer(config, rf_wrapper.model_config, **trainer_kwargs)
    trainer.fit(module, datamodule, ckpt_path=config.resume or None)
    rf_wrapper.model.model = module.model


def _train_rfdetr_pure_pytorch(
    rf_wrapper: Any,
    train_kwargs: dict[str, Any],
    plan: dict[str, Any],
    class_names_list: list[str],
    run_dir: Path,
) -> tuple[list[dict[str, Any]], Path]:
    """Vòng lặp PyTorch thuần cho RF-DETR khi `pytorch_lightning` không có trong môi trường."""
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.config import TrainConfig
    from rfdetr.datasets.coco import build_roboflow_from_coco
    from rfdetr.models.lwdetr import build_criterion_from_config
    from rfdetr.utilities.tensors import collate_fn

    resolution = int(plan["imgsz"])
    rf_wrapper.model_config.resolution = resolution
    if hasattr(rf_wrapper.model_config, "positional_encoding_size"):
        rf_wrapper.model_config.positional_encoding_size = (
            resolution // rf_wrapper.model_config.patch_size
        )

    tc_kwargs = {k: v for k, v in train_kwargs.items() if k in TrainConfig.model_fields}
    # Giữ cố định đúng resolution (512/640/768) trên nhánh fallback để tránh tăng kích thước bất ngờ
    tc_kwargs["multi_scale"] = "off"
    tc = TrainConfig(**tc_kwargs)
    ns = _namespace_from_configs(rf_wrapper.model_config, tc)

    train_ds = build_roboflow_from_coco("train", ns, resolution)
    val_ds = build_roboflow_from_coco("val", ns, resolution)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(plan["micro_batch_size"]),
        shuffle=True,
        num_workers=int(plan["num_workers"]),
        collate_fn=collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(plan["micro_batch_size"]),
        shuffle=False,
        num_workers=int(plan["num_workers"]),
        collate_fn=collate_fn,
        drop_last=False,
    )

    device = torch.device(resolve_device("auto"))
    model: torch.nn.Module = rf_wrapper.model.model.to(device)
    detr_cfg = plan["detr_family"]
    drop_path = float(detr_cfg["drop_path"])
    if drop_path > 0.0 and hasattr(model, "update_drop_path"):
        vit_layers = getattr(rf_wrapper.model_config, "vit_encoder_num_layers", None) or 12
        model.update_drop_path(drop_path, int(vit_layers))

    criterion, _ = build_criterion_from_config(rf_wrapper.model_config, tc)
    criterion = criterion.to(device)

    lr = float(detr_cfg["lr"])
    lr_bb = float(detr_cfg["lr_backbone"])
    wd = float(detr_cfg["weight_decay"])
    max_grad_norm = float(detr_cfg["max_grad_norm"])
    freeze_bb_epochs = int(detr_cfg["freeze_backbone_epochs"])
    use_ema = bool(detr_cfg["use_ema"])
    ema_decay = float(detr_cfg["ema_decay"])
    grad_accum = int(plan["grad_accum_steps"])
    epochs = int(plan["epochs"])

    backbone_params = [p for n, p in model.named_parameters() if "backbone" in n]
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr, "weight_decay": wd},
            {"params": backbone_params, "lr": lr_bb, "weight_decay": wd},
        ]
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(0, int(round(detr_cfg["warmup_epochs"] * steps_per_epoch)))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_cuda = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda and plan["precision"] == "bf16")
        else (torch.float16 if (use_cuda and plan["precision"] == "fp16") else torch.float32)
    )
    use_amp = use_cuda and amp_dtype in (torch.bfloat16, torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    ema_model = copy.deepcopy(model).eval() if use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    best_val_loss = float("inf")
    best_ckpt_path = run_dir / "checkpoint_best_total.pth"
    last_ckpt_path = run_dir / "checkpoint.pth"
    args_dict = {
        "class_names": class_names_list,
        "num_classes": len(class_names_list),
        "resolution": resolution,
    }

    history: list[dict[str, Any]] = []
    if freeze_bb_epochs > 0:
        _set_rfdetr_backbone_trainable(model, False)

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        reset_peak_vram_stats()
        if freeze_bb_epochs > 0 and (epoch - 1) >= freeze_bb_epochs:
            _set_rfdetr_backbone_trainable(model, True)

        model.train()
        criterion.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        num_batches = 0

        for step_idx, (samples, targets) in enumerate(train_loader):
            samples = samples.to(device)
            targets = [
                {k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
                for t in targets
            ]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(samples, targets)
                loss_dict = criterion(outputs, targets)
                total_loss = sum(
                    loss_dict[k] * criterion.weight_dict[k]
                    for k in loss_dict
                    if k in criterion.weight_dict
                )

            loss_val = float(total_loss.detach().item())
            running_loss += loss_val
            num_batches += 1

            scaled_loss = total_loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_step = ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == len(train_loader))
            if is_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema_model is not None:
                    _update_ema(ema_model, model, ema_decay)

        train_loss = running_loss / max(1, num_batches)

        eval_net = ema_model if ema_model is not None else model
        eval_net.eval()
        criterion.eval()
        val_running = 0.0
        val_batches = 0
        with torch.inference_mode():
            for samples, targets in val_loader:
                samples = samples.to(device)
                targets = [
                    {k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
                    for t in targets
                ]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = eval_net(samples, targets)
                    loss_dict = criterion(outputs, targets)
                    v_loss = sum(
                        loss_dict[k] * criterion.weight_dict[k]
                        for k in loss_dict
                        if k in criterion.weight_dict
                    )
                val_running += float(v_loss.detach().item())
                val_batches += 1

        eval_loss = val_running / max(1, val_batches)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        ep_time = round(time.perf_counter() - ep_t0, 3)
        ep_vram = get_peak_vram_mb()

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "eval_loss": round(eval_loss, 6),
                "lr": cur_lr,
                "epoch_time_s": ep_time,
                "peak_vram_mb": ep_vram,
            }
        )

        payload = {"model": eval_net.state_dict(), "args": args_dict, "epoch": epoch}
        torch.save(payload, last_ckpt_path)
        if eval_loss < best_val_loss:
            best_val_loss = eval_loss
            torch.save(payload, best_ckpt_path)

    return history, best_ckpt_path if best_ckpt_path.is_file() else last_ckpt_path


def train_rfdetr_detector(
    recipe_id: str,
    seed: int,
    dataset_coco_dir: Path,
    hardware_profile: str | None = None,
    smoke_mode: bool = True,
    actual_num_gpus: int | None = None,
    variant: str = "nano",
    max_val_images: int | None = None,
    configs: ProjectConfigs | None = None,
    recipes_cfg: TrainingRecipesConfig | None = None,
    work_dir: Path | None = None,
    epochs_override: int | None = None,
    execution_mode_override: str | None = None,
) -> dict[str, Any]:
    """Huấn luyện **RF-DETR** cho 1 `(recipe_id, seed)` & xuất đầy đủ artifact Step 5."""
    from rfdetr import RFDETRNano, RFDETRSmall

    has_ptl = importlib.util.find_spec("pytorch_lightning") is not None
    # Khi rơi về fallback PyTorch thuần (1 GPU), bắt buộc ép actual_num_gpus=1 để giữ parity batch=16
    resolved_num_gpus = actual_num_gpus if has_ptl else 1

    cfg = configs or load_all_configs()
    plan = resolve_recipe_training_plan(
        model_key="rf_detr",
        recipe_id=recipe_id,
        seed=seed,
        hardware_profile=hardware_profile,
        smoke_mode=smoke_mode,
        actual_num_gpus=resolved_num_gpus,
        variant=variant,
        configs=cfg,
        recipes_cfg=recipes_cfg,
        work_dir=work_dir,
        epochs_override=epochs_override,
        execution_mode_override=execution_mode_override,
    )
    seed_everything(plan["seed"])

    run_dir = Path(plan["output_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    coco_root = Path(dataset_coco_dir)
    val_json = coco_root / "valid" / "_annotations.coco.json"
    if not (coco_root / "train" / "_annotations.coco.json").is_file() or not val_json.is_file():
        raise FileNotFoundError(f"Thiếu Roboflow COCO layout trong: {coco_root}")

    variant_map = {"nano": RFDETRNano, "small": RFDETRSmall}
    if variant not in variant_map:
        raise ValueError(f"Biến thể RF-DETR không hỗ trợ: {variant}")

    id2label = {int(k): str(v) for k, v in cfg.taxonomy.id_to_name.items()}
    class_names_list = [id2label[i] for i in sorted(id2label.keys())]
    num_classes = len(class_names_list)
    resolution = int(plan["imgsz"])
    detr_cfg = plan["detr_family"]

    rf_wrapper = variant_map[variant](
        num_classes=num_classes,
        resolution=resolution,
        device=resolve_device("auto"),
    )

    multi_scale_mode = (
        "off" if plan["vram_gb_per_gpu"] <= 8 else "per-batch"
    )
    raw_kwargs: dict[str, Any] = {
        "dataset_dir": str(coco_root),
        "dataset_file": "roboflow",
        "output_dir": str(run_dir),
        "epochs": int(plan["epochs"]),
        "batch_size": int(plan["micro_batch_size"]),
        "grad_accum_steps": int(plan["grad_accum_steps"]),
        "lr": float(detr_cfg["lr"]),
        "lr_encoder": float(detr_cfg["lr_backbone"]),
        "weight_decay": float(detr_cfg["weight_decay"]),
        "warmup_epochs": float(detr_cfg["warmup_epochs"]),
        "lr_scheduler": str(detr_cfg["lr_scheduler"]),
        "clip_max_norm": float(detr_cfg["max_grad_norm"]),
        "use_ema": bool(detr_cfg["use_ema"]),
        "ema_decay": float(detr_cfg["ema_decay"]),
        "drop_path": float(detr_cfg["drop_path"]),
        "resolution": resolution,
        "multi_scale": multi_scale_mode,
        "num_workers": int(plan["num_workers"]),
        "amp_dtype": "bf16" if plan["precision"] == "bf16" else "fp16",
        "seed": int(plan["seed"]),
        "class_names": class_names_list,
        "compute_val_loss": True,
        "tensorboard": False,
        "wandb": False,
        "progress_bar": None,
        "run_test": False,
    }
    valid_kwargs = filter_rfdetr_train_kwargs(raw_kwargs)

    reset_peak_vram_stats()
    t0 = time.perf_counter()

    if has_ptl:
        _run_rfdetr_lightning(
            rf_wrapper=rf_wrapper,
            valid_kwargs=valid_kwargs,
            freeze_backbone_epochs=int(detr_cfg["freeze_backbone_epochs"]),
        )
        backend_used = "rfdetr_lightning"
        epoch_history = _parse_rfdetr_logs(run_dir)
        ckpt_path = _find_or_extract_rfdetr_checkpoint(run_dir, class_names_list, resolution)
    else:
        backend_used = "rfdetr_pure_pytorch_fallback"
        epoch_history, ckpt_path = _train_rfdetr_pure_pytorch(
            rf_wrapper=rf_wrapper,
            train_kwargs=valid_kwargs,
            plan=plan,
            class_names_list=class_names_list,
            run_dir=run_dir,
        )

    train_time_s = round(time.perf_counter() - t0, 3)
    peak_vram_mb = max(
        get_peak_vram_mb(),
        max((float(r.get("peak_vram_mb", 0.0)) for r in epoch_history), default=0.0),
    )

    del rf_wrapper
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    detector = RFDETRDetector(
        variant=variant,
        pretrain_weights=str(ckpt_path),
        resolution=resolution,
        coco_to_vn6=False,
        taxonomy=cfg.taxonomy,
        num_classes=num_classes,
    )
    sweep_rows, best_row = run_val_threshold_sweep(
        detector=detector,
        val_coco_json=val_json,
        val_images_dir=coco_root / "valid",
        conf_thresholds=plan["conf_sweep"],
        class_names=id2label,
        max_images=max_val_images,
    )

    final_train_loss = epoch_history[-1].get("train_loss") if epoch_history else None
    val_losses = [r["eval_loss"] for r in epoch_history if "eval_loss" in r]
    best_val_loss = float(min(val_losses)) if val_losses else None

    summary = {
        **plan,
        "status": "completed",
        "training_backend": backend_used,
        "train_time_s": train_time_s,
        "peak_vram_mb": peak_vram_mb,
        "final_train_loss": final_train_loss,
        "best_val_loss": best_val_loss,
        "best_conf": float(best_row["conf"]),
        "best_precision": float(best_row["precision"]),
        "best_recall": float(best_row["recall"]),
        "best_f1": float(best_row["f1"]),
        "best_macro_f1": float(best_row["macro_f1"]),
        "best_per_class_f1": best_row["per_class_f1"],
        "val_ms_per_image": best_row["val_ms_per_image"],
        "val_throughput_img_s": best_row["val_throughput_img_s"],
        "checkpoint_path": str(ckpt_path),
    }
    save_run_artifacts(run_dir, summary, epoch_history, sweep_rows)
    del detector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
