"""Runner huấn luyện dùng chung (HuggingFace `transformers==5.26.0`) cho **D-FINE** & **RT-DETRv2**.

Tuân thủ chính xác API đã kiểm định trên `.venv`:
- `Trainer(..., processing_class=image_processor)` (không dùng `tokenizer`).
- `TrainingArguments(..., eval_strategy="epoch", warmup_steps=..., remove_unused_columns=False)`.
- `dataloader_num_workers=0` trên Windows (`os.name == "nt"`) để tránh lỗi spawn/pickling trong Jupyter.
- Hỗ trợ tách LR (`lr_backbone` vs `lr`), đóng băng backbone theo `freeze_backbone_epochs`,
  augmentation theo `aug_profile` của từng Recipe, và quét đa ngưỡng trên tập `val`.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, get_worker_info
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from vn_traffic.config import ProjectConfigs, TrainingRecipesConfig, load_all_configs
from vn_traffic.detectors.adapters import HFTransformersDetector
from vn_traffic.training.common import (
    get_peak_vram_mb,
    reset_peak_vram_stats,
    resolve_recipe_training_plan,
    save_run_artifacts,
    seed_everything,
)
from vn_traffic.training.threshold_eval import run_val_threshold_sweep


def _apply_pil_augmentation(
    image: Image.Image,
    bboxes_xywh: list[list[float]],
    aug_profile: str,
    rng: np.random.Generator,
) -> tuple[Image.Image, list[list[float]]]:
    """Áp dụng augmentation nhẹ chuẩn COCO `[x, y, w, h]` tương ứng từng Recipe."""
    img = image
    boxes = [list(b) for b in bboxes_xywh]
    w_img, h_img = img.size

    # Horizontal flip + đảo tọa độ x chuẩn xác
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        boxes = [[max(0.0, float(w_img) - (x + bw)), y, bw, bh] for x, y, bw, bh in boxes]

    if aug_profile == "vn_night_rain_dense":
        img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.65, 1.25)))
        img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.75, 1.35)))
        img = ImageEnhance.Color(img).enhance(float(rng.uniform(0.80, 1.30)))
        if rng.random() < 0.25:
            img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.9))))
    elif aug_profile == "strong_regularized":
        img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.70, 1.35)))
        img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.70, 1.35)))
        img = ImageEnhance.Color(img).enhance(float(rng.uniform(0.70, 1.35)))
        if rng.random() < 0.20 and w_img >= 64 and h_img >= 64:
            arr = np.array(img, copy=True)
            cw = int(rng.integers(max(8, w_img // 16), max(16, w_img // 8)))
            ch = int(rng.integers(max(8, h_img // 16), max(16, h_img // 8)))
            cx = int(rng.integers(0, max(1, w_img - cw)))
            cy = int(rng.integers(0, max(1, h_img - ch)))
            arr[cy : cy + ch, cx : cx + cw] = 114
            img = Image.fromarray(arr)

    return img, boxes


def _apply_cv2_augmentation(
    rgb: np.ndarray,
    bboxes_xywh: list[list[float]],
    aug_profile: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[list[float]]]:
    """Augmentation OpenCV/NumPy tốc độ cao (giải phóng GIL để chạy đa luồng trên Windows)."""
    img = rgb
    boxes = [list(b) for b in bboxes_xywh]
    h_img, w_img = img.shape[:2]

    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1, :])
        boxes = [[max(0.0, float(w_img) - (x + bw)), y, bw, bh] for x, y, bw, bh in boxes]

    if aug_profile in {"vn_night_rain_dense", "strong_regularized"}:
        if aug_profile == "vn_night_rain_dense":
            b_fac = float(rng.uniform(0.65, 1.25))
            c_fac = float(rng.uniform(0.75, 1.35))
            s_fac = float(rng.uniform(0.80, 1.30))
        else:
            b_fac = float(rng.uniform(0.70, 1.35))
            c_fac = float(rng.uniform(0.70, 1.35))
            s_fac = float(rng.uniform(0.70, 1.35))

        # Vectorized brightness + contrast + saturation jitter trong float32
        arr = img.astype(np.float32)
        arr *= b_fac
        if abs(c_fac - 1.0) > 1e-3:
            mean_val = float(arr.mean())
            arr = (arr - mean_val) * c_fac + mean_val
        if abs(s_fac - 1.0) > 1e-3:
            gray = arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114
            arr = gray[:, :, None] * (1.0 - s_fac) + arr * s_fac
        img = np.clip(arr, 0.0, 255.0).astype(np.uint8)

        if aug_profile == "vn_night_rain_dense" and rng.random() < 0.25:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))
        elif aug_profile == "strong_regularized" and rng.random() < 0.20 and w_img >= 64 and h_img >= 64:
            cw = int(rng.integers(max(8, w_img // 16), max(16, w_img // 8)))
            ch = int(rng.integers(max(8, h_img // 16), max(16, h_img // 8)))
            cx = int(rng.integers(0, max(1, w_img - cw)))
            cy = int(rng.integers(0, max(1, h_img - ch)))
            img[cy : cy + ch, cx : cx + cw] = 114

    return img, boxes


class CocoHFDetectionDataset(Dataset):
    """Dataset đọc Roboflow COCO JSON (`_annotations.coco.json`) cho D-FINE & RT-DETRv2."""

    def __init__(
        self,
        coco_json_path: Path,
        images_dir: Path,
        image_processor: Any,
        is_train: bool = True,
        aug_profile: str = "standard",
        seed: int = 42,
        target_size: int | None = None,
    ) -> None:
        self.coco_json_path = Path(coco_json_path)
        self.images_dir = Path(images_dir)
        self.image_processor = image_processor
        self.is_train = is_train
        self.aug_profile = aug_profile
        self.seed = int(seed)
        self.target_size = int(target_size) if target_size is not None else None
        self._worker_rngs: dict[int, np.random.Generator] = {}
        self._rng_lock = threading.Lock()
        self._use_fast_cv2 = bool(
            self.target_size is not None
            and not bool(getattr(image_processor, "do_normalize", False))
        )

        payload = json.loads(self.coco_json_path.read_text(encoding="utf-8"))
        self.images: list[dict[str, Any]] = list(payload.get("images", []))
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in payload.get("annotations", []):
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            if bw <= 0.0 or bh <= 0.0:
                continue
            anns_by_img[int(ann["image_id"])].append(
                {
                    "id": int(ann.get("id", 0)),
                    "image_id": int(ann["image_id"]),
                    "category_id": int(ann["category_id"]),
                    "bbox": [x, y, bw, bh],
                    "area": float(ann.get("area", bw * bh)),
                    "iscrowd": int(ann.get("iscrowd", 0)),
                }
            )
        self.anns_by_img = anns_by_img

    def __len__(self) -> int:
        return len(self.images)

    def _get_worker_rng(self) -> np.random.Generator:
        """Tạo/lấy RNG độc lập theo từng DataLoader worker hoặc thread prefetch."""
        info = get_worker_info()
        key = info.id if info is not None else threading.get_ident()
        rng = self._worker_rngs.get(key)
        if rng is None:
            with self._rng_lock:
                rng = self._worker_rngs.get(key)
                if rng is None:
                    worker_seed = self.seed + (abs(hash(key)) % 100000) * 10007
                    rng = np.random.default_rng(worker_seed)
                    self._worker_rngs[key] = rng
        return rng

    def _getitem_fast_cv2(self, img_path: Path, img_id: int) -> dict[str, Any] | None:
        """Nhánh decode OpenCV + tensor trực tiếp (tương đương 100% RTDetrImageProcessor, nhanh 10-15x)."""
        buf = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        orig_h, orig_w = bgr.shape[:2]
        ts = int(self.target_size or 640)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if orig_w != ts or orig_h != ts:
            rgb = cv2.resize(rgb, (ts, ts), interpolation=cv2.INTER_LINEAR)

        sx = float(ts) / float(max(1, orig_w))
        sy = float(ts) / float(max(1, orig_h))

        raw_anns = self.anns_by_img.get(img_id, [])
        scaled_boxes: list[list[float]] = []
        cat_ids: list[int] = []
        areas: list[float] = []
        iscrowds: list[int] = []
        for a in raw_anns:
            x, y, bw, bh = a["bbox"]
            nx = max(0.0, min(float(ts), x * sx))
            ny = max(0.0, min(float(ts), y * sy))
            nw = max(0.0, min(float(ts) - nx, bw * sx))
            nh = max(0.0, min(float(ts) - ny, bh * sy))
            if nw <= 1e-3 or nh <= 1e-3:
                continue
            scaled_boxes.append([nx, ny, nw, nh])
            cat_ids.append(int(a["category_id"]))
            areas.append(float(a["area"]) * sx * sy)
            iscrowds.append(int(a["iscrowd"]))

        if self.is_train and self.aug_profile != "none":
            rgb, scaled_boxes = _apply_cv2_augmentation(
                rgb, scaled_boxes, self.aug_profile, self._get_worker_rng()
            )

        pixel_values = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().mul_(1.0 / 255.0)
        if scaled_boxes:
            b_arr = np.asarray(scaled_boxes, dtype=np.float32)
            # COCO [x, y, w, h] -> normalized [cx, cy, w, h] in [0, 1]
            cx = (b_arr[:, 0] + 0.5 * b_arr[:, 2]) / float(ts)
            cy = (b_arr[:, 1] + 0.5 * b_arr[:, 3]) / float(ts)
            bw = b_arr[:, 2] / float(ts)
            bh = b_arr[:, 3] / float(ts)
            boxes_t = torch.from_numpy(np.stack([cx, cy, bw, bh], axis=1)).clamp_(0.0, 1.0)
            class_labels_t = torch.tensor(cat_ids, dtype=torch.int64)
            area_t = torch.tensor(areas, dtype=torch.float32)
            iscrowd_t = torch.tensor(iscrowds, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            class_labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        return {
            "pixel_values": pixel_values,
            "labels": {
                "size": torch.tensor([ts, ts], dtype=torch.int64),
                "image_id": torch.tensor([img_id], dtype=torch.int64),
                "class_labels": class_labels_t,
                "boxes": boxes_t,
                "area": area_t,
                "iscrowd": iscrowd_t,
                "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
            },
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.images[idx]
        img_id = int(rec["id"])
        img_path = self.images_dir / str(rec["file_name"])
        if not img_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh COCO: {img_path}")

        if self._use_fast_cv2:
            fast_item = self._getitem_fast_cv2(img_path, img_id)
            if fast_item is not None:
                return fast_item

        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB")

        anns = [dict(a) for a in self.anns_by_img.get(img_id, [])]

        # Thu gọn ảnh siêu lớn (vd 4K CCTV 3840x2160) trước augmentation PIL để tăng tốc 10-20x
        # mà không làm mất thông tin vì image_processor sẽ resize về (target_size, target_size).
        if self.target_size is not None and max(img.size) > self.target_size:
            orig_w, orig_h = img.size
            scale = float(self.target_size) / float(max(orig_w, orig_h))
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            sx = new_w / float(orig_w)
            sy = new_h / float(orig_h)
            img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            for ann in anns:
                x, y, bw, bh = ann["bbox"]
                ann["bbox"] = [x * sx, y * sy, bw * sx, bh * sy]
                ann["area"] = float(ann["bbox"][2] * ann["bbox"][3])

        if self.is_train and self.aug_profile != "none":
            raw_boxes = [a["bbox"] for a in anns]
            img, aug_boxes = _apply_pil_augmentation(
                img, raw_boxes, self.aug_profile, self._get_worker_rng()
            )
            for ann, box in zip(anns, aug_boxes, strict=True):
                ann["bbox"] = box

        target = {"image_id": img_id, "annotations": anns}
        encoded = self.image_processor(images=img, annotations=target, return_tensors="pt")
        return {
            "pixel_values": encoded["pixel_values"][0],
            "labels": encoded["labels"][0],
        }


class ThreadedPrefetchDataLoader(DataLoader):
    """DataLoader dùng ThreadPoolExecutor nội tiến trình (0 spawn, 0 lỗi WinError 1455 trên Windows)."""

    def __init__(self, *args, prefetch_threads: int = 6, prefetch_batches: int = 4, **kwargs) -> None:
        self._prefetch_threads = max(1, int(prefetch_threads))
        self._prefetch_batches = max(1, int(prefetch_batches))
        super().__init__(*args, **kwargs)

    def __iter__(self):
        if self.num_workers > 0 or self.batch_sampler is None:
            yield from super().__iter__()
            return

        dataset = self.dataset
        collate_fn = self.collate_fn
        pin_mem = bool(self.pin_memory and torch.cuda.is_available())
        # Tránh OpenCV tự sinh 24 luồng con bên trong mỗi thread prefetch (24x6 = 144 luồng tranh chấp CPU!)
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

        def _load_batch(indices: list[int]) -> Any:
            items = [dataset[i] for i in indices]
            batch = collate_fn(items) if collate_fn is not None else items
            if pin_mem and isinstance(batch, dict) and torch.is_tensor(batch.get("pixel_values")):
                batch["pixel_values"] = batch["pixel_values"].pin_memory()
            return batch

        batch_iter = iter(self.batch_sampler)
        max_inflight = self._prefetch_batches
        with ThreadPoolExecutor(max_workers=self._prefetch_threads) as pool:
            inflight: deque = deque()
            for _ in range(max_inflight):
                try:
                    idxs = next(batch_iter)
                except StopIteration:
                    break
                inflight.append(pool.submit(_load_batch, list(idxs)))

            while inflight:
                fut = inflight.popleft()
                try:
                    idxs = next(batch_iter)
                    inflight.append(pool.submit(_load_batch, list(idxs)))
                except StopIteration:
                    pass
                yield fut.result()


def hf_detection_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Gom batch `pixel_values` (pad về max H/W nếu lệch) và danh sách `labels` (picklable cho Windows spawn)."""
    tensors = [item["pixel_values"] for item in batch]
    shapes = {tuple(t.shape) for t in tensors}
    if len(shapes) == 1:
        pixel_values = torch.stack(tensors, dim=0)
    else:
        max_h = max(t.shape[1] for t in tensors)
        max_w = max(t.shape[2] for t in tensors)
        pixel_values = torch.zeros(
            (len(tensors), tensors[0].shape[0], max_h, max_w),
            dtype=tensors[0].dtype,
        )
        for i, t in enumerate(tensors):
            pixel_values[i, :, : t.shape[1], : t.shape[2]] = t
    return {
        "pixel_values": pixel_values,
        "labels": [item["labels"] for item in batch],
    }


def make_hf_detection_collate_fn():
    """Trả về `hf_detection_collate_fn` (hỗ trợ đa worker DataLoader trên cả Windows và Linux)."""
    return hf_detection_collate_fn


def _set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> int:
    """Đóng băng hoặc mở khóa toàn bộ tham số backbone của D-FINE / RT-DETRv2."""
    count = 0
    for name, param in model.named_parameters():
        if "backbone" in name:
            param.requires_grad = trainable
            count += 1
    return count


class RecipeTrainingCallback(TrainerCallback):
    """Callback ghi nhận lịch sử từng epoch (`train_loss`, `eval_loss`, `lr`, `VRAM`) & freeze backbone."""

    def __init__(self, model: torch.nn.Module, freeze_backbone_epochs: int = 0) -> None:
        self.model_ref = model
        self.freeze_backbone_epochs = int(freeze_backbone_epochs)
        self.backbone_frozen = False
        self.epoch_records: dict[int, dict[str, Any]] = {}
        self._epoch_t0 = time.perf_counter()

    def on_train_begin(self, args, state, control, **kwargs):
        reset_peak_vram_stats()
        if self.freeze_backbone_epochs > 0:
            _set_backbone_trainable(self.model_ref, False)
            self.backbone_frozen = True

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._epoch_t0 = time.perf_counter()
        reset_peak_vram_stats()
        cur_epoch = int(math.floor(state.epoch or 0.0))
        if self.backbone_frozen and cur_epoch >= self.freeze_backbone_epochs:
            _set_backbone_trainable(self.model_ref, True)
            self.backbone_frozen = False

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or state.epoch is None:
            return
        ep = max(1, int(round(float(state.epoch))))
        rec = self.epoch_records.setdefault(ep, {"epoch": ep})
        if "loss" in logs:
            rec["train_loss"] = float(logs["loss"])
        if "eval_loss" in logs:
            rec["eval_loss"] = float(logs["eval_loss"])
        if "learning_rate" in logs:
            rec["lr"] = float(logs["learning_rate"])
        rec["epoch_time_s"] = round(time.perf_counter() - self._epoch_t0, 3)
        rec["peak_vram_mb"] = max(float(rec.get("peak_vram_mb", 0.0)), get_peak_vram_mb())


class DifferentialLRTrainer(Trainer):
    """Mở rộng `Trainer` để áp dụng `lr_backbone` (10x nhỏ hơn `lr`) cho backbone DETR."""

    def __init__(self, *args, lr_backbone: float | None = None, **kwargs) -> None:
        self._lr_backbone = lr_backbone
        super().__init__(*args, **kwargs)

    def create_optimizer(self) -> torch.optim.Optimizer:
        if self.optimizer is None:
            decay_params: list[torch.nn.Parameter] = []
            no_decay_params: list[torch.nn.Parameter] = []
            bb_decay_params: list[torch.nn.Parameter] = []
            bb_no_decay_params: list[torch.nn.Parameter] = []

            no_decay_keys = ("bias", "norm", "layernorm", "bn")
            for name, param in self.model.named_parameters():
                is_bb = "backbone" in name
                is_no_decay = param.ndim <= 1 or any(k in name.lower() for k in no_decay_keys)
                if is_bb and self._lr_backbone is not None:
                    (bb_no_decay_params if is_no_decay else bb_decay_params).append(param)
                else:
                    (no_decay_params if is_no_decay else decay_params).append(param)

            base_lr = self.args.learning_rate
            bb_lr = self._lr_backbone if self._lr_backbone is not None else base_lr
            wd = self.args.weight_decay
            groups = []
            if decay_params:
                groups.append({"params": decay_params, "weight_decay": wd, "lr": base_lr})
            if no_decay_params:
                groups.append({"params": no_decay_params, "weight_decay": 0.0, "lr": base_lr})
            if bb_decay_params:
                groups.append({"params": bb_decay_params, "weight_decay": wd, "lr": bb_lr})
            if bb_no_decay_params:
                groups.append({"params": bb_no_decay_params, "weight_decay": 0.0, "lr": bb_lr})

            self.optimizer = torch.optim.AdamW(groups, lr=base_lr)
        return self.optimizer

    def _load_best_model(self) -> None:
        """Nạp lại best checkpoint bằng `from_pretrained` để giữ nguyên key conversion & tied weights của transformers 5.x."""
        best_ckpt = getattr(self.state, "best_model_checkpoint", None)
        if not best_ckpt or not Path(best_ckpt).is_dir():
            super()._load_best_model()
            return
        try:
            reloaded = AutoModelForObjectDetection.from_pretrained(
                best_ckpt,
                use_kernels=False,
                local_files_only=True,
            )
        except TypeError:
            reloaded = AutoModelForObjectDetection.from_pretrained(
                best_ckpt,
                local_files_only=True,
            )
        target_model = self.model_wrapped if hasattr(self, "model_wrapped") and self.model_wrapped is not self.model else self.model
        target_model.load_state_dict(reloaded.state_dict(), strict=True)

    def get_train_dataloader(self) -> DataLoader:
        if self.args.dataloader_num_workers == 0 and self.args.world_size == 1 and self.train_dataset is not None:
            return ThreadedPrefetchDataLoader(
                self.train_dataset,
                batch_size=self._train_batch_size,
                shuffle=True,
                collate_fn=self.data_collator,
                drop_last=self.args.dataloader_drop_last,
                num_workers=0,
                pin_memory=self.args.dataloader_pin_memory,
                prefetch_threads=3,
                prefetch_batches=6,
            )
        return super().get_train_dataloader()

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        ds = eval_dataset if eval_dataset is not None else self.eval_dataset
        if self.args.dataloader_num_workers == 0 and self.args.world_size == 1 and ds is not None:
            return ThreadedPrefetchDataLoader(
                ds,
                batch_size=self.args.eval_batch_size,
                shuffle=False,
                collate_fn=self.data_collator,
                drop_last=False,
                num_workers=0,
                pin_memory=self.args.dataloader_pin_memory,
                prefetch_threads=3,
                prefetch_batches=6,
            )
        return super().get_eval_dataloader(eval_dataset)


def train_hf_detector(
    model_key: str,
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
    """Huấn luyện D-FINE hoặc RT-DETRv2 cho 1 `(recipe_id, seed)` & xuất đủ 3 artifact chuẩn."""
    cfg = configs or load_all_configs()
    plan = resolve_recipe_training_plan(
        model_key=model_key,
        recipe_id=recipe_id,
        seed=seed,
        hardware_profile=hardware_profile,
        smoke_mode=smoke_mode,
        actual_num_gpus=actual_num_gpus,
        variant=variant,
        configs=cfg,
        recipes_cfg=recipes_cfg,
        work_dir=work_dir,
        epochs_override=epochs_override,
        execution_mode_override=execution_mode_override,
    )
    if plan["model_key"] not in {"d_fine", "rt_detr_v2"}:
        raise ValueError(f"hf_trainer chỉ hỗ trợ d_fine / rt_detr_v2, nhận: {plan['model_key']}")

    seed_everything(plan["seed"])
    run_dir = Path(plan["output_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    trainer_tmp = run_dir / "trainer_tmp"
    ckpt_dir = run_dir / "checkpoint"

    coco_root = Path(dataset_coco_dir)
    train_json = coco_root / "train" / "_annotations.coco.json"
    val_json = coco_root / "valid" / "_annotations.coco.json"
    if not train_json.is_file() or not val_json.is_file():
        raise FileNotFoundError(f"Thiếu Roboflow COCO layout train/valid trong: {coco_root}")

    imgsz = int(plan["imgsz"])
    detr_cfg = plan["detr_family"]
    id2label = {int(k): str(v) for k, v in cfg.taxonomy.id_to_name.items()}
    label2id = {str(v): int(k) for k, v in id2label.items()}

    # Ưu tiên cache nội bộ trước (tránh 429 HF Hub khi chạy nhiều recipe/seed liên tiếp)
    # và tắt `use_kernels` trên transformers 5.x (tránh gọi HTTP kernelize ở mỗi step, tăng tốc >20x!).
    try:
        image_processor = AutoImageProcessor.from_pretrained(
            plan["checkpoint_id"],
            size={"height": imgsz, "width": imgsz},
            local_files_only=True,
        )
    except OSError:
        image_processor = AutoImageProcessor.from_pretrained(
            plan["checkpoint_id"],
            size={"height": imgsz, "width": imgsz},
        )

    def _load_pretrained_det(local_only: bool) -> Any:
        common_kwargs = {
            "num_labels": len(id2label),
            "id2label": id2label,
            "label2id": label2id,
            "ignore_mismatched_sizes": True,
            "local_files_only": local_only,
        }
        try:
            return AutoModelForObjectDetection.from_pretrained(
                plan["checkpoint_id"],
                use_kernels=False,
                **common_kwargs,
            )
        except TypeError:
            return AutoModelForObjectDetection.from_pretrained(
                plan["checkpoint_id"],
                **common_kwargs,
            )

    try:
        model = _load_pretrained_det(local_only=True)
    except OSError:
        model = _load_pretrained_det(local_only=False)

    train_ds = CocoHFDetectionDataset(
        coco_json_path=train_json,
        images_dir=coco_root / "train",
        image_processor=image_processor,
        is_train=True,
        aug_profile=detr_cfg["aug_profile"],
        seed=plan["seed"],
        target_size=imgsz,
    )
    val_ds = CocoHFDetectionDataset(
        coco_json_path=val_json,
        images_dir=coco_root / "valid",
        image_processor=image_processor,
        is_train=False,
        aug_profile="none",
        seed=plan["seed"],
        target_size=imgsz,
    )

    steps_per_epoch = max(1, math.ceil(len(train_ds) / max(1, plan["effective_batch_size"])))
    warmup_steps = max(0, int(round(detr_cfg["warmup_epochs"] * steps_per_epoch)))
    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and plan["precision"] == "bf16")
    use_fp16 = bool(use_cuda and plan["precision"] == "fp16")

    training_args = TrainingArguments(
        output_dir=str(trainer_tmp),
        num_train_epochs=float(plan["epochs"]),
        per_device_train_batch_size=int(plan["micro_batch_size"]),
        per_device_eval_batch_size=int(plan["micro_batch_size"]),
        gradient_accumulation_steps=int(plan["grad_accum_steps"]),
        learning_rate=float(detr_cfg["lr"]),
        weight_decay=float(detr_cfg["weight_decay"]),
        lr_scheduler_type=str(detr_cfg["lr_scheduler"]),
        warmup_steps=warmup_steps,
        max_grad_norm=float(detr_cfg["max_grad_norm"]),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_num_workers=int(plan["num_workers"]),
        dataloader_pin_memory=bool(use_cuda),
        seed=int(plan["seed"]),
        data_seed=int(plan["seed"]),
        report_to=[],
    )

    history_cb = RecipeTrainingCallback(
        model=model,
        freeze_backbone_epochs=int(detr_cfg["freeze_backbone_epochs"]),
    )
    trainer = DifferentialLRTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_hf_detection_collate_fn(),
        processing_class=image_processor,
        callbacks=[history_cb],
        lr_backbone=float(detr_cfg["lr_backbone"]),
    )

    reset_peak_vram_stats()
    t0 = time.perf_counter()
    resume_ckpts = sorted(trainer_tmp.glob("checkpoint-*")) if trainer_tmp.is_dir() else []
    trainer.train(resume_from_checkpoint=True if resume_ckpts else None)
    train_time_s = round(time.perf_counter() - t0, 3)
    peak_vram_mb = get_peak_vram_mb()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(ckpt_dir))
    image_processor.save_pretrained(str(ckpt_dir))
    if trainer_tmp.exists():
        shutil.rmtree(trainer_tmp, ignore_errors=True)

    # Giải phóng trainer khỏi VRAM trước khi chạy sweep đánh giá
    del trainer, model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    epoch_history = [
        history_cb.epoch_records[ep] for ep in sorted(history_cb.epoch_records.keys())
    ]

    detector = HFTransformersDetector(
        model_key=plan["model_key"],
        checkpoint_id=str(ckpt_dir),
        coco_to_vn6=False,
        taxonomy=cfg.taxonomy,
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
        "train_images": len(train_ds),
        "val_images": len(val_ds),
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
        "checkpoint_path": str(ckpt_dir),
    }
    save_run_artifacts(run_dir, summary, epoch_history, sweep_rows)
    del detector
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return summary
