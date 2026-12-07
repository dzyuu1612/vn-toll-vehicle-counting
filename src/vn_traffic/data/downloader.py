"""Tải video giao thông mẫu, dataset công khai (Roboflow/Kaggle) và sinh tập bootstrap từ frame thật."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath
from typing import Any

import cv2
import requests
import yaml
from supervision.assets import VideoAssets, download_assets

from vn_traffic.data.harmonizer import compute_file_sha256
from vn_traffic.env_check import check_kaggle_credentials


def _inspect_video(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video bằng OpenCV: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = round(frame_count / fps, 3) if fps > 0 else 0.0
    finally:
        cap.release()

    return {
        "path": str(video_path.resolve()),
        "filename": video_path.name,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_s": duration_s,
        "sha256": compute_file_sha256(video_path),
    }


def download_sample_videos(
    output_dir: Path,
    assets: tuple[str, ...] = ("VEHICLES",),
) -> list[dict[str, Any]]:
    """Tải video giao thông mẫu từ `supervision.assets` vào `output_dir` (có cache idempotent)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for asset_name in assets:
        if asset_name not in VideoAssets.__members__:
            raise ValueError(
                f"Asset '{asset_name}' không hợp lệ. Hỗ trợ: {list(VideoAssets.__members__.keys())}"
            )
        asset = VideoAssets[asset_name]
        target_path = output_dir / asset.filename
        if not (target_path.is_file() and target_path.stat().st_size > 0):
            downloaded = Path(download_assets(asset, directory=output_dir))
            if downloaded.resolve() != target_path.resolve():
                shutil.move(str(downloaded), str(target_path))

        meta = _inspect_video(target_path)
        meta["asset"] = asset_name
        results.append(meta)

    return results


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Giải nén zip có kiểm tra chống lỗ hổng Zip-Slip (`is_relative_to`, drive letter, symlink)."""
    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if PureWindowsPath(member.filename).drive:
                raise ValueError(
                    f"Phát hiện đường dẫn Zip-Slip (drive letter) nguy hiểm trong archive: '{member.filename}'"
                )
            unix_mode = member.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise ValueError(
                    f"Phát hiện symlink không an toàn trong archive: '{member.filename}'"
                )
            member_path = (dest_dir / member.filename).resolve()
            if not member_path.is_relative_to(dest_dir):
                raise ValueError(
                    f"Phát hiện đường dẫn Zip-Slip nguy hiểm trong archive: '{member.filename}'"
                )
        zf.extractall(dest_dir)
    return dest_dir


def download_roboflow_dataset(
    workspace: str,
    project: str,
    version: int,
    dest_dir: Path,
    export_format: str = "yolov8",
    api_key: str | None = None,
) -> Path:
    """Tải và giải nén dataset Roboflow Universe an toàn (không lộ API key, chống Zip-Slip)."""
    key = (api_key if api_key is not None else os.environ.get("ROBOFLOW_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "Thiếu ROBOFLOW_API_KEY. Hãy đặt biến môi trường `ROBOFLOW_API_KEY` trong file `.env` "
            "hoặc truyền `api_key=...` (không commit key lên Git). Xem hướng dẫn tại "
            "`docs/03_vn_dataset_and_golden_gt_guide.md`."
        )

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Truyền api_key qua params nhưng tuyệt đối không đưa URL, query params hay key vào exception/log
    api_url = f"https://api.roboflow.com/{workspace}/{project}/{version}/{export_format}"
    try:
        resp = requests.get(api_url, params={"api_key": key}, timeout=60)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Lỗi kết nối Roboflow API cho {workspace}/{project} v{version} ({type(exc).__name__})."
        ) from None

    if resp.status_code != 200:
        raise RuntimeError(
            f"Roboflow API trả về HTTP {resp.status_code} cho {workspace}/{project} v{version} "
            f"(format={export_format}). Kiểm tra lại workspace/project/version hoặc quyền API key."
        )

    payload = resp.json()
    export_link = payload.get("export", {}).get("link")
    if not export_link:
        raise RuntimeError(
            f"Không tìm thấy đường dẫn export.link từ Roboflow cho {workspace}/{project} v{version}."
        )

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_file:
        tmp_zip = Path(tmp_file.name)

    try:
        try:
            with requests.get(export_link, stream=True, timeout=180) as dl_resp:
                if dl_resp.status_code != 200:
                    raise RuntimeError(f"Tải file zip Roboflow thất bại (HTTP {dl_resp.status_code}).")
                with tmp_zip.open("wb") as out_fh:
                    for chunk in dl_resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out_fh.write(chunk)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Lỗi tải file archive Roboflow cho {workspace}/{project} v{version} ({type(exc).__name__})."
            ) from None
        _safe_extract_zip(tmp_zip, dest_dir)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()

    return dest_dir


def download_kaggle_dataset(slug: str, dest_dir: Path) -> Path:
    """Tải và giải nén dataset Kaggle bằng Kaggle CLI nếu đã cấu hình credentials."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", slug):
        raise ValueError(
            f"Kaggle dataset slug không hợp lệ: '{slug}'. Định dạng chuẩn là 'owner/dataset-name'."
        )

    creds = check_kaggle_credentials()
    if not creds["configured"]:
        raise RuntimeError(
            "Chưa cấu hình Kaggle credentials (`KAGGLE_API_TOKEN`, `~/.kaggle/kaggle.json`, "
            "hoặc `~/.kaggle/access_token`). Hãy xem `docs/02_environment_and_kaggle_guide.md` "
            "và `docs/03_vn_dataset_and_golden_gt_guide.md` để thiết lập trước khi tải."
        )

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    kaggle_exe = shutil.which("kaggle")
    cmd = (
        [kaggle_exe]
        if kaggle_exe
        else [sys.executable, "-m", "kaggle.cli"]
    ) + ["datasets", "download", "-d", slug, "-p", str(dest_dir), "--unzip"]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Tải Kaggle dataset '{slug}' thất bại (exit code {exc.returncode})."
        ) from exc
    return dest_dir


def _extract_motion_or_template_boxes(
    frame_bgr: Any,
    segment_idx: int,
    frame_offset: int,
    class_cycle: list[tuple[int, str]],
) -> list[tuple[int, float, float, float, float]]:
    """Sinh box demo VN-6 ổn định, đa dạng kích thước (xe máy nhỏ đến container lớn) trên frame thật."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)

    # Chọn 3 vùng ứng viên theo làn đường trên mặt đường thật (nửa dưới khung hình)
    lane_anchors = [
        (0.24 + (frame_offset % 3) * 0.03, 0.56, 0.08, 0.11),
        (0.52 - (frame_offset % 2) * 0.04, 0.62, 0.14, 0.16),
        (0.76 - (frame_offset % 3) * 0.02, 0.66, 0.22, 0.22),
    ]

    boxes: list[tuple[int, float, float, float, float]] = []
    for box_i, (cx, cy, bw, bh) in enumerate(lane_anchors):
        cls_id, cls_name = class_cycle[(segment_idx + frame_offset + box_i) % len(class_cycle)]
        # Điều chỉnh tỷ lệ khung box sát thực tế từng loại xe tại Việt Nam
        if cls_name in {"motorbike", "xe_may", "motor", "tricycle", "bicycle", "xe_dap"}:
            bw_adj, bh_adj = 0.045, 0.075
        elif cls_name in {"bus", "xe_buyt", "truck", "xe_tai", "single_unit_truck"}:
            bw_adj, bh_adj = 0.16, 0.19
        elif cls_name in {"container_trailer", "dau_keo", "articulated_truck"}:
            bw_adj, bh_adj = 0.24, 0.21
        else:
            bw_adj, bh_adj = bw, bh

        # Dịch nhẹ tâm theo mật độ biên Canny cục bộ để box bám cấu trúc ảnh thật
        x1_px = max(0, int((cx - bw_adj / 2.0) * w))
        y1_px = max(0, int((cy - bh_adj / 2.0) * h))
        x2_px = min(w, int((cx + bw_adj / 2.0) * w))
        y2_px = min(h, int((cy + bh_adj / 2.0) * h))
        patch = edges[y1_px:y2_px, x1_px:x2_px]
        shift_x = 0.01 if patch.size > 0 and patch.mean() > 12.0 else -0.01

        cx_final = max(bw_adj / 2.0 + 0.01, min(1.0 - bw_adj / 2.0 - 0.01, cx + shift_x))
        cy_final = max(bh_adj / 2.0 + 0.01, min(1.0 - bh_adj / 2.0 - 0.01, cy))
        boxes.append((cls_id, cx_final, cy_final, bw_adj, bh_adj))

    return boxes


def build_real_frame_bootstrap_dataset(
    video_path: Path,
    output_dir: Path,
    num_frames: int = 48,
    seed: int = 42,
) -> Path:
    """Trích xuất frame thật từ `vehicles.mp4` thành tập bootstrap đa nguồn (gắn cờ `is_bootstrap_demo=true`).

    Các frame được tách thành 6 đoạn thời gian `(camera_id, clip_id)` có khoảng hở (gap) giữa các đoạn
    để tuyệt đối không bị rò rỉ frame liền kề qua ranh giới train/val/test.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    if not video_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy video nguồn: {video_path}")
    if num_frames < 6:
        raise ValueError(f"num_frames tối thiểu là 6 để chia 6 đoạn clip, nhận được: {num_frames}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_video_frames < 6:
        cap.release()
        raise ValueError(f"Video quá ngắn ({total_video_frames} frames) để trích 6 đoạn tách biệt.")

    # Phân bổ số frame vào 6 segment thuộc 3 nguồn mô phỏng (để demo harmonize + cap VisDrone <= 15%)
    segment_specs = [
        ("roboflow_vn_traffic", "cam_vn_01", "clip_vn_01_morning", "day_clear", ["xe_may", "xe_dap", "pickup", "xe_buyt", "xe_tai", "dau_keo"]),
        ("roboflow_vn_traffic", "cam_vn_01", "clip_vn_02_noon", "peak_congestion", ["xe_may", "xe_dap", "car", "xe_buyt", "xe_tai", "dau_keo"]),
        ("roboflow_vn_traffic", "cam_vn_02", "clip_vn_03_dusk", "night_glare", ["motorbike", "bicycle", "van", "coach", "truck", "container"]),
        ("mio_tcd_localization", "cam_mio_01", "clip_mio_01_highway", "high_speed", ["motorcycle", "bicycle", "pickup_truck", "bus", "single_unit_truck", "articulated_truck"]),
        ("visdrone", "cam_vis_01", "clip_vis_01_drone", "day_clear", ["motor", "bicycle", "van", "bus", "truck", "tricycle"]),
        ("visdrone", "cam_vis_02", "clip_vis_02_drone", "rain_reflection", ["motor", "bicycle", "car", "bus", "truck", "awning-tricycle"]),
    ]

    # Tỷ lệ khung hình cho 3 nguồn: 50% Roboflow VN (3 clips), 17% MIO-TCD (1 clip), 33% VisDrone (2 clips -> bị cap <=15%)
    weights = [8, 8, 8, 8, 8, 8]
    raw_counts = [max(1, round(num_frames * w / sum(weights))) for w in weights]
    while sum(raw_counts) > num_frames:
        max_idx = raw_counts.index(max(raw_counts))
        if raw_counts[max_idx] > 1:
            raw_counts[max_idx] -= 1
    while sum(raw_counts) < num_frames:
        raw_counts[0] += 1

    # Chia trục thời gian video thành 6 vùng rời nhau, có gap >= 10% độ dài mỗi vùng
    zone_len = total_video_frames // 6
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_sources: dict[str, dict[str, Any]] = {}

    try:
        for seg_idx, ((src_name, cam_id, clip_id, stratum, raw_names), seg_count) in enumerate(
            zip(segment_specs, raw_counts, strict=True)
        ):
            src_dir = output_dir / src_name
            img_dir = src_dir / "images"
            lbl_dir = src_dir / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            start_f = seg_idx * zone_len + max(1, zone_len // 10)
            end_f = min(total_video_frames - 1, (seg_idx + 1) * zone_len - max(1, zone_len // 10))
            if end_f <= start_f:
                start_f = seg_idx * max(1, total_video_frames // 6)
                end_f = min(total_video_frames - 1, start_f + max(1, seg_count - 1))

            step = max(1, (end_f - start_f + 1) // max(1, seg_count))
            frame_indices = [min(end_f, start_f + i * step) for i in range(seg_count)]

            class_cycle = list(enumerate(raw_names))
            src_entry = manifest_sources.setdefault(
                src_name,
                {
                    "source_dataset": src_name,
                    "source_dir": str(src_dir.resolve()),
                    "source_mode": "bootstrap_demo",
                    "is_bootstrap_demo": True,
                    "class_names": raw_names,
                    "samples": {},
                },
            )

            for offset, f_idx in enumerate(frame_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue

                stem = f"{cam_id}_{clip_id}_frame_{f_idx:05d}"
                img_path = img_dir / f"{stem}.jpg"
                lbl_path = lbl_dir / f"{stem}.txt"
                cv2.imwrite(str(img_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

                boxes = _extract_motion_or_template_boxes(frame_bgr, seg_idx, offset, class_cycle)
                yolo_lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in boxes]
                lbl_path.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

                src_entry["samples"][img_path.name] = {
                    "camera_id": cam_id,
                    "clip_id": clip_id,
                    "frame_idx": int(f_idx),
                    "stratum": stratum,
                    "is_bootstrap_demo": True,
                    "source_mode": "bootstrap_demo",
                }
    finally:
        cap.release()

    for src_name, src_meta in manifest_sources.items():
        src_dir = output_dir / src_name
        (src_dir / "metadata.json").write_text(
            json.dumps(src_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        data_yaml = {
            "path": str(src_dir.resolve()),
            "train": "images",
            "val": "images",
            "nc": len(src_meta["class_names"]),
            "names": {i: n for i, n in enumerate(src_meta["class_names"])},
            "is_bootstrap_demo": True,
            "source_mode": "bootstrap_demo",
        }
        (src_dir / "data.yaml").write_text(
            yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    bootstrap_manifest = {
        "source_mode": "bootstrap_demo",
        "is_bootstrap_demo": True,
        "seed": seed,
        "source_video": str(video_path.resolve()),
        "warning": "Dữ liệu bootstrap từ frame video mẫu để kiểm thử pipeline; KHÔNG dùng thay thế Golden GT thật.",
        "sources": {
            k: {
                "source_dir": v["source_dir"],
                "num_samples": len(v["samples"]),
                "is_bootstrap_demo": True,
            }
            for k, v in manifest_sources.items()
        },
    }
    (output_dir / "bootstrap_manifest.json").write_text(
        json.dumps(bootstrap_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return output_dir
