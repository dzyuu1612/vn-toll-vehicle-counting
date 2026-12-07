"""Tiện ích bảo mật sớm (Early Security Hygiene - Step 7/9).

Bao gồm:
1. `mask_stream_uri` & `sanitize_text_credentials`: che giấu thông tin đăng nhập
   `user:pass` trong URI `rtsp://`, `http://`, `postgresql://` (kể cả mật khẩu chứa
   `@`, `#`, `?`, `/`) trước khi trả qua API hoặc ghi vào DB/log.
2. `validate_stream_or_video_source` & `validate_weights_path`: danh sách trắng
   (allowlist) URI mạng và đường dẫn cục bộ nằm chặt trong `data/raw/`, `weights/`, `runs/`.
3. `validate_and_save_upload`: kiểm tra đuôi file, MIME type, path traversal và
   giới hạn kích thước theo luồng (chunked streaming) vào `data/raw/uploads`.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from fastapi import HTTPException, UploadFile, status

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv"})
ALLOWED_NETWORK_SCHEMES: frozenset[str] = frozenset(
    {"rtsp", "rtsps", "rtmp", "rtmps", "http", "https"}
)
DEFAULT_MAX_UPLOAD_BYTES: int = 250 * 1024 * 1024  # 250 MB
UPLOAD_CHUNK_BYTES: int = 1024 * 1024  # 1 MB per chunk

# Khớp authority có credentials TRƯỚC khi gọi urlsplit (xử lý được pass chứa @, #, ?, /)
_URI_CRED_RE = re.compile(
    r"((?:rtsp|rtsps|rtmp|rtmps|https?|postgres(?:ql)?(?:\+[a-z0-9_]+)?|sqlite)://)"
    r"([^/\?#\s:@]+(?::[^\s]*?)?)@"
    r"((?:\[[0-9a-fA-F:]+\]|localhost|\d{1,3}(?:\.\d{1,3}){3}|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
    r"(?::\d{1,5})?(?=[/\?#\s]|$))"
)
_CREDENTIAL_FALLBACK_RE = re.compile(
    r"((?:rtsp|rtsps|rtmp|rtmps|https?|postgres(?:ql)?(?:\+[a-z0-9_]+)?)://)([^/@\s]+)@"
)


def sanitize_text_credentials(text: str | None) -> str:
    """Che toàn bộ `scheme://user:pass@host` nhúng trong chuỗi thông báo lỗi hoặc log."""
    if not text:
        return ""
    return _URI_CRED_RE.sub(r"\1***:***@\3", str(text))


def mask_stream_uri(uri: str | None) -> str:
    """Ẩn `username:password` trong `rtsp://`, `rtmp://` hoặc `http(s)://` thành `***:***`."""
    if not uri:
        return ""
    raw = str(uri).strip()
    if "://" not in raw:
        return raw

    # Bước 1: Regex trước urlsplit để không bị hỏng khi mật khẩu chứa #, ?, / hoặc @
    masked = _URI_CRED_RE.sub(r"\1***:***@\3", raw)

    # Bước 2: Dùng urlsplit dự phòng cho hostname đơn (không dấu chấm, không localhost)
    try:
        parsed = urlsplit(masked)
        if parsed.username is not None or parsed.password is not None:
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            host_port = f"{host}:{parsed.port}" if parsed.port is not None else host
            masked_netloc = f"***:***@{host_port}"
            return urlunsplit(
                (parsed.scheme, masked_netloc, parsed.path, parsed.query, parsed.fragment)
            )
        return masked
    except ValueError:
        return _CREDENTIAL_FALLBACK_RE.sub(r"\1***:***@", masked)


def _infer_base_dirs(allowed_dirs: list[Path], base_dir: Path | None) -> list[Path]:
    candidates: list[Path] = []
    if base_dir is not None:
        candidates.append(base_dir.resolve())
    for d in allowed_dirs:
        resolved_d = d.resolve()
        candidates.extend([resolved_d.parent, resolved_d.parent.parent])
    candidates.append(Path.cwd().resolve())
    # Khử trùng nhưng giữ nguyên thứ tự ưu tiên
    unique: list[Path] = []
    seen: set[Path] = set()
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def _resolve_within_allowed_dirs(
    raw_path: str,
    allowed_dirs: list[Path],
    base_dir: Path | None = None,
) -> Path | None:
    resolved_allowed = [d.resolve() for d in allowed_dirs]
    p = Path(raw_path)
    if p.is_absolute():
        resolved = p.resolve()
        if any(resolved.is_relative_to(d) for d in resolved_allowed):
            return resolved
        return None

    for base in _infer_base_dirs(resolved_allowed, base_dir):
        candidate = (base / p).resolve()
        if any(candidate.is_relative_to(d) for d in resolved_allowed):
            return candidate
    return None


def validate_stream_or_video_source(
    uri: str,
    allowed_local_dirs: list[Path],
    base_dir: Path | None = None,
) -> str:
    """Kiểm tra allowlist nguồn stream/video: chỉ cho phép RTSP/RTMP/HTTP(S) hoặc file trong `data/raw/`.

    Chặn tuyệt đối `file://`, `ftp://`, path traversal `..` và các đường dẫn nhạy cảm
    như `.env`, `C:\\Windows\\...`, file database `.db`.
    """
    cleaned = str(uri or "").strip()
    if not cleaned:
        raise ValueError("Đường dẫn nguồn video/camera không được để trống.")

    if "://" in cleaned:
        scheme = cleaned.split("://", 1)[0].strip().lower()
        if scheme not in ALLOWED_NETWORK_SCHEMES:
            raise ValueError(
                f"Giao thức '{scheme}://' không được phép. "
                f"Chỉ hỗ trợ: {sorted(ALLOWED_NETWORK_SCHEMES)}"
            )
        return cleaned

    if ".." in Path(cleaned).parts:
        raise ValueError("Đường dẫn cục bộ không được chứa '..' (path traversal).")

    resolved = _resolve_within_allowed_dirs(cleaned, allowed_local_dirs, base_dir=base_dir)
    if resolved is None:
        raise ValueError(
            "Nguồn video cục bộ phải nằm trong thư mục `data/raw/` cho phép."
        )
    return cleaned


def validate_weights_path(
    weights_path: str | None,
    allowed_dirs: list[Path],
    base_dir: Path | None = None,
) -> str | None:
    """Kiểm tra đường dẫn file trọng số phải nằm chặt trong `weights/` hoặc `runs/`."""
    if weights_path is None:
        return None
    cleaned = str(weights_path).strip()
    if not cleaned:
        return None

    if "://" in cleaned:
        raise ValueError("weights_path không chấp nhận URL từ xa, chỉ chấp nhận file nội bộ.")
    if ".." in Path(cleaned).parts:
        raise ValueError("weights_path không được chứa '..' (path traversal).")

    resolved = _resolve_within_allowed_dirs(cleaned, allowed_dirs, base_dir=base_dir)
    if resolved is None:
        raise ValueError("weights_path phải nằm trong thư mục `weights/` hoặc `runs/`.")
    return cleaned


async def validate_and_save_upload(
    upload_file: UploadFile,
    dest_dir: Path,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> tuple[Path, int]:
    """Kiểm tra an toàn video upload và lưu bằng tên UUID vào `dest_dir`."""
    raw_name = (upload_file.filename or "").strip()
    if not raw_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tên file upload không được để trống.",
        )

    if ".." in raw_name or "/" in raw_name or "\\" in raw_name or raw_name.startswith("."):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tên file không hợp lệ (phát hiện ký tự đường dẫn / path traversal).",
        )

    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Định dạng file '{ext or 'unknown'}' không được hỗ trợ. "
                f"Chỉ chấp nhận: {sorted(ALLOWED_VIDEO_EXTENSIONS)}"
            ),
        )

    content_type = (upload_file.content_type or "").lower().split(";")[0].strip()
    if content_type and not (
        content_type.startswith("video/") or content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"MIME type '{content_type}' không hợp lệ cho video upload.",
        )

    resolved_dest = dest_dir.resolve()
    resolved_dest.mkdir(parents=True, exist_ok=True)
    target_path = (resolved_dest / f"{uuid.uuid4()}{ext}").resolve()
    if not target_path.is_relative_to(resolved_dest):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Đường dẫn lưu file vượt ngoài thư mục upload cho phép.",
        )

    total_bytes = 0
    try:
        with target_path.open("wb") as out_fh:
            while True:
                chunk = await upload_file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File vượt quá giới hạn dung lượng tối đa ({max_bytes} bytes).",
                    )
                out_fh.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File upload rỗng (0 bytes).",
            )
    except HTTPException:
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi lưu file upload: {sanitize_text_credentials(str(exc))}",
        ) from exc

    return target_path, total_bytes
