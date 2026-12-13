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

import ipaddress
import os
import re
import socket
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from fastapi import HTTPException, UploadFile, status

from vn_traffic.camera_stream import parse_webcam_index

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv"})
ALLOWED_NETWORK_SCHEMES: frozenset[str] = frozenset(
    {"rtsp", "rtsps", "rtmp", "rtmps", "http", "https"}
)
DEFAULT_MAX_UPLOAD_BYTES: int = 250 * 1024 * 1024  # 250 MB
UPLOAD_CHUNK_BYTES: int = 1024 * 1024  # 1 MB per chunk

# Khớp authority có credentials TRƯỚC khi gọi urlsplit (xử lý được pass chứa @, #, ?, /)
# Ràng buộc chặt: username KHÔNG được là IPv4, IPv6 bracket, localhost hay domain có dấu chấm,
# và phần sau dấu `:` KHÔNG được là `:port` kết thúc ngay bằng `/`, `?`, `#` (chống SSRF bypass `http://169.254.169.254:80/?x=@8.8.8.8`).
_URI_CRED_RE = re.compile(
    r"((?:rtsp|rtsps|rtmp|rtmps|https?|postgres(?:ql)?(?:\+[a-z0-9_]+)?|sqlite)://)"
    r"(?!(?:\d{1,3}\.){3}\d{1,3}(?:[:/\?#\s]|$))"
    r"(?!\[)"
    r"(?!localhost(?:[:/\?#\s]|$))"
    r"(?![A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?:[:/\?#\s]|$))"
    r"([^/\?#\s:@]+(?::(?!\d+[/\?#\s])[^\s]*?)?)@"
    r"((?:\[[0-9a-fA-F:]+\]|localhost|\d{1,3}(?:\.\d{1,3}){3}|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
    r"(?::\d{1,5})?(?=[/\?#\s]|$))"
)
_CREDENTIAL_FALLBACK_RE = re.compile(
    r"((?:rtsp|rtsps|rtmp|rtmps|https?|postgres(?:ql)?(?:\+[a-z0-9_]+)?)://)([^/\?#\s@]+)@"
)
_BANNED_SSRF_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "instance-data",
    }
)
_INTERNAL_DOMAIN_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".internal",
    ".local",
    ".lan",
    ".corp",
    ".home",
    ".intranet",
)
_PRIVATE_LAN_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)
_HTTP_SSRF_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_STREAM_LAN_SCHEMES: frozenset[str] = frozenset({"rtsp", "rtsps", "rtmp", "rtmps"})
_TRUE_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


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
    if raw.startswith("enc:"):
        return "[ENCRYPTED_STREAM_URI]"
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


def _is_obfuscated_ip_hostname(hostname: str) -> bool:
    if hostname.isdigit() or hostname.startswith("0x"):
        return True
    if "." in hostname:
        parts = hostname.split(".")
        if all(p.startswith("0x") or p.isdigit() for p in parts):
            if len(parts) != 4:
                return True
            for part in parts:
                if part.startswith("0x") or (len(part) > 1 and part.startswith("0")):
                    return True
    return False


def _is_rfc1918_or_ula(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return any(ip_obj in net for net in _PRIVATE_LAN_NETWORKS)


def _validate_resolved_ip_no_ssrf(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    scheme: str,
    allow_lan: bool,
) -> None:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if (
        ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_unspecified
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or str(ip_obj) == "100.100.100.200"
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Chặn SSRF: không cho phép kết nối tới địa chỉ loopback, link-local hoặc metadata.",
        )

    if not ip_obj.is_global:
        if scheme in _HTTP_SSRF_SCHEMES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chặn SSRF: không cho phép HTTP(S) truy cập địa chỉ mạng nội bộ hoặc phi công cộng.",
            )
        if scheme in _STREAM_LAN_SCHEMES:
            if not (allow_lan and _is_rfc1918_or_ula(ip_obj)):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Chặn SSRF: địa chỉ stream không thuộc dải LAN cho phép hoặc bị khóa cấu hình.",
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chặn SSRF: chỉ cho phép địa chỉ IP định tuyến toàn cầu (global).",
            )


def _extract_ssrf_candidate_hosts(raw_uri: str) -> tuple[str, list[str]]:
    """Trích xuất scheme và danh sách mọi candidate hostname từ URI thô để chống parser differential."""
    cleaned = str(raw_uri or "").strip()
    if "://" not in cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="URI nguồn mạng không hợp lệ.",
        )

    scheme_part, rest = cleaned.split("://", 1)
    scheme = scheme_part.strip().lower()
    if not rest:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="URI nguồn mạng thiếu authority.",
        )

    raw_authority_prefix = re.split(r"[/\?#]", rest, maxsplit=1)[0]
    candidates: list[str] = []

    # Kiểm tra xem có phải mật khẩu đặc biệt chứa `/`, `?`, `#` hợp lệ hay không:
    # Chỉ hợp lệ khi trước `:` đầu tiên là username thuần (không dấu chấm, không `[`, không localhost, không số IP)
    # và phần sau `:` trong raw_authority_prefix KHÔNG phải số hiệu cổng thuần túy.
    has_special_char_creds = False
    if ":" in raw_authority_prefix and "@" in rest:
        left_token, right_token = raw_authority_prefix.split(":", 1)
        left_lower = left_token.strip().lower()
        if (
            left_lower
            and "." not in left_lower
            and not left_lower.startswith("[")
            and left_lower not in _BANNED_SSRF_HOSTNAMES
            and not _is_obfuscated_ip_hostname(left_lower)
            and not right_token.isdigit()
        ):
            has_special_char_creds = True

    if not has_special_char_creds:
        # Tuân thủ nghiêm ngặt RFC 3986: authority kết thúc trước `/`, `?`, `#` đầu tiên
        host_port = raw_authority_prefix.rsplit("@", 1)[-1]
        try:
            rfc_parsed = urlsplit(f"{scheme}://{host_port}")
            if rfc_parsed.hostname:
                candidates.append(rfc_parsed.hostname)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="URI nguồn mạng không hợp lệ.",
            ) from exc

    # Luôn kiểm tra thêm kết quả sau mask_stream_uri (bảo vệ kép cả 2 nhánh parser)
    scrubbed = mask_stream_uri(cleaned)
    try:
        parsed_scrubbed = urlsplit(scrubbed)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="URI nguồn mạng không hợp lệ.",
        ) from exc

    if parsed_scrubbed.hostname:
        candidates.append(parsed_scrubbed.hostname)

    unique_hosts: list[str] = []
    for h in candidates:
        norm = h.strip().rstrip(".").lower()
        if norm and norm not in unique_hosts:
            unique_hosts.append(norm)
    return scheme, unique_hosts


def validate_remote_host_no_ssrf(
    uri: str,
    *,
    allow_private_lan_streams: bool | None = None,
    strict_dns: bool | None = None,
) -> None:
    """Kiểm tra chống SSRF cho các URI mạng (`rtsp`, `rtsps`, `rtmp`, `rtmps`, `http`, `https`)."""
    allow_lan = (
        allow_private_lan_streams
        if allow_private_lan_streams is not None
        else (
            os.environ.get("VN_TOLL_ALLOW_PRIVATE_LAN_RTSP", "true").strip().lower()
            in _TRUE_ENV_VALUES
        )
    )
    if strict_dns is not None:
        resolved_strict_dns = strict_dns
    elif "VN_TOLL_STRICT_DNS_SSRF" in os.environ:
        resolved_strict_dns = (
            os.environ.get("VN_TOLL_STRICT_DNS_SSRF", "").strip().lower() in _TRUE_ENV_VALUES
        )
    else:
        resolved_strict_dns = (
            os.environ.get("VN_TOLL_ENV", "development").strip().lower() == "production"
        )

    scheme, candidate_hosts = _extract_ssrf_candidate_hosts(uri)
    if not candidate_hosts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="URI nguồn mạng thiếu hostname hợp lệ.",
        )

    for hostname in candidate_hosts:
        if hostname in _BANNED_SSRF_HOSTNAMES or hostname.endswith(_INTERNAL_DOMAIN_SUFFIXES):
            # Ngoại lệ duy nhất trong dev/test cho `.local` RTSP/RTMP LAN khi allow_lan=True và không phải `.localhost`/`.internal`
            is_allowed_lan_mdns = (
                hostname.endswith(".local")
                and scheme in _STREAM_LAN_SCHEMES
                and allow_lan
                and not resolved_strict_dns
            )
            if not is_allowed_lan_mdns:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Chặn SSRF: hostname '{hostname}' bị cấm.",
                )

        if _is_obfuscated_ip_hostname(hostname):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chặn SSRF: không cho phép địa chỉ IP dạng số nguyên/hex/octal.",
            )

        hostname_no_zone = hostname.split("%", 1)[0]
        try:
            ip_literal = ipaddress.ip_address(hostname_no_zone)
        except ValueError:
            ip_literal = None

        if ip_literal is not None:
            _validate_resolved_ip_no_ssrf(ip_literal, scheme, allow_lan)
            continue

        try:
            addr_infos = socket.getaddrinfo(hostname_no_zone, None)
        except socket.gaierror as exc:
            if resolved_strict_dns or hostname_no_zone.endswith((".internal", ".localhost")):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Chặn SSRF: không thể phân giải DNS cho hostname '{hostname_no_zone}'.",
                ) from exc
            continue

        for info in addr_infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(ip_str)
            except ValueError:
                continue
            _validate_resolved_ip_no_ssrf(resolved_ip, scheme, allow_lan)


def mask_secret_token(token: str | None) -> str | None:
    """Che giấu chuỗi bí mật (vd: Telegram Bot Token) trước khi trả ra API response."""
    if token is None:
        return None
    cleaned = str(token).strip()
    if not cleaned:
        return None
    if len(cleaned) <= 6:
        return "****"
    return f"***{cleaned[-4:]}"


def validate_webhook_url(url: str | None) -> str | None:
    """Kiểm tra URL Webhook chỉ cho phép HTTP/HTTPS công cộng (chống SSRF nội bộ/metadata)."""
    if url is None:
        return None
    cleaned = str(url).strip()
    if not cleaned:
        return None
    if "://" not in cleaned:
        raise ValueError("Webhook URL phải bắt đầu bằng 'http://' hoặc 'https://'.")
    scheme = cleaned.split("://", 1)[0].strip().lower()
    if scheme not in _HTTP_SSRF_SCHEMES:
        raise ValueError(
            f"Giao thức Webhook '{scheme}://' không hợp lệ. Chỉ cho phép 'http://' hoặc 'https://'."
        )
    validate_remote_host_no_ssrf(cleaned, allow_private_lan_streams=False)
    return cleaned


def validate_stream_or_video_source(
    uri: str,
    allowed_local_dirs: list[Path],
    base_dir: Path | None = None,
) -> str:
    """Kiểm tra allowlist nguồn stream/video: RTSP/RTMP/HTTP(S), `webcam://0..8` hoặc file trong `data/raw/`.

    Chặn tuyệt đối `file://`, `ftp://`, path traversal `..` và các đường dẫn nhạy cảm
    như `.env`, `C:\\Windows\\...`, file database `.db`.
    """
    cleaned = str(uri or "").strip()
    if not cleaned:
        raise ValueError("Đường dẫn nguồn video/camera không được để trống.")

    if "://" in cleaned:
        scheme = cleaned.split("://", 1)[0].strip().lower()
        if scheme == "webcam":
            idx = parse_webcam_index(cleaned)
            return f"webcam://{idx}"
        if scheme not in ALLOWED_NETWORK_SCHEMES:
            raise ValueError(
                f"Giao thức '{scheme}://' không được phép. "
                f"Chỉ hỗ trợ: {sorted(ALLOWED_NETWORK_SCHEMES | {'webcam'})}"
            )
        validate_remote_host_no_ssrf(cleaned)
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
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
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
