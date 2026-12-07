"""Bảo mật Step 9: Fernet encryption-at-rest, JWT/API-Key/Cookie Auth, 3-Role RBAC, Rate Limit & OWASP Headers."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

import jwt
from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException, Request, WebSocket, status
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

ENCRYPTED_URI_PREFIX: str = "enc:"
_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})

RoleLiteral = Literal["auditor", "operator", "admin"]
ROLE_RANK: dict[RoleLiteral, int] = {
    "auditor": 1,
    "operator": 2,
    "admin": 3,
}

_CONFIGURED_FERNET_KEY: str | None = None
_FERNET_LOCK = threading.Lock()


def generate_fernet_key() -> str:
    """Sinh khóa Fernet Base64url 32-byte chuẩn AES-128-CBC + HMAC-SHA256."""
    return Fernet.generate_key().decode("ascii")


def configure_fernet_key(key: str | None) -> None:
    """Thiết lập khóa Fernet cấp tiến trình (dùng trong `create_app` hoặc test)."""
    global _CONFIGURED_FERNET_KEY
    cleaned = key.strip() if isinstance(key, str) else None
    with _FERNET_LOCK:
        _CONFIGURED_FERNET_KEY = cleaned or None


def get_active_fernet_key() -> str | None:
    """Lấy khóa Fernet đang hoạt động từ cấu hình tiến trình hoặc `VN_TOLL_FERNET_KEY`."""
    with _FERNET_LOCK:
        if _CONFIGURED_FERNET_KEY:
            return _CONFIGURED_FERNET_KEY
    env_key = os.environ.get("VN_TOLL_FERNET_KEY", "").strip()
    return env_key or None


def _is_placeholder_secret(val: str | None) -> bool:
    if not val:
        return True
    upper = val.strip().upper()
    return upper.startswith("REPLACE_WITH_") or upper in {"CHANGEME", "CHANGEME_IN_ENV"}


def encrypt_stream_uri(value: str, key: str | None = None) -> str:
    """Mã hóa `stream_uri` bằng Fernet với tiền tố `enc:` nếu có khóa hoạt động."""
    if not value or value.startswith(ENCRYPTED_URI_PREFIX):
        return value
    active_key = (key.strip() if isinstance(key, str) else None) or get_active_fernet_key()
    is_prod = os.environ.get("VN_TOLL_ENV", "development").strip().lower() == "production"
    if not active_key:
        if is_prod and "://" in value:
            raise RuntimeError(
                "VN_TOLL_ENV=production bắt buộc cấu hình VN_TOLL_FERNET_KEY để mã hóa stream_uri."
            )
        return value
    if is_prod and _is_placeholder_secret(active_key):
        raise RuntimeError(
            "VN_TOLL_FERNET_KEY đang chứa giá trị mẫu REPLACE_WITH_* không hợp lệ cho production."
        )
    try:
        token = Fernet(active_key.encode("utf-8")).encrypt(value.encode("utf-8"))
    except Exception as exc:
        raise RuntimeError("Khóa Fernet không hợp lệ khi mã hóa stream_uri.") from exc
    return f"{ENCRYPTED_URI_PREFIX}{token.decode('ascii')}"


def decrypt_stream_uri(value: str, key: str | None = None) -> str:
    """Giải mã `stream_uri` có tiền tố `enc:` bằng Fernet."""
    if not value or not value.startswith(ENCRYPTED_URI_PREFIX):
        return value
    active_key = (key.strip() if isinstance(key, str) else None) or get_active_fernet_key()
    if not active_key:
        raise RuntimeError(
            "Camera stream_uri đang được mã hóa Fernet nhưng thiếu VN_TOLL_FERNET_KEY."
        )
    token_bytes = value[len(ENCRYPTED_URI_PREFIX) :].encode("ascii")
    try:
        plain = Fernet(active_key.encode("utf-8")).decrypt(token_bytes)
    except (InvalidToken, ValueError) as exc:
        raise RuntimeError(
            "Không thể giải mã Camera stream_uri (khóa VN_TOLL_FERNET_KEY không khớp hoặc token hỏng)."
        ) from exc
    return plain.decode("utf-8")


# ---------------------------------------------------------------------------
# Password Hashing & Auth Configuration
# ---------------------------------------------------------------------------
_PBKDF2_ITERATIONS = 200_000


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Băm mật khẩu bằng PBKDF2-HMAC-SHA256 (200,000 vòng)."""
    actual_salt = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt,
        _PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${actual_salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Kiểm tra mật khẩu theo thời gian hằng (`hmac.compare_digest`)."""
    try:
        algo, iter_str, salt_hex, digest_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False

    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate, expected)


# Băm giả tính sẵn 1 lần khi nạp module để chống chênh lệch 2x PBKDF2 timing side-channel
_DUMMY_PASSWORD_HASH: str = hash_password("vn-toll-dummy-timing-guard", salt=b"vntoll_dummy_slt")


@dataclass(slots=True)
class AuthPrincipal:
    """Danh tính đã xác thực gắn với mỗi request HTTP hoặc WebSocket."""

    username: str
    role: RoleLiteral
    auth_enabled: bool
    auth_method: str = "jwt"


@dataclass(slots=True)
class AuthConfig:
    """Cấu hình xác thực JWT, API Key, Cookie và danh sách người dùng RBAC."""

    auth_enabled: bool
    jwt_secret: str
    jwt_ttl_seconds: int = 28800
    cookie_name: str = "vn_toll_access_token"
    users: dict[str, tuple[str, RoleLiteral]] = field(default_factory=dict)
    api_keys: dict[str, tuple[str, RoleLiteral]] = field(default_factory=dict)


def _validate_role(raw_role: str) -> RoleLiteral:
    role = str(raw_role).strip().lower()
    if role not in ROLE_RANK:
        raise RuntimeError(f"Vai trò RBAC không hợp lệ: '{raw_role}'.")
    return role  # type: ignore[return-value]


def load_auth_config(
    *,
    auth_enabled: bool | None = None,
    jwt_secret: str | None = None,
    users_override: dict[str, tuple[str, RoleLiteral]] | None = None,
    api_keys_override: dict[str, tuple[str, RoleLiteral]] | None = None,
) -> AuthConfig:
    """Tải cấu hình Auth từ tham số truyền vào hoặc biến môi trường."""
    if auth_enabled is not None:
        resolved_enabled = bool(auth_enabled)
    else:
        resolved_enabled = (
            os.environ.get("VN_TOLL_AUTH_ENABLED", "false").strip().lower() in _TRUE_VALUES
        )

    env_mode = os.environ.get("VN_TOLL_ENV", "development").strip().lower()
    is_prod = env_mode == "production"

    resolved_secret = (
        jwt_secret.strip()
        if jwt_secret is not None
        else os.environ.get("VN_TOLL_JWT_SECRET", "").strip()
    )
    if is_prod and (
        not resolved_secret or len(resolved_secret) < 32 or _is_placeholder_secret(resolved_secret)
    ):
        raise RuntimeError(
            "VN_TOLL_ENV=production yêu cầu VN_TOLL_JWT_SECRET thật có độ dài tối thiểu 32 ký tự (không dùng REPLACE_WITH_*)."
        )
    if is_prod and resolved_enabled and users_override is None:
        active_fernet = get_active_fernet_key()
        if not active_fernet or _is_placeholder_secret(active_fernet):
            raise RuntimeError(
                "VN_TOLL_ENV=production yêu cầu cấu hình VN_TOLL_FERNET_KEY hợp lệ (không dùng REPLACE_WITH_*)."
            )
        try:
            Fernet(active_fernet.encode("utf-8"))
        except Exception as exc:
            raise RuntimeError("VN_TOLL_FERNET_KEY không đúng định dạng khóa Fernet 32-byte base64url.") from exc
    if not resolved_secret:
        resolved_secret = secrets.token_urlsafe(48)

    raw_ttl = os.environ.get("VN_TOLL_JWT_TTL_SECONDS", "28800").strip()
    try:
        jwt_ttl_seconds = max(60, int(raw_ttl))
    except ValueError:
        jwt_ttl_seconds = 28800

    users: dict[str, tuple[str, RoleLiteral]] = {}
    if users_override is not None:
        for uname, (pwd, role) in users_override.items():
            users[uname] = (hash_password(pwd), _validate_role(role))
    else:
        users_json = os.environ.get("VN_TOLL_USERS_JSON", "").strip()
        if users_json:
            parsed_users = json.loads(users_json)
            if not isinstance(parsed_users, list):
                raise RuntimeError("VN_TOLL_USERS_JSON phải là một JSON array.")
            for entry in parsed_users:
                uname = str(entry["username"]).strip()
                pwd = str(entry["password"])
                role = _validate_role(entry["role"])
                users[uname] = (hash_password(pwd), role)
        else:
            admin_user = os.environ.get("VN_TOLL_ADMIN_USER", "admin").strip() or "admin"
            admin_pwd = os.environ.get("VN_TOLL_ADMIN_PASSWORD", "").strip()
            if not admin_pwd or (is_prod and _is_placeholder_secret(admin_pwd)):
                if is_prod and resolved_enabled:
                    raise RuntimeError(
                        "VN_TOLL_ENV=production yêu cầu cấu hình VN_TOLL_ADMIN_PASSWORD thật (không dùng REPLACE_WITH_*)."
                    )
                admin_pwd = "VnTollAdmin!2026"
            users[admin_user] = (hash_password(admin_pwd), "admin")

            op_user = os.environ.get("VN_TOLL_OPERATOR_USER", "operator").strip() or "operator"
            op_pwd = os.environ.get("VN_TOLL_OPERATOR_PASSWORD", "").strip()
            if is_prod and op_pwd and _is_placeholder_secret(op_pwd):
                raise RuntimeError("VN_TOLL_OPERATOR_PASSWORD không được dùng giá trị mẫu REPLACE_WITH_*.")
            if op_pwd or not is_prod:
                users[op_user] = (hash_password(op_pwd or "VnTollOp!2026"), "operator")

            aud_user = os.environ.get("VN_TOLL_AUDITOR_USER", "auditor").strip() or "auditor"
            aud_pwd = os.environ.get("VN_TOLL_AUDITOR_PASSWORD", "").strip()
            if is_prod and aud_pwd and _is_placeholder_secret(aud_pwd):
                raise RuntimeError("VN_TOLL_AUDITOR_PASSWORD không được dùng giá trị mẫu REPLACE_WITH_*.")
            if aud_pwd or not is_prod:
                users[aud_user] = (hash_password(aud_pwd or "VnTollAudit!2026"), "auditor")

    api_keys: dict[str, tuple[str, RoleLiteral]] = {}
    if api_keys_override is not None:
        for key_val, (uname, role) in api_keys_override.items():
            api_keys[key_val] = (uname, _validate_role(role))
    else:
        raw_api_keys = os.environ.get("VN_TOLL_API_KEYS_JSON", "").strip()
        if raw_api_keys:
            parsed_keys = json.loads(raw_api_keys)
            if not isinstance(parsed_keys, dict):
                raise RuntimeError("VN_TOLL_API_KEYS_JSON phải là một JSON object.")
            for key_val, info in parsed_keys.items():
                uname = str(info["username"]).strip()
                role = _validate_role(info["role"])
                api_keys[str(key_val)] = (uname, role)

    return AuthConfig(
        auth_enabled=resolved_enabled,
        jwt_secret=resolved_secret,
        jwt_ttl_seconds=jwt_ttl_seconds,
        users=users,
        api_keys=api_keys,
    )


def authenticate_user_credentials(
    username: str,
    password: str,
    auth_cfg: AuthConfig,
) -> AuthPrincipal | None:
    """Kiểm tra cặp username/password với cấu hình RBAC."""
    entry = auth_cfg.users.get(username)
    if entry is None:
        # Chạy dummy check (đúng 200,000 vòng PBKDF2 đã băm sẵn) để triệt tiêu timing side-channel
        verify_password(password, _DUMMY_PASSWORD_HASH)
        return None
    stored_hash, role = entry
    if not verify_password(password, stored_hash):
        return None
    return AuthPrincipal(
        username=username,
        role=role,
        auth_enabled=auth_cfg.auth_enabled,
        auth_method="password",
    )


def create_access_token(principal: AuthPrincipal, auth_cfg: AuthConfig) -> str:
    """Ký JWT HS256 cho `AuthPrincipal`."""
    now = int(time.time())
    payload = {
        "sub": principal.username,
        "role": principal.role,
        "iat": now,
        "exp": now + auth_cfg.jwt_ttl_seconds,
    }
    return str(jwt.encode(payload, auth_cfg.jwt_secret, algorithm="HS256"))


def decode_access_token(token: str, auth_cfg: AuthConfig) -> AuthPrincipal:
    """Giải mã và xác minh chữ ký JWT HS256."""
    try:
        payload = jwt.decode(token, auth_cfg.jwt_secret, algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise ValueError("Token không hợp lệ hoặc đã hết hạn.") from exc

    sub = payload.get("sub")
    raw_role = payload.get("role")
    if not sub or raw_role not in ROLE_RANK:
        raise ValueError("Token thiếu thông tin người dùng hoặc vai trò hợp lệ.")

    role: RoleLiteral = raw_role  # type: ignore[assignment]
    return AuthPrincipal(
        username=str(sub),
        role=role,
        auth_enabled=auth_cfg.auth_enabled,
        auth_method="jwt",
    )


def _match_api_key(
    candidate_key: str,
    auth_cfg: AuthConfig,
) -> AuthPrincipal | None:
    matched: AuthPrincipal | None = None
    for stored_key, (username, role) in auth_cfg.api_keys.items():
        if hmac.compare_digest(candidate_key, stored_key):
            matched = AuthPrincipal(
                username=username,
                role=role,
                auth_enabled=auth_cfg.auth_enabled,
                auth_method="api_key",
            )
    return matched


def _extract_bearer_token(auth_header: str | None) -> str | None:
    if not auth_header:
        return None
    parts = auth_header.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        token = parts[1].strip()
        return token or None
    return None


def authenticate_request(request: Request) -> AuthPrincipal:
    """Xác thực HTTP request qua Bearer JWT, X-API-Key hoặc HttpOnly Cookie."""
    auth_cfg: AuthConfig = request.app.state.auth_config
    if not auth_cfg.auth_enabled:
        return AuthPrincipal(
            username="local-dev",
            role="admin",
            auth_enabled=False,
            auth_method="disabled",
        )

    bearer = _extract_bearer_token(request.headers.get("authorization"))
    if bearer:
        try:
            return decode_access_token(bearer, auth_cfg)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Yêu cầu đăng nhập hoặc Bearer token hợp lệ.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    api_key = request.headers.get("x-api-key")
    if api_key:
        principal = _match_api_key(api_key.strip(), auth_cfg)
        if principal is not None:
            return principal
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-API-Key không hợp lệ.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    cookie_token = request.cookies.get(auth_cfg.cookie_name)
    if cookie_token:
        try:
            principal = decode_access_token(cookie_token, auth_cfg)
            principal.auth_method = "cookie"
            return principal
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Phiên đăng nhập đã hết hạn hoặc không hợp lệ.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Yêu cầu đăng nhập hoặc Bearer token hợp lệ.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_role(min_role: RoleLiteral) -> Any:
    """FastAPI dependency factory cưỡng chế cấp bậc RBAC (`auditor < operator < admin`)."""

    def _dependency(request: Request) -> AuthPrincipal:
        principal = authenticate_request(request)
        if ROLE_RANK[principal.role] < ROLE_RANK[min_role]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Vai trò '{principal.role}' không đủ quyền "
                    f"(yêu cầu tối thiểu '{min_role}')."
                ),
            )
        return principal

    return _dependency


def authenticate_websocket(websocket: WebSocket) -> AuthPrincipal | None:
    """Xác thực kết nối WebSocket qua Header, Cookie hoặc query `?token=`."""
    auth_cfg: AuthConfig = websocket.app.state.auth_config
    if not auth_cfg.auth_enabled:
        return AuthPrincipal(
            username="local-dev",
            role="admin",
            auth_enabled=False,
            auth_method="disabled",
        )

    principal: AuthPrincipal | None = None

    bearer = _extract_bearer_token(websocket.headers.get("authorization"))
    if bearer:
        try:
            principal = decode_access_token(bearer, auth_cfg)
        except ValueError:
            return None

    if principal is None:
        api_key = websocket.headers.get("x-api-key")
        if api_key:
            principal = _match_api_key(api_key.strip(), auth_cfg)
            if principal is None:
                return None

    if principal is None:
        cookie_token = websocket.cookies.get(auth_cfg.cookie_name)
        if cookie_token:
            try:
                principal = decode_access_token(cookie_token, auth_cfg)
                principal.auth_method = "cookie"
            except ValueError:
                return None

    if principal is None:
        query_token = websocket.query_params.get("token")
        if query_token:
            try:
                principal = decode_access_token(query_token.strip(), auth_cfg)
                principal.auth_method = "query_token"
            except ValueError:
                return None

    if principal is None or ROLE_RANK[principal.role] < ROLE_RANK["auditor"]:
        return None
    return principal


# ---------------------------------------------------------------------------
# Sliding-Window Rate Limiter + OWASP Security Headers ASGI Middleware
# ---------------------------------------------------------------------------
_AUTH_RATE_LIMIT_PATHS: frozenset[str] = frozenset(
    {"/api/v1/auth/login", "/api/v1/jobs/upload-video"}
)


def build_owasp_security_headers(path: str) -> dict[str, str]:
    """Tạo tập header bảo mật OWASP chuẩn cho mọi HTTP response."""
    if path in {"/docs", "/redoc", "/openapi.json"} or path.startswith("/docs/"):
        csp = (
            "default-src 'self'; "
            "img-src 'self' data: https://fastapi.tiangolo.com; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "frame-ancestors 'none'"
        )
    else:
        csp = (
            "default-src 'self'; "
            "img-src 'self' data: blob:; "
            "style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; "
            "connect-src 'self' ws: wss:; "
            "frame-ancestors 'none'"
        )
    return {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Content-Security-Policy": csp,
    }


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


class SecurityHeadersAndRateLimitMiddleware:
    """ASGI Middleware gắn OWASP Security Headers và Rate Limiter trượt 60s theo IP."""

    def __init__(
        self,
        app: ASGIApp,
        rate_limit_rpm: int | None = None,
        auth_rate_limit_rpm: int | None = None,
    ) -> None:
        self.app = app
        self.rate_limit_rpm = (
            max(1, int(rate_limit_rpm))
            if rate_limit_rpm is not None
            else _env_int("VN_TOLL_RATE_LIMIT_RPM", 300)
        )
        self.auth_rate_limit_rpm = (
            max(1, int(auth_rate_limit_rpm))
            if auth_rate_limit_rpm is not None
            else _env_int("VN_TOLL_AUTH_RATE_LIMIT_RPM", 20)
        )
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], deque[float]] = {}
        self._check_counter = 0
        self._max_tracked_buckets = 8192
        self._trust_proxy = (
            os.environ.get("VN_TOLL_TRUST_PROXY_HEADERS", "false").strip().lower() in _TRUE_VALUES
        )

    def _prune_stale_buckets_locked(self, cutoff: float) -> None:
        stale_keys = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for k in stale_keys:
            self._buckets.pop(k, None)
        if len(self._buckets) > self._max_tracked_buckets:
            overflow = len(self._buckets) - self._max_tracked_buckets
            for k in list(self._buckets.keys())[:overflow]:
                self._buckets.pop(k, None)

    def _check_rate_limit(self, client_ip: str, path: str) -> int | None:
        if path == "/api/v1/health":
            return None

        is_auth_bucket = path in _AUTH_RATE_LIMIT_PATHS
        bucket_name = "auth" if is_auth_bucket else "api"
        limit = self.auth_rate_limit_rpm if is_auth_bucket else self.rate_limit_rpm

        now = time.monotonic()
        cutoff = now - 60.0
        key = (client_ip, bucket_name)

        with self._lock:
            self._check_counter += 1
            if self._check_counter >= 256 or len(self._buckets) > self._max_tracked_buckets:
                self._check_counter = 0
                self._prune_stale_buckets_locked(cutoff)

            q = self._buckets.get(key)
            if q is not None:
                while q and q[0] <= cutoff:
                    q.popleft()
                if not q:
                    self._buckets.pop(key, None)
                    q = None

            if q is None:
                q = deque()
                self._buckets[key] = q

            if len(q) >= limit:
                retry_after = max(1, math.ceil(60.0 - (now - q[0])))
                return retry_after
            q.append(now)
            return None

    def _resolve_client_ip(self, scope: Scope) -> str:
        if self._trust_proxy:
            real_ip_candidate: str | None = None
            xff_rightmost: str | None = None
            for raw_k, raw_v in scope.get("headers") or ():
                k_lower = raw_k.lower()
                if k_lower == b"x-real-ip":
                    val = raw_v.decode("latin-1", errors="ignore").strip()
                    if val:
                        real_ip_candidate = val
                elif k_lower == b"x-forwarded-for":
                    val = raw_v.decode("latin-1", errors="ignore").rsplit(",", 1)[-1].strip()
                    if val:
                        xff_rightmost = val
            if real_ip_candidate:
                return real_ip_candidate
            if xff_rightmost:
                return xff_rightmost
        client = scope.get("client")
        return str(client[0]) if client else "unknown"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        client_ip = self._resolve_client_ip(scope)
        owasp_headers = build_owasp_security_headers(path)

        retry_after = self._check_rate_limit(client_ip, path)
        if retry_after is not None:
            response = JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "detail": "Vượt quá giới hạn tần suất truy cập (Rate Limit). Vui lòng thử lại sau."
                },
                headers={"Retry-After": str(retry_after), **owasp_headers},
            )
            await response(scope, receive, send)
            return

        async def _send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for h_name, h_val in owasp_headers.items():
                    headers.setdefault(h_name, h_val)
            await send(message)

        await self.app(scope, receive, _send_with_headers)
