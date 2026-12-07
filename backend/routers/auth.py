"""Router xác thực JWT / HttpOnly Cookie / API-Key và kiểm tra trạng thái bảo mật (Step 9)."""

from __future__ import annotations

import os
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from backend.schemas import AuthUserRead, LoginRequest, LoginResponse, SecurityStatusResponse
from backend.security import (
    AuthConfig,
    AuthPrincipal,
    authenticate_user_credentials,
    create_access_token,
    get_active_fernet_key,
    require_role,
)
from vn_traffic.privacy import is_privacy_blur_enabled

router = APIRouter(prefix="/api/v1", tags=["Authentication & Security"])

_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


@router.post("/auth/login", response_model=LoginResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
) -> LoginResponse:
    """Đăng nhập bằng username/password, cấp JWT HS256 và gắn HttpOnly Cookie."""
    auth_cfg: AuthConfig = request.app.state.auth_config
    principal = authenticate_user_credentials(payload.username, payload.password, auth_cfg)
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Tên đăng nhập hoặc mật khẩu không đúng.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(principal, auth_cfg)
    is_prod = os.environ.get("VN_TOLL_ENV", "development").strip().lower() == "production"
    default_secure = "true" if is_prod else "false"
    cookie_secure = (
        os.environ.get("VN_TOLL_COOKIE_SECURE", default_secure).strip().lower() in _TRUE_VALUES
    )
    response.set_cookie(
        key=auth_cfg.cookie_name,
        value=token,
        max_age=auth_cfg.jwt_ttl_seconds,
        httponly=True,
        samesite="lax",
        secure=cookie_secure,
        path="/",
    )
    return LoginResponse(
        access_token=token,
        token_type="bearer",
        expires_in=auth_cfg.jwt_ttl_seconds,
        user=AuthUserRead(
            username=principal.username,
            role=principal.role,
            auth_enabled=principal.auth_enabled,
            auth_method="jwt",
        ),
    )


@router.post("/auth/logout")
def logout(request: Request, response: Response) -> dict[str, str]:
    """Đăng xuất và xóa HttpOnly Cookie phiên hiện tại."""
    auth_cfg: AuthConfig = request.app.state.auth_config
    response.delete_cookie(key=auth_cfg.cookie_name, path="/")
    return {"status": "logged_out"}


@router.get("/auth/me", response_model=AuthUserRead)
def get_current_user(
    principal: Annotated[AuthPrincipal, Depends(require_role("auditor"))],
) -> AuthUserRead:
    """Trả về thông tin danh tính và vai trò RBAC hiện tại."""
    return AuthUserRead(
        username=principal.username,
        role=principal.role,
        auth_enabled=principal.auth_enabled,
        auth_method=principal.auth_method,
    )


@router.get(
    "/security/status",
    response_model=SecurityStatusResponse,
    dependencies=[Depends(require_role("admin"))],
)
def get_security_status(request: Request) -> SecurityStatusResponse:
    """Trả về cấu hình trạng thái bảo mật tổng thể (chỉ dành cho Admin)."""
    auth_cfg: AuthConfig = request.app.state.auth_config
    return SecurityStatusResponse(
        auth_enabled=auth_cfg.auth_enabled,
        fernet_encryption_active=bool(get_active_fernet_key()),
        privacy_blur_enabled=is_privacy_blur_enabled(
            getattr(request.app.state, "privacy_blur", None)
        ),
        allow_private_lan_rtsp=(
            os.environ.get("VN_TOLL_ALLOW_PRIVATE_LAN_RTSP", "true").strip().lower()
            in _TRUE_VALUES
        ),
        rate_limit_rpm=int(getattr(request.app.state, "rate_limit_rpm", 300)),
        auth_rate_limit_rpm=int(getattr(request.app.state, "auth_rate_limit_rpm", 20)),
        env_mode=os.environ.get("VN_TOLL_ENV", "development").strip().lower() or "development",
    )
