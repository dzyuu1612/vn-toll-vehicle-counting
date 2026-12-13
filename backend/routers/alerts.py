"""Router cấu hình cảnh báo Phase 4 (Pop-up, Audio, Telegram Bot, Webhook & Evidence Retention)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.notifications import send_test_alert
from backend.schemas import (
    AlertChannelTestResult,
    AlertRuleRead,
    AlertRuleUpdate,
    AlertTestRequest,
    AlertTestResponse,
    PruneSnapshotsResponse,
)
from backend.security import require_role
from backend.security_hygiene import sanitize_text_credentials, validate_webhook_url
from database.models import AlertRule, Camera
from database.session import get_db
from vn_traffic.evidence import prune_expired_evidence

router = APIRouter(prefix="/api/v1/alerts", tags=["Surveillance Alerts"])


def _get_rule_exact(db: Session, camera_id: str | None) -> AlertRule | None:
    if camera_id is None:
        return db.scalar(select(AlertRule).where(AlertRule.camera_id.is_(None)))
    return db.scalar(select(AlertRule).where(AlertRule.camera_id == camera_id))


def _resolve_effective_rule(db: Session, camera_id: str | None) -> AlertRule | None:
    if camera_id is not None:
        cam_rule = _get_rule_exact(db, camera_id)
        if cam_rule is not None:
            return cam_rule
    return _get_rule_exact(db, None)


def _normalize_string_list(values: list[str] | None) -> list[str]:
    if not values:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        cleaned = str(raw).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


@router.get(
    "/config",
    response_model=AlertRuleRead,
    dependencies=[Depends(require_role("auditor"))],
)
def get_alert_config(
    db: Annotated[Session, Depends(get_db)],
    camera_id: str | None = None,
) -> AlertRuleRead:
    """Lấy cấu hình cảnh báo của camera (fallback về cấu hình toàn cục; luôn che Bot Token)."""
    if camera_id is not None and db.get(Camera, camera_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy camera_id='{camera_id}'.",
        )
    rule = _resolve_effective_rule(db, camera_id)
    return AlertRuleRead.from_orm_rule(rule, camera_id=camera_id)


@router.put(
    "/config",
    response_model=AlertRuleRead,
    dependencies=[Depends(require_role("operator"))],
)
def upsert_alert_config(
    payload: AlertRuleUpdate,
    db: Annotated[Session, Depends(get_db)],
    camera_id: str | None = None,
) -> AlertRuleRead:
    """Cập nhật hoặc tạo mới cấu hình cảnh báo (bảo vệ SSRF Webhook & giữ nguyên token đã mã hóa)."""
    if camera_id is not None and db.get(Camera, camera_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy camera_id='{camera_id}'.",
        )

    rule = _get_rule_exact(db, camera_id)
    is_new = rule is None
    if rule is None:
        rule = AlertRule(
            camera_id=camera_id,
            enabled=True,
            popup_enabled=True,
            sound_enabled=True,
            filter_classes_json=[],
            filter_directions_json=[],
            telegram_enabled=False,
            telegram_bot_token=None,
            telegram_chat_id=None,
            webhook_enabled=False,
            webhook_url=None,
            snapshot_retention_days=7,
            cooldown_s=2.0,
            updated_at=datetime.now(UTC),
        )

    if payload.enabled is not None:
        rule.enabled = payload.enabled
    if payload.popup_enabled is not None:
        rule.popup_enabled = payload.popup_enabled
    if payload.sound_enabled is not None:
        rule.sound_enabled = payload.sound_enabled
    if payload.filter_classes is not None:
        rule.filter_classes_json = _normalize_string_list(payload.filter_classes)
    if payload.filter_directions is not None:
        rule.filter_directions_json = _normalize_string_list(payload.filter_directions)
    if payload.telegram_enabled is not None:
        rule.telegram_enabled = payload.telegram_enabled
    if payload.telegram_chat_id is not None:
        cleaned_chat = payload.telegram_chat_id.strip()
        rule.telegram_chat_id = cleaned_chat or None

    # Bảo toàn token đã mã hóa trừ khi có token mới rõ ràng hoặc clear_telegram_token=True
    if payload.clear_telegram_token:
        rule.telegram_bot_token = None
    elif payload.telegram_bot_token is not None:
        incoming_token = payload.telegram_bot_token.strip()
        if incoming_token and not incoming_token.startswith("***") and incoming_token != "****":
            rule.telegram_bot_token = incoming_token

    if payload.webhook_enabled is not None:
        rule.webhook_enabled = payload.webhook_enabled

    if payload.webhook_url is not None:
        raw_webhook = payload.webhook_url.strip()
        if not raw_webhook:
            rule.webhook_url = None
        else:
            try:
                rule.webhook_url = validate_webhook_url(raw_webhook)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=sanitize_text_credentials(str(exc)),
                ) from exc
    elif rule.webhook_enabled and rule.webhook_url:
        try:
            validate_webhook_url(rule.webhook_url)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=sanitize_text_credentials(str(exc)),
            ) from exc

    if payload.snapshot_retention_days is not None:
        rule.snapshot_retention_days = int(payload.snapshot_retention_days)
    if payload.cooldown_s is not None:
        rule.cooldown_s = float(payload.cooldown_s)

    rule.updated_at = datetime.now(UTC)
    if is_new:
        db.add(rule)
    db.commit()
    db.refresh(rule)
    return AlertRuleRead.from_orm_rule(rule, camera_id=camera_id)


@router.post(
    "/test",
    response_model=AlertTestResponse,
    dependencies=[Depends(require_role("operator"))],
)
def trigger_test_alert(
    db: Annotated[Session, Depends(get_db)],
    camera_id: str | None = None,
    payload: Annotated[AlertTestRequest | None, Body()] = None,
) -> AlertTestResponse:
    """Gửi tin nhắn kiểm thử đồng bộ tới Telegram Bot và/hoặc Webhook đang bật."""
    target_camera_id = payload.camera_id if (payload and payload.camera_id) else camera_id
    camera_label = "Global Default"
    if target_camera_id is not None:
        camera = db.get(Camera, target_camera_id)
        if camera is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Không tìm thấy camera_id='{target_camera_id}'.",
            )
        camera_label = f"{camera.camera_code} ({camera.name})"

    rule = _resolve_effective_rule(db, target_camera_id)
    if rule is None:
        rule = AlertRule(
            camera_id=target_camera_id,
            enabled=True,
            popup_enabled=True,
            sound_enabled=True,
            filter_classes_json=[],
            filter_directions_json=[],
            telegram_enabled=False,
            webhook_enabled=False,
            snapshot_retention_days=7,
            cooldown_s=2.0,
            updated_at=datetime.now(UTC),
        )

    outcome = send_test_alert(rule, camera_label=camera_label)
    return AlertTestResponse(
        camera_id=target_camera_id,
        telegram=AlertChannelTestResult(**outcome["telegram"]),
        webhook=AlertChannelTestResult(**outcome["webhook"]),
    )


@router.post(
    "/prune-snapshots",
    response_model=PruneSnapshotsResponse,
    dependencies=[Depends(require_role("operator"))],
)
def prune_snapshots(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    retention_days: Annotated[int | None, Query(ge=0, le=3650)] = None,
    camera_id: str | None = None,
) -> PruneSnapshotsResponse:
    """Dọn dẹp ảnh bằng chứng vượt quá số ngày lưu trữ trong `data/evidence/`."""
    effective_days = retention_days
    if effective_days is None:
        rule = _resolve_effective_rule(db, camera_id)
        effective_days = int(rule.snapshot_retention_days) if rule is not None else 7

    project_root: Path = request.app.state.project_root
    evidence_root = project_root / "data" / "evidence"
    stats = prune_expired_evidence(evidence_root, retention_days=effective_days)
    return PruneSnapshotsResponse(
        retention_days=effective_days,
        deleted_files=int(stats["deleted_files"]),
        freed_bytes=int(stats["freed_bytes"]),
    )
