"""Non-blocking notification engine (Telegram Bot & SSRF-protected Webhook) for Phase 4 alerts.

Design guarantees:
- Outbound HTTP requests run exclusively on a bounded daemon worker queue (`maxsize=256`) so slow
  or unreachable endpoints never stall the video inference loop.
- Per-`(camera_id, vehicle_class, direction)` cooldown suppresses alert floods.
- Bot tokens are scrubbed from all logs, error strings, and test responses.
- Webhook URLs are re-validated against SSRF before every dispatch.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

from backend.security_hygiene import sanitize_text_credentials, validate_webhook_url
from database.models import AlertRule

logger = logging.getLogger(__name__)

DEFAULT_HTTP_TIMEOUT_S: float = 5.0
DEFAULT_QUEUE_MAXSIZE: int = 256
_STOP_SENTINEL = object()


def _sanitize_secret(text: str, secret: str | None) -> str:
    """Scrub a secret token (and any URI credentials) from log/error text."""
    cleaned = sanitize_text_credentials(text)
    if secret:
        cleaned = cleaned.replace(secret, "***")
    return cleaned


def rule_to_config_dict(rule: AlertRule | None) -> dict[str, Any]:
    """Convert an `AlertRule` ORM row (or `None`) into a plain dict safe for worker threads."""
    if rule is None:
        return {
            "enabled": True,
            "popup_enabled": True,
            "sound_enabled": True,
            "filter_classes": [],
            "filter_directions": [],
            "telegram_enabled": False,
            "telegram_bot_token": None,
            "telegram_chat_id": None,
            "webhook_enabled": False,
            "webhook_url": None,
            "snapshot_retention_days": 7,
            "cooldown_s": 2.0,
        }
    return {
        "enabled": bool(rule.enabled),
        "popup_enabled": bool(rule.popup_enabled),
        "sound_enabled": bool(rule.sound_enabled),
        "filter_classes": list(rule.filter_classes_json or []),
        "filter_directions": list(rule.filter_directions_json or []),
        "telegram_enabled": bool(rule.telegram_enabled),
        "telegram_bot_token": rule.telegram_bot_token,
        "telegram_chat_id": rule.telegram_chat_id,
        "webhook_enabled": bool(rule.webhook_enabled),
        "webhook_url": rule.webhook_url,
        "snapshot_retention_days": int(rule.snapshot_retention_days),
        "cooldown_s": float(rule.cooldown_s),
    }


def _direction_matches(direction: str, filter_token: str) -> bool:
    d_norm = str(direction or "").strip().lower()
    f_norm = str(filter_token or "").strip().lower()
    if not f_norm:
        return False
    if d_norm == f_norm:
        return True
    if f_norm in ("in", "inbound") and d_norm.startswith("inbound"):
        return True
    if f_norm in ("out", "outbound") and d_norm.startswith("outbound"):
        return True
    return False


def should_trigger_alert(
    rule_cfg: dict[str, Any],
    vehicle_class: str,
    direction: str,
) -> bool:
    """Evaluate whether a crossing matches `enabled`, `filter_classes`, and `filter_directions`."""
    if not rule_cfg or not bool(rule_cfg.get("enabled", True)):
        return False

    raw_classes = rule_cfg.get("filter_classes")
    if raw_classes is None:
        raw_classes = rule_cfg.get("filter_classes_json")
    classes = [str(c).strip().lower() for c in (raw_classes or []) if str(c).strip()]
    if classes:
        v_norm = str(vehicle_class or "").strip().lower()
        if v_norm not in classes:
            return False

    raw_dirs = rule_cfg.get("filter_directions")
    if raw_dirs is None:
        raw_dirs = rule_cfg.get("filter_directions_json")
    directions = [str(d).strip() for d in (raw_dirs or []) if str(d).strip()]
    if directions:
        if not any(_direction_matches(direction, f_dir) for f_dir in directions):
            return False

    return True


def send_telegram_alert(
    bot_token: str | None,
    chat_id: str | None,
    caption: str,
    snapshot_path: Path | str | None = None,
    client: httpx.Client | None = None,
) -> tuple[bool, str]:
    """Send a Telegram alert (`sendPhoto` when snapshot exists, otherwise `sendMessage`)."""
    token = str(bot_token or "").strip()
    target_chat = str(chat_id or "").strip()
    if not token or not target_chat:
        return False, "Missing Telegram bot token or chat_id."

    snap_file: Path | None = None
    if snapshot_path is not None and str(snapshot_path).strip():
        candidate = Path(snapshot_path)
        if candidate.is_file():
            snap_file = candidate

    def _do_post(http_client: httpx.Client) -> httpx.Response:
        if snap_file is not None:
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            img_bytes = snap_file.read_bytes()
            return http_client.post(
                url,
                data={"chat_id": target_chat, "caption": caption[:1024]},
                files={"photo": (snap_file.name, img_bytes, "image/jpeg")},
                timeout=DEFAULT_HTTP_TIMEOUT_S,
            )
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        return http_client.post(
            url,
            json={"chat_id": target_chat, "text": caption[:4096]},
            timeout=DEFAULT_HTTP_TIMEOUT_S,
        )

    try:
        if client is not None:
            resp = _do_post(client)
        else:
            with httpx.Client(timeout=DEFAULT_HTTP_TIMEOUT_S) as local_client:
                resp = _do_post(local_client)

        if 200 <= resp.status_code < 300:
            try:
                body = resp.json()
                if isinstance(body, dict) and body.get("ok") is False:
                    desc = _sanitize_secret(str(body.get("description", "Telegram API error")), token)
                    return False, f"Telegram API rejected request: {desc}"
            except ValueError:
                pass
            method = "sendPhoto" if snap_file is not None else "sendMessage"
            return True, f"Telegram {method} delivered (HTTP {resp.status_code})."

        err_preview = _sanitize_secret(resp.text[:200], token)
        return False, f"Telegram HTTP {resp.status_code}: {err_preview}"
    except Exception as exc:
        safe_err = _sanitize_secret(f"{type(exc).__name__}: {exc}", token)
        logger.warning("Telegram alert dispatch failed: %s", safe_err)
        return False, safe_err


def send_webhook_alert(
    webhook_url: str | None,
    payload: dict[str, Any],
    client: httpx.Client | None = None,
) -> tuple[bool, str]:
    """Re-validate `webhook_url` against SSRF and POST JSON `payload` (timeout=5.0s)."""
    try:
        validated_url = validate_webhook_url(webhook_url)
    except HTTPException as exc:
        return False, sanitize_text_credentials(str(exc.detail))
    except ValueError as exc:
        return False, sanitize_text_credentials(str(exc))

    if not validated_url:
        return False, "Missing webhook_url."

    try:
        if client is not None:
            resp = client.post(validated_url, json=payload, timeout=DEFAULT_HTTP_TIMEOUT_S)
        else:
            with httpx.Client(timeout=DEFAULT_HTTP_TIMEOUT_S) as local_client:
                resp = local_client.post(validated_url, json=payload, timeout=DEFAULT_HTTP_TIMEOUT_S)

        if 200 <= resp.status_code < 300:
            return True, f"Webhook delivered (HTTP {resp.status_code})."
        return False, sanitize_text_credentials(f"Webhook HTTP {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        safe_err = sanitize_text_credentials(f"{type(exc).__name__}: {exc}")
        logger.warning("Webhook alert dispatch failed: %s", safe_err)
        return False, safe_err


class AlertDispatcher:
    """Thread-safe non-blocking dispatcher with bounded queue and per-key cooldown."""

    def __init__(
        self,
        rule_cfg: dict[str, Any] | None = None,
        *,
        max_queue_size: int = DEFAULT_QUEUE_MAXSIZE,
        client: httpx.Client | None = None,
    ) -> None:
        self._rule_cfg: dict[str, Any] = dict(rule_cfg) if rule_cfg is not None else {}
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._client = client
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False
        self._last_sent_by_key: dict[tuple[str, str, str], float] = {}
        self._sent_count = 0
        self._failed_count = 0
        self._dropped_count = 0

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="vn-alert-dispatcher",
            daemon=True,
        )
        self._thread.start()

    @property
    def sent_count(self) -> int:
        with self._lock:
            return self._sent_count

    @property
    def failed_count(self) -> int:
        with self._lock:
            return self._failed_count

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    def update_rule(self, rule_cfg: dict[str, Any]) -> None:
        with self._lock:
            self._rule_cfg = dict(rule_cfg)

    def enqueue_crossing(
        self,
        *,
        camera_id: str,
        camera_code: str,
        event_id: str,
        vehicle_class: str,
        direction: str,
        confidence: float,
        crossed_at_utc: str,
        track_id: int | None = None,
        snapshot_path: Path | str | None = None,
        ocr_tag: str | None = None,
        rule_cfg: dict[str, Any] | None = None,
    ) -> bool:
        """Enqueue a crossing alert if it passes rule filters and cooldown (never blocks)."""
        with self._lock:
            if self._closed:
                return False
            cfg = dict(rule_cfg) if rule_cfg is not None else dict(self._rule_cfg)

        if not should_trigger_alert(cfg, vehicle_class, direction):
            return False

        tg_ready = bool(
            cfg.get("telegram_enabled")
            and str(cfg.get("telegram_bot_token") or "").strip()
            and str(cfg.get("telegram_chat_id") or "").strip()
        )
        wh_ready = bool(
            cfg.get("webhook_enabled") and str(cfg.get("webhook_url") or "").strip()
        )
        if not tg_ready and not wh_ready:
            return False

        cooldown_s = max(0.0, float(cfg.get("cooldown_s", 2.0)))
        cooldown_key = (str(camera_id), str(vehicle_class).lower(), str(direction).lower())
        now = time.monotonic()
        with self._lock:
            last_ts = self._last_sent_by_key.get(cooldown_key)
            if last_ts is not None and (now - last_ts) < cooldown_s:
                return False
            self._last_sent_by_key[cooldown_key] = now

        job = {
            "cfg": cfg,
            "tg_ready": tg_ready,
            "wh_ready": wh_ready,
            "camera_id": camera_id,
            "camera_code": camera_code,
            "event_id": event_id,
            "vehicle_class": vehicle_class,
            "direction": direction,
            "confidence": round(float(confidence), 4),
            "crossed_at_utc": crossed_at_utc,
            "track_id": track_id,
            "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
            "ocr_tag": ocr_tag,
        }
        try:
            self._queue.put_nowait(job)
            return True
        except queue.Full:
            with self._lock:
                self._dropped_count += 1
            return False

    def _dispatch_job(self, job: dict[str, Any]) -> None:
        cfg: dict[str, Any] = job["cfg"]
        dir_label = "IN" if str(job["direction"]).lower().startswith("inbound") else "OUT"
        caption_parts = [
            f"[VN-Toll Alert] Camera: {job['camera_code']}",
            f"Class: {job['vehicle_class']} ({dir_label})",
            f"Confidence: {job['confidence']:.2f}",
            f"Time (UTC): {job['crossed_at_utc']}",
        ]
        if job.get("track_id") is not None:
            caption_parts.append(f"Track: #{job['track_id']}")
        if job.get("ocr_tag"):
            caption_parts.append(f"Biển số: {job['ocr_tag']}")
        caption = "\n".join(caption_parts)

        if job["tg_ready"]:
            ok, _ = send_telegram_alert(
                bot_token=cfg.get("telegram_bot_token"),
                chat_id=cfg.get("telegram_chat_id"),
                caption=caption,
                snapshot_path=job.get("snapshot_path"),
                client=self._client,
            )
            with self._lock:
                if ok:
                    self._sent_count += 1
                else:
                    self._failed_count += 1

        if job["wh_ready"]:
            webhook_payload: dict[str, Any] = {
                "event_type": "vehicle_crossing",
                "event_id": job["event_id"],
                "camera_id": job["camera_id"],
                "camera_code": job["camera_code"],
                "vehicle_class": job["vehicle_class"],
                "direction": job["direction"],
                "confidence": job["confidence"],
                "track_id": job.get("track_id"),
                "crossed_at_utc": job["crossed_at_utc"],
                "ocr_tag": job.get("ocr_tag"),
            }
            ok, _ = send_webhook_alert(
                webhook_url=cfg.get("webhook_url"),
                payload=webhook_payload,
                client=self._client,
            )
            with self._lock:
                if ok:
                    self._sent_count += 1
                else:
                    self._failed_count += 1

    def _worker_loop(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue

            try:
                if item is _STOP_SENTINEL:
                    break
                if isinstance(item, dict):
                    self._dispatch_job(item)
            except Exception as exc:
                logger.warning("AlertDispatcher worker error: %s", sanitize_text_credentials(str(exc)))
                with self._lock:
                    self._failed_count += 1
            finally:
                self._queue.task_done()

    def close(self, timeout_s: float = 2.0) -> None:
        """Flush pending notifications cleanly and stop the background thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

        try:
            self._queue.put_nowait(_STOP_SENTINEL)
        except queue.Full:
            self._stop_event.set()

        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=max(0.1, float(timeout_s)))
            if self._thread.is_alive():
                self._stop_event.set()
                self._thread.join(timeout=0.5)


def send_test_alert(
    rule: AlertRule,
    camera_label: str,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Synchronously test enabled Telegram and/or Webhook channels for an `AlertRule`."""
    now_iso = datetime.now(UTC).isoformat()
    result: dict[str, Any] = {
        "telegram": {"sent": False, "detail": "Telegram alerts disabled."},
        "webhook": {"sent": False, "detail": "Webhook alerts disabled."},
    }

    if rule.telegram_enabled:
        caption = (
            f"[VN-Toll Test Alert]\n"
            f"Target: {camera_label}\n"
            f"Status: Alert channel verified\n"
            f"Time (UTC): {now_iso}"
        )
        ok, detail = send_telegram_alert(
            bot_token=rule.telegram_bot_token,
            chat_id=rule.telegram_chat_id,
            caption=caption,
            snapshot_path=None,
            client=client,
        )
        result["telegram"] = {"sent": ok, "detail": detail}

    if rule.webhook_enabled:
        payload = {
            "event_type": "alert_test",
            "target": camera_label,
            "camera_id": rule.camera_id,
            "timestamp_utc": now_iso,
            "message": "VN-Toll Phase 4 alert webhook connectivity test.",
        }
        ok, detail = send_webhook_alert(
            webhook_url=rule.webhook_url,
            payload=payload,
            client=client,
        )
        result["webhook"] = {"sent": ok, "detail": detail}

    return result


__all__ = [
    "AlertDispatcher",
    "rule_to_config_dict",
    "send_telegram_alert",
    "send_test_alert",
    "send_webhook_alert",
    "should_trigger_alert",
]
