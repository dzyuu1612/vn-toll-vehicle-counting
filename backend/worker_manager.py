"""Quản lý tiến trình con `backend.worker` qua `subprocess.Popen` (Process Manager)."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.security import get_active_fernet_key
from vn_traffic.privacy import is_privacy_blur_enabled


def is_pid_alive(pid: int | None) -> bool:
    """Kiểm tra cross-platform xem PID của hệ điều hành còn đang chạy hay đã thoát."""
    if pid is None or pid <= 0:
        return False

    if os.name == "nt":
        process_query_limited_info = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_info, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


@dataclass(slots=True)
class WorkerHandle:
    """Thông tin tiến trình worker đang chạy cho một `ModelRun`."""

    run_id: str
    camera_id: str
    process: subprocess.Popen[bytes]
    log_path: Path


class WorkerManager:
    """Điều phối vòng đời tiến trình con `backend.worker`, chống chạy trùng trên cùng camera."""

    def __init__(self, project_root: Path, privacy_blur: bool | None = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.privacy_blur = privacy_blur
        self._lock = threading.Lock()
        self._workers: dict[str, WorkerHandle] = {}

    def cleanup_exited(self) -> list[str]:
        """Dọn dẹp các tiến trình worker đã thoát và trả về danh sách `run_id` vừa kết thúc."""
        removed: list[str] = []
        with self._lock:
            exited_ids = [
                rid for rid, handle in self._workers.items() if handle.process.poll() is not None
            ]
            for rid in exited_ids:
                del self._workers[rid]
                removed.append(rid)
        return removed

    def active_workers(self) -> list[dict[str, Any]]:
        """Trả về danh sách các worker đang hoạt động."""
        self.cleanup_exited()
        with self._lock:
            return [
                {
                    "run_id": handle.run_id,
                    "camera_id": handle.camera_id,
                    "pid": handle.process.pid,
                    "log_path": str(handle.log_path),
                }
                for handle in self._workers.values()
            ]

    def has_active_camera_worker(self, camera_id: str) -> str | None:
        """Kiểm tra camera có đang chạy worker hay không; trả về `run_id` nếu có."""
        self.cleanup_exited()
        with self._lock:
            for handle in self._workers.values():
                if handle.camera_id == camera_id and handle.process.poll() is None:
                    return handle.run_id
        return None

    def start_worker(self, run_id: str, camera_id: str, database_url: str) -> int:
        """Khởi chạy worker độc lập `python -m backend.worker`, truyền `DATABASE_URL` qua env."""
        self.cleanup_exited()
        with self._lock:
            for handle in self._workers.values():
                if handle.camera_id == camera_id and handle.process.poll() is None:
                    raise RuntimeError(
                        f"Camera '{camera_id}' đã có job đang chạy (run_id='{handle.run_id}')."
                    )

            log_dir = self.project_root / "reports" / "exports" / "worker_logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{run_id}.log"

            # Không truyền DATABASE_URL lên CLI args để tránh lộ credentials qua `ps`/Process Monitor
            cmd = [
                sys.executable,
                "-m",
                "backend.worker",
                "--run-id",
                run_id,
            ]
            worker_env = {**os.environ, "DATABASE_URL": database_url}
            active_fernet = get_active_fernet_key()
            if active_fernet:
                worker_env["VN_TOLL_FERNET_KEY"] = active_fernet
            effective_privacy = (
                self.privacy_blur
                if self.privacy_blur is not None
                else is_privacy_blur_enabled()
            )
            worker_env["VN_TOLL_PRIVACY_BLUR"] = "true" if effective_privacy else "false"
            with log_path.open("ab") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.project_root),
                    env=worker_env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )

            self._workers[run_id] = WorkerHandle(
                run_id=run_id,
                camera_id=camera_id,
                process=proc,
                log_path=log_path,
            )
            return proc.pid

    def wait_for_exit(self, run_id: str, timeout_s: float = 1.5) -> bool:
        """Chờ tiến trình worker tự thoát êm trong khoảng `timeout_s` trước khi terminate."""
        with self._lock:
            handle = self._workers.get(run_id)
        if handle is None:
            return True

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if handle.process.poll() is not None:
                with self._lock:
                    self._workers.pop(run_id, None)
                return True
            time.sleep(0.05)
        return handle.process.poll() is not None

    def stop_worker(self, run_id: str, timeout_s: float = 5.0) -> bool:
        """Gửi tín hiệu dừng êm (`terminate`), quá hạn sẽ `kill` tiến trình worker."""
        with self._lock:
            handle = self._workers.get(run_id)
        if handle is None:
            return False

        proc = handle.process
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

        with self._lock:
            self._workers.pop(run_id, None)
        return True

    def stop_all(self) -> None:
        """Dừng toàn bộ worker con khi FastAPI tắt."""
        with self._lock:
            run_ids = list(self._workers.keys())
        for rid in run_ids:
            self.stop_worker(rid, timeout_s=3.0)
