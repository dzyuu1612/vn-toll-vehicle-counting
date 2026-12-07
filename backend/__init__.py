"""Gói Backend FastAPI & Isolated Inference Worker cho hệ thống đếm xe VN-6 (Step 7)."""

__all__ = ["create_app"]


def create_app(*args, **kwargs):
    """Khởi tạo ứng dụng FastAPI (lazy import tránh vòng lặp khi chạy `python -m backend.worker`)."""
    from backend.main import create_app as _create_app

    return _create_app(*args, **kwargs)
