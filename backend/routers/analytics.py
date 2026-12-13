"""Router thống kê lưu lượng, chuỗi thời gian 5 phút, xuất CSV/Excel & Benchmark Step 5-6."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, StreamingResponse
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.schemas import (
    AnalyticsSummaryResponse,
    CrossingEventRead,
    PaginatedEventsResponse,
    SystemHealthLogRead,
    Timeseries5mRow,
)
from backend.security import require_role
from database.models import CountAggregate5m, CrossingEvent, SystemHealthLog
from database.session import get_db

router = APIRouter(prefix="/api/v1", tags=["Analytics & Benchmarks"])

VN6_CLASSES: tuple[str, ...] = (
    "motorbike",
    "bicycle",
    "car",
    "bus",
    "truck",
    "container_trailer",
)
_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")
MAX_XLSX_EXPORT_EVENTS: int = 50_000


def escape_spreadsheet_cell(value: Any) -> Any:
    """Chống CSV/Excel Formula Injection bằng cách thêm dấu `'` đầu chuỗi nguy hiểm."""
    if isinstance(value, str) and value and value[0] in _FORMULA_PREFIXES:
        return f"'{value}"
    return value


def _apply_event_filters(
    stmt: Any,
    camera_id: str | None,
    run_id: str | None,
    direction: str | None,
    vehicle_class: str | None,
    start_utc: datetime | None,
    end_utc: datetime | None,
) -> Any:
    if camera_id:
        stmt = stmt.where(CrossingEvent.camera_id == camera_id)
    if run_id:
        stmt = stmt.where(CrossingEvent.run_id == run_id)
    if direction:
        stmt = stmt.where(CrossingEvent.direction == direction)
    if vehicle_class:
        stmt = stmt.where(CrossingEvent.vehicle_class == vehicle_class)
    if start_utc:
        stmt = stmt.where(CrossingEvent.crossed_at >= start_utc)
    if end_utc:
        stmt = stmt.where(CrossingEvent.crossed_at <= end_utc)
    return stmt


@router.get(
    "/analytics/summary",
    response_model=AnalyticsSummaryResponse,
    dependencies=[Depends(require_role("auditor"))],
)
def get_analytics_summary(
    db: Annotated[Session, Depends(get_db)],
    camera_id: str | None = None,
    run_id: str | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> AnalyticsSummaryResponse:
    """Tổng hợp tổng số xe theo hướng và theo 6 lớp VN-6 bằng SQL GROUP BY."""
    stmt = _apply_event_filters(
        select(
            CrossingEvent.direction,
            CrossingEvent.vehicle_class,
            func.count(CrossingEvent.id),
            func.sum(CrossingEvent.confidence),
        ),
        camera_id=camera_id,
        run_id=run_id,
        direction=None,
        vehicle_class=None,
        start_utc=start_utc,
        end_utc=end_utc,
    ).group_by(CrossingEvent.direction, CrossingEvent.vehicle_class)

    counts_by_direction: dict[str, int] = {}
    counts_by_class: dict[str, int] = {cls_name: 0 for cls_name in VN6_CLASSES}
    counts_by_dir_cls: dict[str, dict[str, int]] = {}
    total_count = 0
    conf_sum = 0.0

    for direction, v_cls, cnt, c_sum in db.execute(stmt).all():
        c_int = int(cnt)
        total_count += c_int
        conf_sum += float(c_sum or 0.0)
        counts_by_direction[direction] = counts_by_direction.get(direction, 0) + c_int
        counts_by_class[v_cls] = counts_by_class.get(v_cls, 0) + c_int
        dir_map = counts_by_dir_cls.setdefault(direction, {})
        dir_map[v_cls] = dir_map.get(v_cls, 0) + c_int

    avg_conf = round(conf_sum / total_count, 4) if total_count > 0 else 0.0
    return AnalyticsSummaryResponse(
        camera_id=camera_id,
        run_id=run_id,
        total_count=total_count,
        counts_by_direction=counts_by_direction,
        counts_by_class=counts_by_class,
        counts_by_direction_and_class=counts_by_dir_cls,
        avg_confidence=avg_conf,
    )


@router.get(
    "/analytics/timeseries-5m",
    response_model=list[Timeseries5mRow],
    dependencies=[Depends(require_role("auditor"))],
)
def get_timeseries_5m(
    db: Annotated[Session, Depends(get_db)],
    camera_id: str | None = None,
    run_id: str | None = None,
    direction: str | None = None,
    vehicle_class: str | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> list[CountAggregate5m]:
    """Lấy chuỗi thời gian 5 phút chuẩn Stream PTS / UTC."""
    stmt = select(CountAggregate5m).order_by(CountAggregate5m.bucket_start_utc.asc())
    if camera_id:
        stmt = stmt.where(CountAggregate5m.camera_id == camera_id)
    if run_id:
        stmt = stmt.where(CountAggregate5m.run_id == run_id)
    if direction:
        stmt = stmt.where(CountAggregate5m.direction == direction)
    if vehicle_class:
        stmt = stmt.where(CountAggregate5m.vehicle_class == vehicle_class)
    if start_utc:
        stmt = stmt.where(CountAggregate5m.bucket_start_utc >= start_utc)
    if end_utc:
        stmt = stmt.where(CountAggregate5m.bucket_start_utc <= end_utc)
    return list(db.scalars(stmt).all())


@router.get(
    "/analytics/events",
    response_model=PaginatedEventsResponse,
    dependencies=[Depends(require_role("auditor"))],
)
def list_crossing_events(
    db: Annotated[Session, Depends(get_db)],
    camera_id: str | None = None,
    run_id: str | None = None,
    direction: str | None = None,
    vehicle_class: str | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedEventsResponse:
    """Lấy danh sách chi tiết sự kiện từng xe qua vạch (có phân trang)."""
    count_stmt = _apply_event_filters(
        select(func.count()).select_from(CrossingEvent),
        camera_id=camera_id,
        run_id=run_id,
        direction=direction,
        vehicle_class=vehicle_class,
        start_utc=start_utc,
        end_utc=end_utc,
    )
    total = int(db.scalar(count_stmt) or 0)

    items_stmt = (
        _apply_event_filters(
            select(CrossingEvent),
            camera_id=camera_id,
            run_id=run_id,
            direction=direction,
            vehicle_class=vehicle_class,
            start_utc=start_utc,
            end_utc=end_utc,
        )
        .order_by(CrossingEvent.crossed_at.desc())
        .limit(limit)
        .offset(offset)
    )
    items = list(db.scalars(items_stmt).all())
    return PaginatedEventsResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[CrossingEventRead.model_validate(item) for item in items],
    )


@router.get(
    "/analytics/events/{event_id}/snapshot",
    dependencies=[Depends(require_role("auditor"))],
)
def get_crossing_event_snapshot(
    event_id: str,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> FileResponse:
    """Trả về ảnh bằng chứng JPEG của 1 sự kiện xe qua vạch (chống path traversal nghiêm ngặt)."""
    ev = db.scalar(select(CrossingEvent).where(CrossingEvent.id == event_id))
    if ev is None or not ev.snapshot_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy ảnh bằng chứng cho event_id='{event_id}'.",
        )

    project_root: Path = request.app.state.project_root
    evidence_root = (project_root / "data" / "evidence").resolve()
    raw_snap = Path(ev.snapshot_path)
    if raw_snap.is_absolute() or ".." in raw_snap.parts:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Đường dẫn ảnh bằng chứng không hợp lệ.",
        )

    target_path = (project_root / raw_snap).resolve()
    if not target_path.is_relative_to(evidence_root) or not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File ảnh bằng chứng không tồn tại trên đĩa cho event_id='{event_id}'.",
        )

    return FileResponse(path=target_path, media_type="image/jpeg")


def _stream_csv_chunks(
    session_factory: sessionmaker[Session],
    camera_id: str | None,
    run_id: str | None,
    start_utc: datetime | None,
    end_utc: datetime | None,
    batch_size: int = 500,
) -> Iterator[bytes]:
    """Stream CSV UTF-8-SIG theo từng batch DB (an toàn RAM & chống Formula Injection)."""
    yield "\ufeff".encode()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "event_id",
            "crossed_at_utc",
            "camera_id",
            "line_id",
            "run_id",
            "track_id",
            "class_id",
            "vehicle_class",
            "direction",
            "confidence",
            "frame_idx",
            "pts_ms",
            "dwell_ms",
        ]
    )
    yield buf.getvalue().encode("utf-8")

    with session_factory() as stream_db:
        stmt = _apply_event_filters(
            select(CrossingEvent),
            camera_id=camera_id,
            run_id=run_id,
            direction=None,
            vehicle_class=None,
            start_utc=start_utc,
            end_utc=end_utc,
        ).order_by(CrossingEvent.crossed_at.asc())

        offset = 0
        while True:
            batch = list(stream_db.scalars(stmt.limit(batch_size).offset(offset)).all())
            if not batch:
                break
            buf.seek(0)
            buf.truncate(0)
            for ev in batch:
                writer.writerow(
                    [
                        escape_spreadsheet_cell(ev.id),
                        escape_spreadsheet_cell(ev.crossed_at.isoformat()),
                        escape_spreadsheet_cell(ev.camera_id),
                        escape_spreadsheet_cell(ev.line_id),
                        escape_spreadsheet_cell(ev.run_id),
                        ev.track_id,
                        ev.class_id,
                        escape_spreadsheet_cell(ev.vehicle_class),
                        escape_spreadsheet_cell(ev.direction),
                        round(float(ev.confidence), 4),
                        ev.frame_idx,
                        round(float(ev.pts_ms), 2),
                        round(float(ev.dwell_ms), 2),
                    ]
                )
            yield buf.getvalue().encode("utf-8")
            offset += len(batch)
            if len(batch) < batch_size:
                break


def _build_xlsx_bytes(
    summary_rows: list[tuple[str, str, int, float]],
    events: Iterable[CrossingEvent],
) -> bytes:
    """Xuất Excel `.xlsx` dùng `Workbook(write_only=True)` tiết kiệm bộ nhớ & chống Formula Injection."""
    wb = Workbook(write_only=True)
    navy_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="111827")
    thin_border = Border(
        left=Side(style="thin", color="D1D5DB"),
        right=Side(style="thin", color="D1D5DB"),
        top=Side(style="thin", color="D1D5DB"),
        bottom=Side(style="thin", color="D1D5DB"),
    )

    def _styled_header_row(ws: Any, headers: list[str]) -> list[Any]:
        cells: list[Any] = []
        for idx, title in enumerate(headers, start=1):
            ws.column_dimensions[get_column_letter(idx)].width = max(len(title) + 6, 16)
            cell = WriteOnlyCell(ws, value=title)
            cell.fill = navy_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border
            cells.append(cell)
        return cells

    def _styled_body_row(ws: Any, values: list[Any]) -> list[Any]:
        cells: list[Any] = []
        for val in values:
            cell = WriteOnlyCell(ws, value=escape_spreadsheet_cell(val))
            cell.font = body_font
            cell.border = thin_border
            cells.append(cell)
        return cells

    # Sheet 1: Summary theo lớp & hướng
    ws_sum = wb.create_sheet("Tong_Quan_Summary")
    ws_sum.append(
        _styled_header_row(
            ws_sum,
            ["vehicle_class", "direction", "vehicle_count", "avg_confidence"],
        )
    )
    for v_cls, direction, count_val, avg_conf in summary_rows:
        ws_sum.append(
            _styled_body_row(
                ws_sum,
                [v_cls, direction, count_val, avg_conf],
            )
        )

    # Sheet 2: Chi tiết sự kiện (stream theo batch yield_per)
    ws_ev = wb.create_sheet("Chi_Tiet_Su_Kien_Events")
    ws_ev.append(
        _styled_header_row(
            ws_ev,
            [
                "event_id",
                "crossed_at_utc",
                "camera_id",
                "line_id",
                "run_id",
                "track_id",
                "vehicle_class",
                "direction",
                "confidence",
                "frame_idx",
                "pts_ms",
                "dwell_ms",
            ],
        )
    )
    for ev in events:
        ws_ev.append(
            _styled_body_row(
                ws_ev,
                [
                    ev.id,
                    ev.crossed_at.isoformat(),
                    ev.camera_id,
                    ev.line_id,
                    ev.run_id,
                    ev.track_id,
                    ev.vehicle_class,
                    ev.direction,
                    round(float(ev.confidence), 4),
                    ev.frame_idx,
                    round(float(ev.pts_ms), 2),
                    round(float(ev.dwell_ms), 2),
                ],
            )
        )

    out_buf = io.BytesIO()
    wb.save(out_buf)
    return out_buf.getvalue()


@router.get(
    "/analytics/export",
    dependencies=[Depends(require_role("auditor"))],
)
def export_analytics(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    format: Annotated[str, Query(description="Định dạng xuất: csv hoặc xlsx")] = "csv",
    camera_id: str | None = None,
    run_id: str | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> Response:
    """Xuất báo cáo sự kiện qua vạch dưới dạng CSV (UTF-8-SIG streaming) hoặc Excel `.xlsx`."""
    fmt = format.lower().strip()
    if fmt not in ("csv", "xlsx"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Định dạng export '{format}' không hợp lệ. Chỉ hỗ trợ 'csv' hoặc 'xlsx'.",
        )

    if fmt == "csv":
        session_factory: sessionmaker[Session] = request.app.state.session_factory
        return StreamingResponse(
            _stream_csv_chunks(
                session_factory=session_factory,
                camera_id=camera_id,
                run_id=run_id,
                start_utc=start_utc,
                end_utc=end_utc,
            ),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="vn_toll_crossing_events.csv"'
            },
        )

    summary_stmt = (
        _apply_event_filters(
            select(
                CrossingEvent.vehicle_class,
                CrossingEvent.direction,
                func.count(CrossingEvent.id),
                func.avg(CrossingEvent.confidence),
            ),
            camera_id=camera_id,
            run_id=run_id,
            direction=None,
            vehicle_class=None,
            start_utc=start_utc,
            end_utc=end_utc,
        )
        .group_by(CrossingEvent.vehicle_class, CrossingEvent.direction)
        .order_by(CrossingEvent.vehicle_class.asc(), CrossingEvent.direction.asc())
    )
    summary_rows = [
        (str(v_cls), str(direction), int(cnt), round(float(avg_c or 0.0), 4))
        for v_cls, direction, cnt, avg_c in db.execute(summary_stmt).all()
    ]

    stmt = (
        _apply_event_filters(
            select(CrossingEvent),
            camera_id=camera_id,
            run_id=run_id,
            direction=None,
            vehicle_class=None,
            start_utc=start_utc,
            end_utc=end_utc,
        )
        .order_by(CrossingEvent.crossed_at.asc())
        .limit(MAX_XLSX_EXPORT_EVENTS)
    )
    events_iter = db.scalars(stmt).yield_per(1000)

    return Response(
        content=_build_xlsx_bytes(summary_rows, events_iter),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="vn_toll_analytics.xlsx"'},
    )


def _read_report_json(project_root: Path, filename: str) -> dict[str, Any]:
    path = project_root / "reports" / filename
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chưa tìm thấy file báo cáo '{filename}'.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@router.get(
    "/benchmarks/step5",
    dependencies=[Depends(require_role("auditor"))],
)
def get_step5_benchmarks(request: Request) -> dict[str, Any]:
    """Trả về dữ liệu tổng hợp 4 mô hình x 3 recipes từ Step 5."""
    return _read_report_json(request.app.state.project_root, "step5_training_summary.json")


@router.get(
    "/benchmarks/step6",
    dependencies=[Depends(require_role("auditor"))],
)
def get_step6_benchmarks(request: Request) -> dict[str, Any]:
    """Trả về dữ liệu benchmark 3 tầng + CPU/GPU latency + Commercial Scorecard từ Step 6."""
    return _read_report_json(request.app.state.project_root, "step6_benchmark_results.json")


@router.get(
    "/health/logs",
    response_model=list[SystemHealthLogRead],
    dependencies=[Depends(require_role("auditor"))],
)
def list_health_logs(
    db: Annotated[Session, Depends(get_db)],
    camera_id: str | None = None,
    run_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[SystemHealthLog]:
    """Liệt kê log telemetry FPS & VRAM của Worker."""
    stmt = select(SystemHealthLog).order_by(SystemHealthLog.logged_at.desc()).limit(limit)
    if camera_id:
        stmt = stmt.where(SystemHealthLog.camera_id == camera_id)
    if run_id:
        stmt = stmt.where(SystemHealthLog.run_id == run_id)
    return list(db.scalars(stmt).all())
