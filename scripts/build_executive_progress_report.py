"""Build executive progress reports (DOCX + offline-safe 3D HTML) for VN-Toll v1.3.0.

Reads 100% of verified metrics, requirements, 6-layer tech stack, 7-source dataset
provenance, reality gap analysis, QA/security results, and Phase 3 charts dynamically
from ``reports/exports/_progress_report_facts_v1.3.0.json``.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

ROOT_DIR = Path(__file__).resolve().parents[1]
FACTS_PATH = ROOT_DIR / "reports" / "exports" / "_progress_report_facts_v1.3.0.json"
DOCX_OUTPUT = ROOT_DIR / "reports" / "exports" / "Bao_Cao_Tien_Do_VN_Traffic_v1.3.0.docx"
HTML_OUTPUT = ROOT_DIR / "reports" / "exports" / "Bao_Cao_Tien_Do_VN_Traffic_v1.3.0.html"

PALETTE = {
    "ink": "0F172A",
    "navy": "1E3A5F",
    "blue": "2563EB",
    "blue_soft": "EFF6FF",
    "blue_border": "BFDBFE",
    "emerald": "059669",
    "emerald_soft": "ECFDF5",
    "emerald_border": "A7F3D0",
    "amber": "D97706",
    "amber_soft": "FFFBEB",
    "amber_border": "FDE68A",
    "surface": "F8FAFC",
    "surface_alt": "F1F5F9",
    "border": "E2E8F0",
    "border_strong": "CBD5E1",
    "slate": "475569",
    "white": "FFFFFF",
}

FONT_FAMILY = "Segoe UI"

CHART_DISPLAY_ORDER = [
    "step6_01_pareto_map_vs_fps.png",
    "step6_03_per_class_ap_and_confusion.png",
    "step6_06_commercial_decision_scorecard.png",
    "step6_05_cpu_gpu_latency_breakdown.png",
]

STRATUM_LABELS_VI = {
    "day_clear": "Ban ngày quang đãng",
    "night_glare": "Ban đêm chói đèn pha",
    "rain_reflection": "Mưa & phản quang mặt đường",
    "peak_congestion": "Ùn tắc cao điểm",
    "high_speed": "Tốc độ cao (cao tốc)",
}

CLASS_LABELS_VI = {
    "motorbike": "Xe máy (motorbike)",
    "bicycle": "Xe đạp (bicycle)",
    "car": "Ô tô / Bán tải (car)",
    "bus": "Xe buýt / Khách (bus)",
    "truck": "Xe tải đơn (truck)",
    "container_trailer": "Đầu kéo Container (container_trailer)",
}


def no_emdash(text: str) -> str:
    """Replace any U+2014 em-dash with ASCII separator so output contains zero em-dashes."""
    return text.replace(" \u2014 ", " - ").replace("\u2014", "-")


def sanitize_obj(value: Any) -> Any:
    """Recursively strip U+2014 em-dashes from all strings loaded from JSON."""
    if isinstance(value, str):
        return no_emdash(value)
    if isinstance(value, list):
        return [sanitize_obj(item) for item in value]
    if isinstance(value, dict):
        return {k: sanitize_obj(v) for k, v in value.items()}
    return value


def hex_rgb(hex_code: str) -> RGBColor:
    return RGBColor.from_string(hex_code)


def fmt_int(value: int | float) -> str:
    return f"{int(round(value)):,}".replace(",", ".")


def fmt_pct(ratio: float, decimals: int = 2) -> str:
    return f"{ratio * 100:.{decimals}f}%"


def fmt_pp(delta_ratio: float, decimals: int = 2) -> str:
    sign = "+" if delta_ratio >= 0 else ""
    return f"{sign}{delta_ratio * 100:.{decimals}f} pp"


def fmt_rel_pct(rel_pct: float, decimals: int = 1) -> str:
    sign = "+" if rel_pct >= 0 else ""
    return f"{sign}{rel_pct:.{decimals}f}%"


def fmt_date_vi(iso_date: str | None) -> str:
    if not iso_date:
        return "Kế hoạch"
    parts = iso_date.split("-")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return f"{parts[2]}/{parts[1]}/{parts[0]}"
    return no_emdash(iso_date)


def load_facts(path: Path = FACTS_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Verified facts file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return sanitize_obj(raw)


def index_models(facts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["model_key"]: m for m in facts["models"]}


def get_ordered_charts(facts: dict[str, Any]) -> list[dict[str, Any]]:
    by_name = {c["filename"]: c for c in facts["selected_charts"]}
    ordered: list[dict[str, Any]] = []
    for name in CHART_DISPLAY_ORDER:
        if name in by_name:
            ordered.append(by_name[name])
    seen = {c["filename"] for c in ordered}
    for chart in facts["selected_charts"]:
        if chart["filename"] not in seen:
            ordered.append(chart)
    return ordered


def build_view_model(facts: dict[str, Any]) -> dict[str, Any]:
    """Assemble structured presentation records strictly from the verified JSON."""
    project = facts["project"]
    dataset = facts["dataset"]
    models_map = index_models(facts)
    summary = facts["model_progression_summary"]
    qa = facts["qa_and_security"]
    load_test = qa["load_test"]
    problem_reqs = facts["problem_requirements"]
    tech_stack = facts["tech_stack"]

    rt = models_map["rt_detr_v2"]
    rf = models_map["rf_detr"]
    df = models_map["d_fine"]
    yo = models_map["yolo26"]

    total_tests = qa["pytest_passed"] + qa["pytest_failed"]
    total_vulns = qa["pip_audit_vulnerabilities"] + qa["npm_audit_vulnerabilities"]
    onnx_ready = sum(1 for m in facts["models"] if m.get("onnx_path"))
    total_models = len(facts["models"])

    kpis = [
        {
            "label": "DỮ LIỆU THẬT (VN-6)",
            "value": f"{fmt_int(dataset['total_images'])} ảnh",
            "sub": (
                f"{fmt_int(dataset['total_boxes'])} box · "
                f"VisDrone {dataset['visdrone_ratio_pct']:.2f}% · "
                f"{dataset['group_overlap_count']} rò rỉ"
            ),
            "accent": PALETTE["ink"],
        },
        {
            "label": f"ĐỘ CHÍNH XÁC #1 ({rt['display_name']})",
            "value": f"{fmt_pct(rt['golden_map50'])} mAP@50",
            "sub": (
                f"{fmt_pp(rt['delta_phase2_to_phase3']['golden_map50_abs'])} "
                f"({fmt_rel_pct(rt['delta_phase2_to_phase3']['golden_map50_rel_pct'])}) so với Pha 2"
            ),
            "accent": PALETTE["blue"],
        },
        {
            "label": "TỐC ĐỘ CPU BIÊN (OPENVINO)",
            "value": f"{yo['cpu_openvino_fps']:.2f} / {df['cpu_openvino_fps']:.2f} FPS",
            "sub": f"{yo['display_name']} (AGPL-3.0) · {df['display_name']} (Apache-2.0)",
            "accent": PALETTE["emerald"],
        },
        {
            "label": "KIỂM THỬ TỰ ĐỘNG (QA)",
            "value": f"{qa['pytest_passed']}/{total_tests} PASS",
            "sub": (
                f"Ruff {qa['ruff_errors']} lỗi · "
                f"Load Test {load_test['error_count']} lỗi ({load_test['concurrent_api_requests']} API)"
            ),
            "accent": PALETTE["emerald"],
        },
        {
            "label": "KIỂM TOÁN BẢO MẬT",
            "value": f"{total_vulns} Lỗ hổng",
            "sub": (
                f"Quét {qa['pip_audit_packages_scanned']} gói Python + NPM · "
                f"{qa['secrets']} secret / {qa['sinks']} sink"
            ),
            "accent": PALETTE["ink"],
        },
        {
            "label": "TRỌNG SỐ & ĐỒNG BỘ",
            "value": f"{onnx_ready}/{total_models} ONNX Sẵn sàng",
            "sub": (
                f"GitHub {project['current_version']} · "
                f"Kaggle {project['kaggle_assets']['datasets']} DS + "
                f"{project['kaggle_assets']['kernels']} Kernels · Notion"
            ),
            "accent": PALETTE["blue"],
        },
    ]

    milestone_rows: list[dict[str, str]] = []
    for m in facts["milestones"]:
        is_done = m["status"] == "completed"
        if m["version"] == "v1.0.0":
            stage = "Bước 1-9 (v1.0.0)"
            deliverable = (
                "Kiến trúc lõi 9 bước: chuẩn hóa VN-6, Two-Gate ByteTrack, "
                "FastAPI + SQLite WAL, React UI & bảo mật 7 lớp."
            )
            metric = "Nền tảng Full-Stack hoàn chỉnh"
        elif m["version"] == "v1.1.0":
            stage = "Pha 1 (v1.1.0)"
            deliverable = (
                "Fine-tune pilot 4 mô hình trên tập ảnh thật đầu tiên "
                "và thiết lập bộ đánh giá chuẩn GOLDEN_REAL."
            )
            metric = (
                f"{fmt_int(m['dataset_images'])} ảnh · "
                f"{fmt_int(m['dataset_boxes'])} box · "
                f"TB {fmt_pct(m['mean_golden_map50'])}"
            )
        elif m["version"] == "v1.2.0":
            stage = "Pha 2 (v1.2.0)"
            deliverable = (
                "Mở rộng dữ liệu huấn luyện sâu, đóng gói Docker Compose, "
                "QA RBAC & đồng bộ Kaggle T4 x2."
            )
            metric = (
                f"{fmt_int(m['dataset_images'])} ảnh · "
                f"{fmt_int(m['dataset_boxes'])} box · "
                f"TB {fmt_pct(m['mean_golden_map50'])}"
            )
        elif m["version"] == "v1.3.0":
            stage = "Pha 3 (v1.3.0)"
            deliverable = (
                "Mở rộng 7 nguồn ảnh thật, huấn luyện sâu 4 mô hình, "
                "nâng cấp giao diện sáng tối giản & Video-2 HUD."
            )
            metric = (
                f"{fmt_int(m['dataset_images'])} ảnh · {fmt_int(m['dataset_boxes'])} box · "
                f"TB {fmt_pct(m['mean_golden_map50'])} "
                f"({fmt_rel_pct(summary['delta_phase2_to_phase3_mean_map50_rel_pct'], 2)})"
            )
        else:
            stage = "Pha 4 (Kế hoạch)"
            deliverable = (
                "Camera RTSP/Webcam auto-reconnect, Evidence Snapshot, "
                "cảnh báo Toast/Telegram & suy luận biên OpenVINO."
            )
            metric = "Mục tiêu triển khai trạm thực tế"

        date_commit = (
            f"{fmt_date_vi(m['date'])}\n({m['commit']})" if m.get("commit") else "Tiếp theo"
        )
        milestone_rows.append(
            {
                "stage": stage,
                "date_commit": date_commit,
                "deliverable": deliverable,
                "metric": metric,
                "status_label": "HOÀN THÀNH" if is_done else "TIẾP THEO",
                "is_done": "1" if is_done else "0",
            }
        )

    model_order = ["rt_detr_v2", "rf_detr", "d_fine", "yolo26"]
    benchmark_rows: list[dict[str, Any]] = []
    manifold_points: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []

    for key in model_order:
        m = models_map[key]
        p2 = m["phase2_baseline"]["golden_map50"]
        p3 = m["golden_map50"]
        d_abs = m["delta_phase2_to_phase3"]["golden_map50_abs"]
        d_rel = m["delta_phase2_to_phase3"]["golden_map50_rel_pct"]
        ap = m["per_class_ap50"]
        sc = m["scorecard"]
        benchmark_rows.append(
            {
                "model_key": key,
                "name": m["display_name"],
                "family": m["family"],
                "map50_transition": f"{fmt_pct(p2)} -> {fmt_pct(p3)}",
                "map50_delta": f"{fmt_pp(d_abs)} ({fmt_rel_pct(d_rel)})",
                "map50_95": fmt_pct(m["golden_map50_95"]),
                "val_f1_pair": f"{m['val_f1']:.3f} / {m['val_macro_f1']:.3f}",
                "class_ap_triple": (
                    f"{ap['truck'] * 100:.1f}% / "
                    f"{ap['motorbike'] * 100:.1f}% / "
                    f"{ap['container_trailer'] * 100:.1f}%"
                ),
                "cpu_fps": f"{m['cpu_openvino_fps']:.2f} FPS",
                "gpu_fps": f"{m['gpu_fps']:.2f} FPS",
                "onnx_mb": f"{m['onnx_mb']:.2f} MB",
                "params_m": f"{m['params_m']:.2f}M",
                "license": m["license"],
                "commercial_safe": m["commercial_safe"],
                "score": f"{sc['total_score']:.2f}",
                "rank": sc["rank"],
                "tier": sc["recommendation_tier"],
            }
        )
        manifold_points.append(
            {
                "model_key": key,
                "name": m["display_name"],
                "family": m["family"],
                "map50_pct": round(m["golden_map50"] * 100, 2),
                "map50_95_pct": round(m["golden_map50_95"] * 100, 2),
                "val_f1": round(m["val_f1"], 3),
                "cpu_openvino_fps": m["cpu_openvino_fps"],
                "gpu_fps": m["gpu_fps"],
                "onnx_mb": m["onnx_mb"],
                "params_m": m["params_m"],
                "license": m["license"],
                "commercial_safe": m["commercial_safe"],
                "score": sc["total_score"],
                "tier": sc["recommendation_tier"],
                "container_ap50": round(ap["container_trailer"] * 100, 1),
                "moto_ap50": round(ap["motorbike"] * 100, 1),
            }
        )

    for stratum_key, label_vi in STRATUM_LABELS_VI.items():
        stratum_rows.append(
            {
                "key": stratum_key,
                "label_vi": label_vi,
                "image_count": dataset["stratum_image_counts"][stratum_key],
                "golden_count": dataset["golden_tier_a_strata"][stratum_key],
                "rt_detr_v2": rt["per_stratum_f1"][stratum_key],
                "rf_detr": rf["per_stratum_f1"][stratum_key],
                "d_fine": df["per_stratum_f1"][stratum_key],
                "yolo26": yo["per_stratum_f1"][stratum_key],
            }
        )

    ordered_charts = []
    for idx, chart in enumerate(get_ordered_charts(facts), start=1):
        chart_path = ROOT_DIR / chart["path"]
        if not chart_path.is_file():
            raise FileNotFoundError(f"Selected chart not found: {chart_path}")
        raw_caption = no_emdash(chart["caption_vi"])
        if raw_caption.startswith("Hình ") and ":" in raw_caption:
            caption_body = raw_caption.split(":", 1)[1].strip()
            caption = f"Hình {idx}: {caption_body}"
        else:
            caption = f"Hình {idx}: {raw_caption}"
        ordered_charts.append(
            {
                "index": idx,
                "filename": chart["filename"],
                "abs_path": chart_path,
                "width_px": chart["width"],
                "height_px": chart["height"],
                "caption": caption,
                "takeaway": no_emdash(chart["executive_takeaway_vi"]),
            }
        )

    arch_rows = [
        {
            "module": "AI Đếm Hai Cổng & Video-2 HUD",
            "details": (
                "Kiến trúc Two-Gate kết hợp ByteTrack loại nhiễu rung biên; "
                "hiển thị Video-2 HUD trực quan theo thời gian thực "
                "(khung nhận diện, Track ID, bảng đếm 6 nhóm VN-6)."
            ),
            "proof": (
                f"Đếm chính xác {rt['tier_c_counting']['counting_accuracy_pct']:.0f}% "
                f"(MAE {rt['tier_c_counting']['mae']:.1f}, IDSW {rt['tier_b_mot']['idsw']}, "
                f"MOTA {rt['tier_b_mot']['mota']:.2f}, IDF1 {rt['tier_b_mot']['idf1']:.3f})."
            ),
        },
        {
            "module": "Backend FastAPI, Worker & CSDL 7 Bảng",
            "details": (
                "API bất đồng bộ tách riêng tiến trình Worker xử lý video; "
                "lưu trữ trên 7 bảng SQLite chế độ WAL "
                "(tương thích TimescaleDB / PostgreSQL 16)."
            ),
            "proof": (
                f"Load Test {load_test['writer_threads'] + load_test['reader_threads']} luồng: "
                f"{load_test['total_events_written']} sự kiện, "
                f"chặn {load_test['duplicate_attempts_ignored']} trùng lặp, "
                f"P50 {load_test['p50_ms']:.1f} ms, {load_test['error_count']} lỗi."
            ),
        },
        {
            "module": "Giao Diện Quản Trị Sáng Tối Giản",
            "details": (
                "Web Dashboard React 19 tối giản, mật độ thoáng cho vận hành viên: "
                "theo dõi lưu lượng 6 loại xe, quản lý phiên phân tích và xem lại Video-2 HUD."
            ),
            "proof": (
                f"Build frontend {qa['npm_build'].upper()} ({qa['frontend_dist_built_at']}); "
                f"{qa['npm_audit_vulnerabilities']} lỗ hổng npm audit."
            ),
        },
        {
            "module": "Bảo Mật 7 Lớp & Ẩn Danh (Privacy Blur)",
            "details": (
                "Phân quyền RBAC + JWT HS256, Fernet AES-128, chống SSRF 2 bộ phân tích, "
                "Rate Limiter, làm mờ tự động khuôn mặt/biển số và rà quét mã nguồn tĩnh."
            ),
            "proof": (
                f"Audit PASS: {qa['pip_audit_vulnerabilities']} CVE trên "
                f"{qa['pip_audit_packages_scanned']} gói Python, "
                f"{qa['secrets']} secret lộ, {qa['sinks']} sink nguy hiểm."
            ),
        },
        {
            "module": "Kiểm Thử Tự Động & Đóng Gói Triển Khai",
            "details": (
                "Bộ kiểm thử tự động Pytest, kiểm chuẩn mã nguồn Ruff, "
                "đóng gói Docker Compose 3 services và đồng bộ trọng số ONNX + Kaggle T4 x2."
            ),
            "proof": (
                f"{qa['pytest_passed']}/{total_tests} Pytest PASS, "
                f"{qa['ruff_errors']} lỗi Ruff, {onnx_ready}/{total_models} trọng số ONNX."
            ),
        },
    ]

    phase4_milestone = next(m for m in facts["milestones"] if m["status"] == "planned")
    phase4_rows = [
        {
            "item": "1. Kết nối Camera RTSP / Webcam Realtime",
            "scope": phase4_milestone["planned_features"][0],
            "priority": "Ưu tiên #1",
        },
        {
            "item": "2. Chụp Ảnh Bằng Chứng (Evidence Snapshot)",
            "scope": phase4_milestone["planned_features"][1],
            "priority": "Ưu tiên #2",
        },
        {
            "item": "3. Cảnh Báo Tức Thời (Toast & Telegram)",
            "scope": phase4_milestone["planned_features"][2],
            "priority": "Ưu tiên #3",
        },
        {
            "item": "4. Tối Ưu Suy Luận Biên (ONNX / OpenVINO)",
            "scope": phase4_milestone["planned_features"][3],
            "priority": "Ưu tiên #4",
        },
    ]

    class_dist_rows = []
    max_cls_boxes = max(dataset["per_class_boxes"].values())
    for cls_key, boxes in dataset["per_class_boxes"].items():
        class_dist_rows.append(
            {
                "key": cls_key,
                "label": CLASS_LABELS_VI.get(cls_key, cls_key),
                "boxes": boxes,
                "share_pct": (boxes / dataset["total_boxes"]) * 100.0,
                "bar_pct": (boxes / max_cls_boxes) * 100.0,
            }
        )

    return {
        "project": project,
        "dataset": dataset,
        "problem_requirements": problem_reqs,
        "tech_stack": tech_stack,
        "models": models_map,
        "summary": summary,
        "qa": qa,
        "load_test": load_test,
        "kpis": kpis,
        "milestone_rows": milestone_rows,
        "benchmark_rows": benchmark_rows,
        "manifold_points": manifold_points,
        "stratum_rows": stratum_rows,
        "class_dist_rows": class_dist_rows,
        "charts": ordered_charts,
        "arch_rows": arch_rows,
        "phase4_rows": phase4_rows,
        "report_date_vi": fmt_date_vi(project["report_date"]),
        "excel_rel": "reports/exports/vn_toll_4model_benchmark_report.xlsx",
        "md_rel": "docs/11_bao_cao_tien_do_gui_chu_v1.3.0.md",
    }


# ---------------------------------------------------------------------------
# DOCX XML & Styling Helpers
# ---------------------------------------------------------------------------


def set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag == qn("w:shd"):
            tc_pr.remove(child)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_cell_margins(
    cell: Any,
    top: int = 80,
    bottom: int = 80,
    left: int = 105,
    right: int = 105,
) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag == qn("w:tcMar"):
            tc_pr.remove(child)
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_cell_borders(
    cell: Any,
    *,
    top: tuple[str, str, str] | None = None,
    bottom: tuple[str, str, str] | None = None,
    left: tuple[str, str, str] | None = None,
    right: tuple[str, str, str] | None = None,
) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag == qn("w:tcBorders"):
            tc_pr.remove(child)
    tc_borders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None:
            continue
        val, sz, color = spec
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        tc_borders.append(el)
    tc_pr.append(tc_borders)


def set_table_borders(
    table: Any,
    color: str = PALETTE["border_strong"],
    sz: str = "4",
    val: str = "single",
    inside_v: bool = False,
) -> None:
    tbl_pr = table._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag == qn("w:tblBorders"):
            tbl_pr.remove(child)
    iv_val = val if inside_v else "none"
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="{iv_val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def set_table_borderless(table: Any) -> None:
    set_table_borders(table, color="FFFFFF", sz="0", val="none", inside_v=False)


def set_table_cell_spacing(table: Any, spacing_dxa: int) -> None:
    tbl_pr = table._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag == qn("w:tblCellSpacing"):
            tbl_pr.remove(child)
    el = OxmlElement("w:tblCellSpacing")
    el.set(qn("w:w"), str(spacing_dxa))
    el.set(qn("w:type"), "dxa")
    tbl_pr.append(el)


def set_table_fixed_layout(table: Any, col_widths_in: list[float]) -> None:
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_layout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tbl_pr.append(tbl_layout)
    total_dxa = int(round(sum(col_widths_in) * 1440))
    tbl_w = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>')
    for child in list(tbl_pr):
        if child.tag == qn("w:tblW"):
            tbl_pr.remove(child)
    tbl_pr.append(tbl_w)
    for row in table.rows:
        for cell, width_in in zip(row.cells, col_widths_in, strict=False):
            cell.width = Inches(width_in)
            tc_pr = cell._tc.get_or_add_tcPr()
            for child in list(tc_pr):
                if child.tag == qn("w:tcW"):
                    tc_pr.remove(child)
            tc_w = parse_xml(
                f'<w:tcW {nsdecls("w")} w:w="{int(round(width_in * 1440))}" w:type="dxa"/>'
            )
            tc_pr.append(tc_w)


def set_row_cant_split(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def set_row_header(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def style_run(
    run: Any,
    *,
    size: float = 9.3,
    bold: bool = False,
    italic: bool = False,
    color: str = PALETTE["ink"],
    font_name: str = FONT_FAMILY,
) -> Any:
    run.font.name = font_name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = hex_rgb(color)
    r_pr = run._r.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        r_fonts.set(qn(f"w:{attr}"), font_name)
    return run


def add_styled_paragraph(
    container: Any,
    text: str = "",
    *,
    size: float = 9.3,
    bold: bool = False,
    italic: bool = False,
    color: str = PALETTE["ink"],
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.LEFT,
    space_before: float = 0,
    space_after: float = 3,
    line_spacing: float = 1.15,
    keep_with_next: bool = False,
) -> Any:
    p = container.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    pf.keep_with_next = keep_with_next
    if text:
        style_run(p.add_run(no_emdash(text)), size=size, bold=bold, italic=italic, color=color)
    return p


def add_hyperlink(
    paragraph: Any, url: str, label: str, color: str = PALETTE["blue"], size: float = 8.8
) -> None:
    part = paragraph.part
    r_id = part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    r_fonts = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        r_fonts.set(qn(f"w:{attr}"), FONT_FAMILY)
    r_pr.append(r_fonts)

    c_el = OxmlElement("w:color")
    c_el.set(qn("w:val"), color)
    r_pr.append(c_el)

    u_el = OxmlElement("w:u")
    u_el.set(qn("w:val"), "single")
    r_pr.append(u_el)

    sz_el = OxmlElement("w:sz")
    sz_el.set(qn("w:val"), str(int(size * 2)))
    r_pr.append(sz_el)
    sz_cs = OxmlElement("w:szCs")
    sz_cs.set(qn("w:val"), str(int(size * 2)))
    r_pr.append(sz_cs)

    new_run.append(r_pr)
    t_el = OxmlElement("w:t")
    t_el.text = no_emdash(label)
    new_run.append(t_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_page_number_field(paragraph: Any, color: str = PALETTE["slate"], size: float = 8.4) -> None:
    for field_name, prefix in (("PAGE", "Trang "), ("NUMPAGES", " / ")):
        style_run(paragraph.add_run(prefix), size=size, color=color)
        run = paragraph.add_run()
        style_run(run, size=size, bold=True, color=color)
        fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
        instr = parse_xml(
            f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_name} </w:instrText>'
        )
        fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
        fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
        run._r.append(fld_begin)
        run._r.append(instr)
        run._r.append(fld_sep)
        run._r.append(fld_end)


def add_section_heading(
    doc: Document, number: str, title: str, subtitle: str | None = None
) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(2 if subtitle else 6)
    pf.keep_with_next = True
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="12" w:space="4" w:color="{PALETTE["blue"]}"/>'
        f"</w:pBdr>"
    )
    p_pr.append(p_bdr)
    style_run(p.add_run(f"{number}  "), size=13.0, bold=True, color=PALETTE["blue"])
    style_run(p.add_run(no_emdash(title)), size=13.0, bold=True, color=PALETTE["navy"])
    if subtitle:
        add_styled_paragraph(
            doc,
            subtitle,
            size=8.9,
            color=PALETTE["slate"],
            space_before=1,
            space_after=6,
            keep_with_next=True,
        )


def add_sub_heading(doc: Document, text: str) -> None:
    add_styled_paragraph(
        doc,
        no_emdash(text),
        size=10.3,
        bold=True,
        color=PALETTE["navy"],
        space_before=7,
        space_after=4,
        keep_with_next=True,
    )


def add_callout_box(
    doc: Document,
    title: str,
    bullets: list[tuple[str, str]],
    *,
    accent_hex: str = PALETTE["blue"],
    fill_hex: str = PALETTE["blue_soft"],
    border_hex: str = PALETTE["blue_border"],
    width_in: float = 6.97,
) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_table_fixed_layout(tbl, [width_in])
    set_row_cant_split(tbl.rows[0])
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=100, bottom=100, left=150, right=130)
    set_cell_borders(
        cell,
        top=("single", "4", border_hex),
        bottom=("single", "4", border_hex),
        right=("single", "4", border_hex),
        left=("single", "24", accent_hex),
    )

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    p0.paragraph_format.line_spacing = 1.15
    style_run(p0.add_run(no_emdash(title)), size=9.8, bold=True, color=accent_hex)

    for lead, body in bullets:
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Inches(0.14)
        p.paragraph_format.first_line_indent = Inches(-0.14)
        p.paragraph_format.line_spacing = 1.15
        style_run(p.add_run("▪ "), size=8.8, bold=True, color=accent_hex)
        if lead:
            style_run(p.add_run(f"{no_emdash(lead)}: "), size=8.8, bold=True, color=PALETTE["ink"])
        style_run(p.add_run(no_emdash(body)), size=8.8, color=PALETTE["ink"])


def style_table_header(
    row: Any, headers: list[str], *, center_cols: set[int] | None = None
) -> None:
    set_row_header(row)
    set_row_cant_split(row)
    center_set = center_cols or set()
    for idx, (cell, text) in enumerate(zip(row.cells, headers, strict=True)):
        set_cell_shading(cell, PALETTE["navy"])
        set_cell_margins(cell, top=80, bottom=80, left=75, right=75)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx in center_set else WD_ALIGN_PARAGRAPH.LEFT
        style_run(p.add_run(no_emdash(text)), size=8.1, bold=True, color=PALETTE["white"])


# ---------------------------------------------------------------------------
# DOCX Document Builder (Problem -> Tech Stack -> Data Reality -> Results -> QA -> Phase 4)
# ---------------------------------------------------------------------------


def build_docx(vm: dict[str, Any], output_path: Path = DOCX_OUTPUT) -> Path:
    doc = Document()

    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Inches(0.62)
    section.bottom_margin = Inches(0.62)
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)
    section.header_distance = Inches(0.30)
    section.footer_distance = Inches(0.30)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = FONT_FAMILY
    normal.font.size = Pt(9.3)
    normal.font.color.rgb = hex_rgb(PALETTE["ink"])

    project = vm["project"]
    dataset = vm["dataset"]
    problem_reqs = vm["problem_requirements"]
    tech_stack = vm["tech_stack"]
    summary = vm["summary"]
    qa = vm["qa"]
    load_test = vm["load_test"]
    rt = vm["models"]["rt_detr_v2"]
    rf = vm["models"]["rf_detr"]
    df = vm["models"]["d_fine"]
    yo = vm["models"]["yolo26"]
    total_tests = qa["pytest_passed"] + qa["pytest_failed"]

    # Running Header & Footer (Pages 2+)
    hdr_p = section.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hdr_p.paragraph_format.space_after = Pt(2)
    hdr_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="4" w:space="3" w:color="{PALETTE["border_strong"]}"/>'
        f"</w:pBdr>"
    )
    hdr_p._p.get_or_add_pPr().append(hdr_bdr)
    style_run(
        hdr_p.add_run(f"VN-Toll Vehicle Counting | Báo Cáo Tiến Độ {project['current_version']}"),
        size=8.4,
        bold=True,
        color=PALETTE["navy"],
    )
    style_run(
        hdr_p.add_run(f"   ·   Commit {project['latest_commit_hash']}   ·   {vm['report_date_vi']}"),
        size=8.2,
        color=PALETTE["slate"],
    )

    ftr_tbl = section.footer.add_table(rows=1, cols=2, width=Inches(6.97))
    set_table_borderless(ftr_tbl)
    set_table_fixed_layout(ftr_tbl, [4.87, 2.10])
    fl, fr = ftr_tbl.cell(0, 0), ftr_tbl.cell(0, 1)
    set_cell_margins(fl, top=40, bottom=0, left=0, right=0)
    set_cell_margins(fr, top=40, bottom=0, left=0, right=0)
    set_cell_borders(fl, top=("single", "4", PALETTE["border_strong"]))
    set_cell_borders(fr, top=("single", "4", PALETTE["border_strong"]))
    fl_p = fl.paragraphs[0]
    fl_p.paragraph_format.space_before = Pt(2)
    style_run(
        fl_p.add_run("Tài liệu nội bộ báo cáo quản lý dự án  ·  Người báo cáo: nguyndy"),
        size=8.1,
        color=PALETTE["slate"],
    )
    fr_p = fr.paragraphs[0]
    fr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fr_p.paragraph_format.space_before = Pt(2)
    add_page_number_field(fr_p)

    fp_ftr = section.first_page_footer.paragraphs[0]
    fp_ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(
        fp_ftr.add_run(
            f"VN-Toll Vehicle Counting ({project['current_version']})  ·  "
            f"Số liệu kiểm chứng từ báo cáo thực nghiệm gốc ngày {vm['report_date_vi']}"
        ),
        size=8.0,
        color=PALETTE["slate"],
    )

    # =========================================================================
    # PAGE 1: COVER, METADATA, 30s EXECUTIVE SUMMARY & 6-KPI GRID
    # =========================================================================
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(banner, [6.97])
    set_row_cant_split(banner.rows[0])
    bcell = banner.cell(0, 0)
    set_cell_shading(bcell, PALETTE["navy"])
    set_cell_margins(bcell, top=175, bottom=175, left=195, right=195)
    set_cell_borders(
        bcell,
        top=("single", "24", PALETTE["blue"]),
        bottom=("none", "0", PALETTE["navy"]),
        left=("none", "0", PALETTE["navy"]),
        right=("none", "0", PALETTE["navy"]),
    )

    bp0 = bcell.paragraphs[0]
    bp0.paragraph_format.space_after = Pt(4)
    style_run(
        bp0.add_run(f"BÁO CÁO TIẾN ĐỘ DỰ ÁN  ·  PHIÊN BẢN {project['current_version'].upper()}"),
        size=8.9,
        bold=True,
        color="93C5FD",
    )
    bp1 = bcell.add_paragraph()
    bp1.paragraph_format.space_after = Pt(5)
    bp1.paragraph_format.line_spacing = 1.15
    style_run(
        bp1.add_run("BÁO CÁO TIẾN ĐỘ DỰ ÁN: HỆ THỐNG AI ĐẾM PHƯƠNG TIỆN GIAO THÔNG VIỆT NAM"),
        size=15.0,
        bold=True,
        color=PALETTE["white"],
    )
    bp2 = bcell.add_paragraph()
    bp2.paragraph_format.space_after = Pt(0)
    style_run(
        bp2.add_run(
            "Nhận diện 6 nhóm phương tiện (VN-6)  ·  Kiến trúc đếm hai cổng Two-Gate + ByteTrack  ·  "
            "Sẵn sàng thương mại ($0 bản quyền Apache-2.0)"
        ),
        size=9.3,
        color="E2E8F0",
    )

    meta_tbl = doc.add_table(rows=1, cols=1)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(meta_tbl, [6.97])
    set_row_cant_split(meta_tbl.rows[0])
    mcell = meta_tbl.cell(0, 0)
    set_cell_shading(mcell, PALETTE["surface"])
    set_cell_margins(mcell, top=80, bottom=80, left=155, right=155)
    set_cell_borders(
        mcell,
        top=("none", "0", PALETTE["border_strong"]),
        bottom=("single", "6", PALETTE["border_strong"]),
        left=("single", "4", PALETTE["border_strong"]),
        right=("single", "4", PALETTE["border_strong"]),
    )
    mp = mcell.paragraphs[0]
    mp.paragraph_format.space_after = Pt(0)
    meta_pairs = [
        ("Phiên bản: ", project["current_version"]),
        ("  ·  Commit: ", project["latest_commit_hash"]),
        ("  ·  Người báo cáo: ", "nguyndy"),
        ("  ·  Người nhận: ", "Chú (Quản lý dự án)"),
        ("  ·  Ngày: ", vm["report_date_vi"]),
    ]
    for lbl, val in meta_pairs:
        style_run(mp.add_run(lbl), size=8.5, color=PALETTE["slate"])
        style_run(mp.add_run(val), size=8.5, bold=True, color=PALETTE["ink"])

    add_styled_paragraph(doc, "", size=4, space_after=4)

    add_callout_box(
        doc,
        "TÓM TẮT 30 GIÂY DÀNH CHO QUẢN LÝ DỰ ÁN",
        [
            (
                "Bước nhảy chất lượng Pha 3",
                (
                    f"Mở rộng dữ liệu thật lên {fmt_int(dataset['total_images'])} ảnh "
                    f"({fmt_int(dataset['total_boxes'])} box, 0 rò rỉ) giúp mAP@50 trung bình 4 mô hình "
                    f"tăng {fmt_rel_pct(summary['delta_phase2_to_phase3_mean_map50_rel_pct'], 2)}; "
                    f"{rt['display_name']} dẫn đầu {fmt_pct(rt['golden_map50'])} "
                    f"({fmt_pp(rt['delta_phase2_to_phase3']['golden_map50_abs'])})."
                ),
            ),
            (
                "Sẵn sàng thương mại ($0 bản quyền)",
                (
                    f"Bộ 3 mô hình Apache-2.0 đáp ứng đủ kịch bản GPU ({rf['display_name']} hạng #1 "
                    f"Production {rf['scorecard']['total_score']:.2f}/100, {rt['display_name']} độ chính xác cao nhất) "
                    f"và CPU biên ({df['display_name']} {df['cpu_openvino_fps']:.2f} FPS OpenVINO, chỉ {df['onnx_mb']:.2f} MB)."
                ),
            ),
            (
                "Hệ thống ổn định & chuyển Pha 4",
                (
                    f"Hoàn tất giao diện sáng tối giản, Video-2 HUD, bảo mật 7 lớp "
                    f"({qa['pytest_passed']}/{total_tests} test PASS, 0 lỗ hổng); "
                    "sẵn sàng xin Chú duyệt 1 camera RTSP để triển khai Pha 4."
                ),
            ),
        ],
        accent_hex=PALETTE["blue"],
        fill_hex=PALETTE["blue_soft"],
        border_hex=PALETTE["blue_border"],
    )

    add_styled_paragraph(
        doc,
        "BẢNG CHỈ SỐ CỐT LÕI (KPI DASHBOARD - PHIÊN BẢN v1.3.0)",
        size=9.8,
        bold=True,
        color=PALETTE["navy"],
        space_before=9,
        space_after=5,
        keep_with_next=True,
    )

    kpi_tbl = doc.add_table(rows=2, cols=3)
    kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borderless(kpi_tbl)
    set_table_cell_spacing(kpi_tbl, 85)
    set_table_fixed_layout(kpi_tbl, [2.25, 2.25, 2.25])
    for r_idx in range(2):
        set_row_cant_split(kpi_tbl.rows[r_idx])
        for c_idx in range(3):
            item = vm["kpis"][r_idx * 3 + c_idx]
            cell = kpi_tbl.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_shading(cell, PALETTE["surface"])
            set_cell_margins(cell, top=105, bottom=105, left=115, right=105)
            set_cell_borders(
                cell,
                top=("single", "18", item["accent"]),
                bottom=("single", "4", PALETTE["border_strong"]),
                left=("single", "4", PALETTE["border_strong"]),
                right=("single", "4", PALETTE["border_strong"]),
            )
            p_lbl = cell.paragraphs[0]
            p_lbl.paragraph_format.space_after = Pt(4)
            style_run(p_lbl.add_run(item["label"]), size=7.7, bold=True, color=PALETTE["slate"])

            p_val = cell.add_paragraph()
            p_val.paragraph_format.space_after = Pt(4)
            style_run(p_val.add_run(item["value"]), size=13.5, bold=True, color=item["accent"])

            p_sub = cell.add_paragraph()
            p_sub.paragraph_format.space_after = Pt(0)
            p_sub.paragraph_format.line_spacing = 1.12
            style_run(p_sub.add_run(item["sub"]), size=7.9, color=PALETTE["slate"])

    add_styled_paragraph(doc, "", size=4, space_after=6)
    status_strip = doc.add_table(rows=1, cols=1)
    status_strip.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(status_strip, [6.97])
    set_row_cant_split(status_strip.rows[0])
    scell = status_strip.cell(0, 0)
    set_cell_shading(scell, PALETTE["emerald_soft"])
    set_cell_margins(scell, top=85, bottom=85, left=135, right=135)
    set_cell_borders(
        scell,
        top=("single", "4", PALETTE["emerald_border"]),
        bottom=("single", "4", PALETTE["emerald_border"]),
        left=("single", "18", PALETTE["emerald"]),
        right=("single", "4", PALETTE["emerald_border"]),
    )
    sp = scell.paragraphs[0]
    sp.paragraph_format.space_after = Pt(0)
    style_run(sp.add_run("TRẠNG THÁI CHUNG:  "), size=8.7, bold=True, color=PALETTE["emerald"])
    style_run(
        sp.add_run(
            f"Hoàn thành 9/9 bước lõi & 3 pha dữ liệu thật ({project['current_version']}) | "
            f"Phần cứng kiểm chuẩn: {project['evaluation_hardware']} | "
            "Sẵn sàng chuyển sang Pha 4 (Camera Realtime)."
        ),
        size=8.7,
        color=PALETTE["ink"],
    )

    # =========================================================================
    # SECTION 1: PROBLEM STATEMENT & BUSINESS REQUIREMENTS
    # =========================================================================
    doc.add_page_break()
    add_section_heading(
        doc,
        "PHẦN 1",
        "YÊU CẦU BÀI TOÁN & NHU CẦU DOANH NGHIỆP",
        "Đặt bài toán từ đặc thù giao thông hỗn hợp Việt Nam tại trạm thu phí và 5 yêu cầu kỹ thuật cốt lõi.",
    )

    add_callout_box(
        doc,
        "BỐI CẢNH ĐẶC THÙ & ĐIỂM NGHẼN TẠI TRẠM THU PHÍ VIỆT NAM",
        [
            ("Giao thông hỗn hợp mật độ cao", problem_reqs["context_vi"]),
            (
                "4 lỗi kinh điển cần xử lý triệt để",
                "Đếm lặp (double-counting) khi xe dừng-nhích trước barie; tách rời bounding box đầu kéo và rơ-moóc; chói đèn pha ban đêm (night glare); phản quang mặt đường khi mưa (rain reflection).",
            ),
        ],
        accent_hex=PALETTE["amber"],
        fill_hex=PALETTE["amber_soft"],
        border_hex=PALETTE["amber_border"],
    )

    add_sub_heading(doc, "1.1. Năm yêu cầu kỹ thuật & vận hành bắt buộc (REQ-01 .. REQ-05)")
    reqs = problem_reqs["requirements"]
    req_tbl = doc.add_table(rows=1 + len(reqs), cols=4)
    req_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(req_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    req_widths = [0.72, 1.75, 3.25, 1.25]
    style_table_header(
        req_tbl.rows[0],
        ["Mã", "Yêu cầu cốt lõi", "Đặc tả kỹ thuật & Chỉ tiêu", "Tham chiếu mã nguồn"],
        center_cols={0},
    )
    for idx, r in enumerate(reqs):
        row = req_tbl.rows[idx + 1]
        set_row_cant_split(row)
        bg = PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"]
        vals = [r["id"], r["title_vi"], r["detail_vi"], r["source_ref"]]
        for c_i, (cell, val) in enumerate(zip(row.cells, vals, strict=True)):
            set_cell_shading(cell, PALETTE["blue_soft"] if c_i == 0 else bg)
            set_cell_margins(cell, top=80, bottom=80, left=75, right=75)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            if c_i == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(p.add_run(val), size=8.3, bold=True, color=PALETTE["blue"])
            elif c_i == 1:
                style_run(p.add_run(val), size=8.5, bold=True, color=PALETTE["navy"])
            elif c_i == 3:
                style_run(p.add_run(val), size=7.6, color=PALETTE["slate"])
            else:
                style_run(p.add_run(val), size=8.3, color=PALETTE["ink"])
    set_table_fixed_layout(req_tbl, req_widths)

    # =========================================================================
    # SECTION 2: TECH STACK & 6-LAYER SYSTEM ARCHITECTURE
    # =========================================================================
    doc.add_page_break()
    add_section_heading(
        doc,
        "PHẦN 2",
        "CÔNG NGHỆ SỬ DỤNG & KIẾN TRÚC HỆ THỐNG (6 TẦNG)",
        "Toàn bộ ngăn xếp công nghệ (phiên bản thư viện thật trong .venv & frontend/package.json) phục vụ từ AI tới lưu trữ & bảo mật.",
    )

    stack_rows: list[tuple[str, str, str, str, str]] = []
    for idx, layer in enumerate(tech_stack, start=1):
        for comp in layer["components"]:
            stack_rows.append(
                (
                    f"Tầng {idx}: {layer['layer']}",
                    comp["name"],
                    comp["version"],
                    comp["role"],
                    comp["license"],
                )
            )

    st_tbl = doc.add_table(rows=1 + len(stack_rows), cols=5)
    st_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(st_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    st_widths = [1.45, 1.25, 1.35, 2.15, 0.77]
    style_table_header(
        st_tbl.rows[0],
        ["Tầng kiến trúc", "Thành phần", "Phiên bản kiểm chứng", "Vai trò kỹ thuật", "License"],
        center_cols={4},
    )
    for idx, row_vals in enumerate(stack_rows):
        row = st_tbl.rows[idx + 1]
        set_row_cant_split(row)
        bg = PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"]
        for c_i, (cell, val) in enumerate(zip(row.cells, row_vals, strict=True)):
            set_cell_margins(cell, top=65, bottom=65, left=65, right=65)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            if c_i == 4:
                is_agpl = "AGPL" in val
                set_cell_shading(cell, PALETTE["amber_soft"] if is_agpl else PALETTE["emerald_soft"])
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(
                    p.add_run(val),
                    size=7.6,
                    bold=True,
                    color=PALETTE["amber"] if is_agpl else PALETTE["emerald"],
                )
            else:
                set_cell_shading(cell, bg)
                if c_i == 0:
                    style_run(p.add_run(val), size=7.8, bold=True, color=PALETTE["navy"])
                elif c_i == 1:
                    style_run(p.add_run(val), size=8.1, bold=True, color=PALETTE["ink"])
                elif c_i == 2:
                    style_run(p.add_run(val), size=7.7, color=PALETTE["blue"])
                else:
                    style_run(p.add_run(val), size=7.9, color=PALETTE["ink"])
    set_table_fixed_layout(st_tbl, st_widths)

    # =========================================================================
    # SECTION 3: TRAINING DATA PROVENANCE (7 SOURCES), CLEAN PIPELINE & REALITY GAP
    # =========================================================================
    doc.add_page_break()
    add_section_heading(
        doc,
        "PHẦN 3",
        "DỮ LIỆU HUẤN LUYỆN: NGUỒN GỐC (7 TẬP THẬT), QUY TRÌNH SẠCH & SO SÁNH THỰC TẾ",
        "Minh bạch 100% nguồn dữ liệu công khai, quy trình chống rò rỉ tuyệt đối và đánh giá thẳng thắn khoảng trống thực tế Việt Nam.",
    )

    add_sub_heading(doc, "3.1. Bảng truy xuất nguồn gốc 7 tập dữ liệu thật (8.401 ảnh / 80.406 boxes)")
    sources = dataset["sources_catalog"]
    src_tbl = doc.add_table(rows=1 + len(sources), cols=6)
    src_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(src_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    src_widths = [1.10, 1.55, 0.72, 0.85, 1.25, 1.50]
    style_table_header(
        src_tbl.rows[0],
        ["Khóa nguồn", "Nền tảng / Repo ID", "License", "Số ảnh\n(T/V/Te)", "Góc nhìn Camera", "Vai trò trong VN-6"],
        center_cols={2, 3},
    )
    for idx, src in enumerate(sources):
        row = src_tbl.rows[idx + 1]
        set_row_cant_split(row)
        bg = PALETTE["blue_soft"] if src["source_key"] == "kaggle_road_vehicles" else (
            PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"]
        )
        sp = src["splits"]
        split_str = f"{fmt_int(src['actual_images'])}\n({sp['train']}/{sp['val']}/{sp['test']})"
        vals = [
            src["source_key"],
            f"{src['platform']}: {src['repo_id']}",
            src["license"].upper(),
            split_str,
            src["camera_view"],
            src["rationale_vi"],
        ]
        for c_i, (cell, val) in enumerate(zip(row.cells, vals, strict=True)):
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=60, right=60)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            if c_i in (2, 3):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if c_i == 0:
                style_run(p.add_run(val), size=7.8, bold=True, color=PALETTE["navy"])
            elif c_i == 1:
                style_run(p.add_run(f"{src['platform']} · "), size=7.6, bold=True, color=PALETTE["blue"])
                add_hyperlink(p, src["source_url"], src["repo_id"], color=PALETTE["blue"], size=7.5)
            elif c_i == 2:
                style_run(p.add_run(val), size=7.5, bold=True, color=PALETTE["emerald"])
            elif c_i == 3:
                style_run(p.add_run(val), size=7.8, bold=True, color=PALETTE["ink"])
            else:
                style_run(p.add_run(val), size=7.7, color=PALETTE["ink"])
    set_table_fixed_layout(src_tbl, src_widths)

    add_sub_heading(doc, "3.2. Quy trình mở rộng sạch (Pha 1 -> Pha 2 -> Pha 3) & Tập chuẩn GOLDEN_REAL")
    ds_tbl = doc.add_table(rows=1 + len(dataset["phase_progression"]), cols=6)
    ds_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(ds_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    ds_widths = [1.22, 1.00, 1.45, 1.00, 0.90, 1.40]
    style_table_header(
        ds_tbl.rows[0],
        ["Giai đoạn", "Tổng ảnh thật", "Train / Val / Test", "Tổng nhãn box", "Tỷ lệ VisDrone", "Nguồn & Chống rò rỉ"],
        center_cols={1, 2, 3, 4},
    )
    for idx, ph in enumerate(dataset["phase_progression"]):
        row = ds_tbl.rows[idx + 1]
        set_row_cant_split(row)
        is_latest = idx == len(dataset["phase_progression"]) - 1
        bg = PALETTE["blue_soft"] if is_latest else (PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"])
        sp_d = ph["splits"]
        vals = [
            ph["phase"],
            fmt_int(ph["total_images"]),
            f"{fmt_int(sp_d['train'])} / {fmt_int(sp_d['val'])} / {fmt_int(sp_d['test'])}",
            fmt_int(ph["total_boxes"]),
            f"{ph['visdrone_ratio_pct']:.2f}%",
            f"{ph['source_datasets_count']} nguồn · 0 rò rỉ",
        ]
        for c_i, (cell, val) in enumerate(zip(row.cells, vals, strict=True)):
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=70, bottom=70, left=70, right=70)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            if c_i in (1, 2, 3, 4):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            style_run(
                p.add_run(val),
                size=8.2,
                bold=is_latest or c_i in (0, 1),
                color=PALETTE["navy"] if is_latest else PALETTE["ink"],
            )
    set_table_fixed_layout(ds_tbl, ds_widths)

    cls_summary = "  |  ".join(
        f"{r['key']}: {fmt_int(r['boxes'])} ({r['share_pct']:.1f}%)" for r in vm["class_dist_rows"]
    )
    add_styled_paragraph(
        doc,
        (
            f"Phân bổ 80.406 boxes VN-6: {cls_summary}. "
            f"Kiểm định GOLDEN_REAL: {dataset['golden_tier_a_images']} ảnh thật "
            f"({fmt_int(dataset['golden_tier_a_annotations'])} nhãn · 5 điều kiện x 36 ảnh · "
            f"Cohen's Kappa {dataset['golden_tier_a_cohen_kappa']:.2f} · "
            f"{dataset['golden_train_val_hash_overlap']} trùng lặp train/val · "
            f"{fmt_int(dataset['distinct_groups']['total'])} nhóm tách biệt)."
        ),
        size=8.1,
        italic=True,
        color=PALETTE["slate"],
        space_before=4,
        space_after=6,
    )

    rg = dataset["reality_gap"]
    gap_bullets: list[tuple[str, str]] = []
    for i, s_text in enumerate(rg["strengths_vi"], start=1):
        gap_bullets.append((f"Điểm mạnh #{i}", s_text))
    for i, g_text in enumerate(rg["gaps_vs_real_vn_vi"], start=1):
        gap_bullets.append((f"Khoảng trống thực tế VN #{i}", g_text))
    gap_bullets.append(("Giải pháp đóng khoảng trống ở Pha 4", rg["mitigation_in_phase4_vi"]))

    add_callout_box(
        doc,
        "ĐÁNH GIÁ THẲNG THẮN: ĐIỂM MẠNH HIỆN TẠI VS KHOẢNG TRỐNG THỰC TẾ VIỆT NAM",
        gap_bullets,
        accent_hex=PALETTE["amber"],
        fill_hex=PALETTE["amber_soft"],
        border_hex=PALETTE["amber_border"],
    )

    # =========================================================================
    # SECTION 4: MILESTONES, 4-MODEL RESULTS & 4 PHASE 3 CHARTS
    # =========================================================================
    doc.add_page_break()
    add_section_heading(
        doc,
        "PHẦN 4",
        "TIẾN ĐỘ THỰC HIỆN (v1.0.0 -> v1.3.0) & KẾT QUẢ THỰC NGHIỆM (GOLDEN_REAL)",
        "Lộ trình bàn giao từ đầu dự án và kết quả đối chuẩn 4 mô hình trên 180 ảnh GOLDEN_REAL.",
    )

    add_sub_heading(doc, "4.1. Lộ trình cột mốc phát hành (v1.0.0 -> v1.3.0 -> Pha 4)")
    ms_tbl = doc.add_table(rows=1 + len(vm["milestone_rows"]), cols=5)
    ms_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(ms_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    ms_widths = [1.18, 0.96, 2.45, 1.48, 0.90]
    style_table_header(
        ms_tbl.rows[0],
        ["Giai đoạn", "Ngày / Commit", "Hạng mục bàn giao chính", "Kết quả định lượng", "Trạng thái"],
        center_cols={4},
    )
    for idx, row_data in enumerate(vm["milestone_rows"]):
        row = ms_tbl.rows[idx + 1]
        set_row_cant_split(row)
        is_done = row_data["is_done"] == "1"
        bg = PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"]
        if not is_done:
            bg = PALETTE["blue_soft"]
        vals = [
            row_data["stage"],
            row_data["date_commit"],
            row_data["deliverable"],
            row_data["metric"],
            row_data["status_label"],
        ]
        for c_i, (cell, val) in enumerate(zip(row.cells, vals, strict=True)):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=75, bottom=75, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.13
            if c_i == 4:
                set_cell_shading(cell, PALETTE["emerald_soft"] if is_done else PALETTE["blue_soft"])
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(
                    p.add_run(val),
                    size=7.8,
                    bold=True,
                    color=PALETTE["emerald"] if is_done else PALETTE["blue"],
                )
            else:
                set_cell_shading(cell, bg)
                if c_i == 0:
                    style_run(p.add_run(val), size=8.4, bold=True, color=PALETTE["navy"])
                elif c_i == 1:
                    style_run(p.add_run(val), size=7.9, color=PALETTE["slate"])
                elif c_i == 3:
                    style_run(p.add_run(val), size=8.1, bold=True, color=PALETTE["ink"])
                else:
                    style_run(p.add_run(val), size=8.2, color=PALETTE["ink"])
    set_table_fixed_layout(ms_tbl, ms_widths)

    add_sub_heading(doc, "4.2. Bảng đối chuẩn 4 mô hình trên GOLDEN_REAL (Pha 2 -> Pha 3)")
    bm_tbl = doc.add_table(rows=1 + len(vm["benchmark_rows"]), cols=7)
    bm_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(bm_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    bm_widths = [1.05, 1.35, 0.68, 0.88, 1.30, 0.86, 0.85]
    style_table_header(
        bm_tbl.rows[0],
        [
            "Mô hình",
            "mAP@50\n(P2 -> P3 / Delta)",
            "mAP\n50:95",
            "Val F1 /\nMacro-F1",
            "AP@50: Xe tải /\nXe máy / Cont.",
            "CPU\nOpenVINO",
            "Bản quyền &\nScore",
        ],
        center_cols={1, 2, 3, 4, 5, 6},
    )
    for idx, row_data in enumerate(vm["benchmark_rows"]):
        row = bm_tbl.rows[idx + 1]
        set_row_cant_split(row)
        bg = PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"]
        for c_i, cell in enumerate(row.cells):
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=75, bottom=75, left=60, right=60)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            if c_i == 0:
                style_run(p.add_run(row_data["name"]), size=8.4, bold=True, color=PALETTE["navy"])
                p2 = cell.add_paragraph()
                p2.paragraph_format.space_after = Pt(0)
                style_run(
                    p2.add_run(f"{row_data['onnx_mb']} · GPU {row_data['gpu_fps']}"),
                    size=7.2,
                    color=PALETTE["slate"],
                )
            elif c_i == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(p.add_run(row_data["map50_transition"]), size=8.0, bold=True, color=PALETTE["ink"])
                p2 = cell.add_paragraph()
                p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p2.paragraph_format.space_after = Pt(0)
                style_run(p2.add_run(row_data["map50_delta"]), size=7.6, bold=True, color=PALETTE["emerald"])
            elif c_i == 2:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(p.add_run(row_data["map50_95"]), size=8.1, bold=True, color=PALETTE["ink"])
            elif c_i == 3:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(p.add_run(row_data["val_f1_pair"]), size=8.0, color=PALETTE["ink"])
            elif c_i == 4:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(p.add_run(row_data["class_ap_triple"]), size=7.8, color=PALETTE["ink"])
            elif c_i == 5:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(p.add_run(row_data["cpu_fps"]), size=8.1, bold=True, color=PALETTE["navy"])
            elif c_i == 6:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                lic_bg = PALETTE["emerald_soft"] if row_data["commercial_safe"] else PALETTE["amber_soft"]
                lic_fg = PALETTE["emerald"] if row_data["commercial_safe"] else PALETTE["amber"]
                set_cell_shading(cell, lic_bg)
                style_run(p.add_run(row_data["license"]), size=7.7, bold=True, color=lic_fg)
                p2 = cell.add_paragraph()
                p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p2.paragraph_format.space_after = Pt(0)
                style_run(p2.add_run(f"{row_data['score']}/100"), size=7.4, bold=True, color=PALETTE["ink"])
    set_table_fixed_layout(bm_tbl, bm_widths)

    add_sub_heading(doc, "4.3. Độ ổn định F1 theo 5 điều kiện thời tiết trên GOLDEN_REAL")
    st_f1_tbl = doc.add_table(rows=1 + len(vm["stratum_rows"]), cols=6)
    st_f1_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(st_f1_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    st_f1_widths = [2.17, 1.00, 0.95, 0.95, 0.95, 0.95]
    style_table_header(
        st_f1_tbl.rows[0],
        ["Điều kiện môi trường", "Tổng ảnh / Golden", "RT-DETRv2", "RF-DETR", "D-FINE", "YOLO26"],
        center_cols={1, 2, 3, 4, 5},
    )
    for idx, sr in enumerate(vm["stratum_rows"]):
        row = st_f1_tbl.rows[idx + 1]
        set_row_cant_split(row)
        bg = PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"]
        vals = [
            sr["label_vi"],
            f"{fmt_int(sr['image_count'])} / {sr['golden_count']}",
            f"{sr['rt_detr_v2']:.3f}",
            f"{sr['rf_detr']:.3f}",
            f"{sr['d_fine']:.3f}",
            f"{sr['yolo26']:.3f}",
        ]
        for c_i, (cell, val) in enumerate(zip(row.cells, vals, strict=True)):
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=65, right=65)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            if c_i > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            style_run(
                p.add_run(val),
                size=8.1,
                bold=(c_i == 0 or c_i == 3),
                color=PALETTE["navy"] if c_i == 0 else PALETTE["ink"],
            )
    set_table_fixed_layout(st_f1_tbl, st_f1_widths)

    add_styled_paragraph(doc, "", size=4, space_after=5)
    add_callout_box(
        doc,
        "KHUYẾN NGHỊ TRIỂN KHAI THƯƠNG MẠI ($0 PHÍ BẢN QUYỀN - APACHE-2.0)",
        [
            (
                f"Trạm có GPU - Khuyến nghị Production #1 ({rf['display_name']})",
                f"Đạt {rf['scorecard']['total_score']:.2f}/100 điểm tổng hợp, {fmt_pct(rf['golden_map50'])} mAP@50, {rf['gpu_fps']:.2f} FPS GPU, ổn định cao trong cảnh đêm/mưa.",
            ),
            (
                f"Ưu tiên độ chính xác tối đa ({rt['display_name']})",
                f"Dẫn đầu độ chính xác {fmt_pct(rt['golden_map50'])} mAP@50, Val F1 {rt['val_f1']:.3f} và container_trailer {fmt_pct(rt['per_class_ap50']['container_trailer'])}, hoàn toàn miễn phí thương mại.",
            ),
            (
                f"Trạm CPU biên không GPU rời ({df['display_name']})",
                f"Đạt {df['cpu_openvino_fps']:.2f} FPS trên CPU OpenVINO với dung lượng chỉ {df['onnx_mb']:.2f} MB ONNX ({df['params_m']:.2f}M tham số), tối ưu chi phí phần cứng Pha 4.",
            ),
            (
                f"Mốc tốc độ tham chiếu ({yo['display_name']} - AGPL-3.0)",
                f"Nhanh nhất ({yo['cpu_openvino_fps']:.2f} FPS CPU / {yo['gpu_fps']:.2f} FPS GPU, {yo['scorecard']['total_score']:.2f}/100) nhưng cần mua License Ultralytics nếu thương mại hóa đóng nguồn.",
            ),
        ],
        accent_hex=PALETTE["emerald"],
        fill_hex=PALETTE["emerald_soft"],
        border_hex=PALETTE["emerald_border"],
    )

    # 4 EMBEDDED PHASE 3 CHARTS (2 CHARTS PER PAGE)
    for page_offset in (0, 2):
        doc.add_page_break()
        part_num = "1/2" if page_offset == 0 else "2/2"
        sub_txt = (
            "Toàn bộ biểu đồ sinh mới trực tiếp từ kết quả benchmark v1.3.0 ngày 12/12/2026."
            if page_offset == 0
            else "Bảng điểm quyết định thương mại (thang 100) và dashboard hiệu năng phần cứng CPU/GPU cho Pha 4."
        )
        add_section_heading(
            doc,
            "4.4",
            f"BIỂU ĐỒ PHÂN TÍCH THỰC NGHIỆM PHASE 3 (PHẦN {part_num})",
            sub_txt,
        )

        for chart in vm["charts"][page_offset : page_offset + 2]:
            add_styled_paragraph(
                doc,
                chart["caption"],
                size=9.1,
                bold=True,
                color=PALETTE["navy"],
                space_before=5,
                space_after=3,
                keep_with_next=True,
            )
            img_p = doc.add_paragraph()
            img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            img_p.paragraph_format.space_before = Pt(0)
            img_p.paragraph_format.space_after = Pt(3)
            img_p.paragraph_format.keep_with_next = True
            img_p.add_run().add_picture(str(chart["abs_path"]), width=Inches(6.2))

            tk_tbl = doc.add_table(rows=1, cols=1)
            tk_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_fixed_layout(tk_tbl, [6.60])
            set_row_cant_split(tk_tbl.rows[0])
            tcell = tk_tbl.cell(0, 0)
            set_cell_shading(tcell, PALETTE["surface"])
            set_cell_margins(tcell, top=55, bottom=55, left=105, right=105)
            set_cell_borders(
                tcell,
                top=("single", "4", PALETTE["border_strong"]),
                bottom=("single", "4", PALETTE["border_strong"]),
                right=("single", "4", PALETTE["border_strong"]),
                left=("single", "16", PALETTE["blue"]),
            )
            tp = tcell.paragraphs[0]
            tp.paragraph_format.space_after = Pt(0)
            tp.paragraph_format.line_spacing = 1.12
            style_run(tp.add_run("Nhận định nhanh: "), size=8.3, bold=True, color=PALETTE["blue"])
            style_run(tp.add_run(chart["takeaway"]), size=8.3, color=PALETTE["ink"])
            add_styled_paragraph(doc, "", size=3, space_after=4)

    # =========================================================================
    # SECTION 5: SOFTWARE VERIFICATION, 7-LAYER SECURITY & LOAD TEST
    # =========================================================================
    doc.add_page_break()
    add_section_heading(
        doc,
        "PHẦN 5",
        "KIỂM CHỨNG HỆ THỐNG, BẢO MẬT 7 LỚP & CHỊU TẢI",
        "Các phân hệ kỹ thuật đã hoàn thiện, vượt qua kiểm toán bảo mật và bài kiểm tải 12 luồng đồng thời.",
    )

    arch_tbl = doc.add_table(rows=1 + len(vm["arch_rows"]), cols=3)
    arch_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(arch_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    arch_widths = [1.55, 3.22, 2.20]
    style_table_header(
        arch_tbl.rows[0],
        ["Phân hệ kỹ thuật", "Kiến trúc & Tính năng đã triển khai", "Minh chứng kiểm định"],
    )
    for idx, row_data in enumerate(vm["arch_rows"]):
        row = arch_tbl.rows[idx + 1]
        set_row_cant_split(row)
        bg = PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"]
        for c_i, key in enumerate(("module", "details", "proof")):
            cell = row.cells[c_i]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=85, bottom=85, left=90, right=90)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            if c_i == 0:
                style_run(p.add_run(row_data[key]), size=8.6, bold=True, color=PALETTE["navy"])
            elif c_i == 2:
                style_run(p.add_run(row_data[key]), size=8.3, bold=True, color=PALETTE["emerald"])
            else:
                style_run(p.add_run(row_data[key]), size=8.4, color=PALETTE["ink"])
    set_table_fixed_layout(arch_tbl, arch_widths)

    add_styled_paragraph(doc, "", size=4, space_after=6)
    add_callout_box(
        doc,
        "KẾT QUẢ KIỂM ĐỊNH CHẤT LƯỢNG & CHỊU TẢI (QA & SECURITY GATE)",
        [
            (
                "Kiểm thử tự động & chuẩn mã nguồn",
                f"{qa['pytest_passed']}/{total_tests} bài test Pytest đạt chuẩn, {qa['ruff_errors']} lỗi Ruff, frontend dist build PASS ({qa['frontend_dist_built_at']}).",
            ),
            (
                "Kiểm toán bảo mật đa tầng",
                f"Quét {qa['pip_audit_packages_scanned']} gói Python ({qa['pip_audit_vulnerabilities']} CVE) & toàn bộ gói NPM ({qa['npm_audit_vulnerabilities']} CVE), {qa['secrets']} khóa bí mật rò rỉ, {qa['sinks']} sink nguy hiểm.",
            ),
            (
                "Chịu tải đa luồng SQLite WAL",
                (
                    f"{load_test['writer_threads']} luồng ghi + {load_test['reader_threads']} luồng đọc đồng thời: "
                    f"ghi {load_test['total_events_written']} sự kiện, chặn {load_test['duplicate_attempts_ignored']} trùng lặp, "
                    f"P50 {load_test['p50_ms']:.2f} ms, P95 {load_test['p95_ms']:.2f} ms, {load_test['error_count']} lỗi."
                ),
            ),
        ],
        accent_hex=PALETTE["navy"],
        fill_hex=PALETTE["surface"],
        border_hex=PALETTE["border_strong"],
    )

    # =========================================================================
    # SECTION 6: PHASE 4 PROPOSAL, 2 DECISIONS FOR CHÚ & QUICK LINKS
    # =========================================================================
    doc.add_page_break()
    add_section_heading(
        doc,
        "PHẦN 6",
        "ĐỀ XUẤT PHA 4 (CAMERA GIÁM SÁT REALTIME), 2 ĐIỂM XIN Ý KIẾN & LIÊN KẾT",
        "Phạm vi kỹ thuật dự kiến cho giai đoạn kết nối camera giám sát thực tế và 2 quyết định xin ý kiến Chú.",
    )

    add_sub_heading(doc, "6.1. Phạm vi triển khai Pha 4 (Camera Giám Sát Thời Gian Thực)")
    p4_tbl = doc.add_table(rows=1 + len(vm["phase4_rows"]), cols=3)
    p4_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(p4_tbl, color=PALETTE["border_strong"], sz="4", inside_v=False)
    p4_widths = [1.85, 4.17, 0.95]
    style_table_header(
        p4_tbl.rows[0],
        ["Hạng mục Pha 4", "Nội dung kỹ thuật dự kiến", "Mức ưu tiên"],
        center_cols={2},
    )
    for idx, row_data in enumerate(vm["phase4_rows"]):
        row = p4_tbl.rows[idx + 1]
        set_row_cant_split(row)
        bg = PALETTE["white"] if idx % 2 == 0 else PALETTE["surface"]
        for c_i, key in enumerate(("item", "scope", "priority")):
            cell = row.cells[c_i]
            set_cell_margins(cell, top=80, bottom=80, left=85, right=85)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            if c_i == 2:
                set_cell_shading(cell, PALETTE["blue_soft"])
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                style_run(p.add_run(row_data[key]), size=8.1, bold=True, color=PALETTE["blue"])
            else:
                set_cell_shading(cell, bg)
                style_run(
                    p.add_run(row_data[key]),
                    size=8.5,
                    bold=(c_i == 0),
                    color=PALETTE["navy"] if c_i == 0 else PALETTE["ink"],
                )
    set_table_fixed_layout(p4_tbl, p4_widths)

    add_sub_heading(doc, "6.2. Hai điểm cần Chú chốt để khởi chạy Pha 4")
    dec_tbl = doc.add_table(rows=1, cols=2)
    dec_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borderless(dec_tbl)
    set_table_cell_spacing(dec_tbl, 100)
    set_table_fixed_layout(dec_tbl, [3.38, 3.38])
    set_row_cant_split(dec_tbl.rows[0])

    decisions = [
        (
            "QUYẾT ĐỊNH 1 · NGUỒN CAMERA & DỮ LIỆU BẢN ĐỊA",
            PALETTE["blue"],
            PALETTE["blue_soft"],
            PALETTE["blue_border"],
            "Chú chọn trước 01 luồng camera RTSP thực tế tại trạm để nhóm đấu nối auto-reconnect, đo ổn định 24h và trích 500-2.000 frame bản địa fine-tune khép khoảng trống xe 2 bánh.",
        ),
        (
            "QUYẾT ĐỊNH 2 · KÊNH CẢNH BÁO & PHẦN CỨNG",
            PALETTE["amber"],
            PALETTE["amber_soft"],
            PALETTE["amber_border"],
            f"Chú chốt kênh cảnh báo ưu tiên (Telegram Bot hay Webhook nội bộ) và cấu hình máy trạm: GPU rời dùng {rf['display_name']}/{rt['display_name']} hay CPU biên dùng {df['display_name']} ({df['cpu_openvino_fps']:.2f} FPS OpenVINO).",
        ),
    ]
    for idx, (title, accent, fill, bdr, body) in enumerate(decisions):
        cell = dec_tbl.cell(0, idx)
        set_cell_shading(cell, fill)
        set_cell_margins(cell, top=105, bottom=105, left=125, right=115)
        set_cell_borders(
            cell,
            top=("single", "18", accent),
            bottom=("single", "4", bdr),
            left=("single", "4", bdr),
            right=("single", "4", bdr),
        )
        p0 = cell.paragraphs[0]
        p0.paragraph_format.space_after = Pt(4)
        style_run(p0.add_run(title), size=8.5, bold=True, color=accent)
        p1 = cell.add_paragraph()
        p1.paragraph_format.space_after = Pt(0)
        p1.paragraph_format.line_spacing = 1.18
        style_run(p1.add_run(body), size=8.5, color=PALETTE["ink"])

    add_sub_heading(doc, "6.3. Liên kết tra cứu nhanh (Mã nguồn, Tài liệu & Bảng số liệu)")
    link_tbl = doc.add_table(rows=1, cols=1)
    link_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(link_tbl, [6.97])
    set_row_cant_split(link_tbl.rows[0])
    lcell = link_tbl.cell(0, 0)
    set_cell_shading(lcell, PALETTE["surface"])
    set_cell_margins(lcell, top=105, bottom=105, left=145, right=135)
    set_cell_borders(
        lcell,
        top=("single", "4", PALETTE["border_strong"]),
        bottom=("single", "4", PALETTE["border_strong"]),
        left=("single", "18", PALETTE["navy"]),
        right=("single", "4", PALETTE["border_strong"]),
    )

    link_items: list[tuple[str, str, str | None]] = [
        ("Kho mã nguồn GitHub: ", project["github_url"], project["github_url"]),
        ("Trang quản lý Notion: ", project["notion_url"], project["notion_url"]),
        ("Tài nguyên huấn luyện Kaggle: ", f"{project['kaggle_assets']['summary']} (GPU T4 x2)", None),
        ("Báo cáo Excel 7-sheet chi tiết: ", vm["excel_rel"], None),
        ("Bản báo cáo nhanh Markdown: ", vm["md_rel"], None),
    ]
    for i, (lbl, text, url) in enumerate(link_items):
        p = lcell.paragraphs[0] if i == 0 else lcell.add_paragraph()
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(2.5 if i < len(link_items) - 1 else 0)
        style_run(p.add_run("▸ "), size=8.7, bold=True, color=PALETTE["blue"])
        style_run(p.add_run(lbl), size=8.7, bold=True, color=PALETTE["ink"])
        if url:
            add_hyperlink(p, url, text, color=PALETTE["blue"], size=8.7)
        else:
            style_run(p.add_run(text), size=8.7, color=PALETTE["slate"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


# ---------------------------------------------------------------------------
# Self-Contained Luminous Quantix + Aurion 3D HTML Builder (Zero CDN)
# ---------------------------------------------------------------------------

SHOWCASE_BUNDLE_PATH = (
    ROOT_DIR / "reports" / "web_builder" / "dist" / "showcase.bundle.js"
)
BRICOLAGE_DIR = (
    ROOT_DIR
    / "reports"
    / "web_builder"
    / "node_modules"
    / "@fontsource"
    / "bricolage-grotesque"
    / "files"
)
JAKARTA_DIR = (
    ROOT_DIR
    / "reports"
    / "web_builder"
    / "node_modules"
    / "@fontsource"
    / "plus-jakarta-sans"
    / "files"
)
JETBRAINS_MONO_DIR = (
    ROOT_DIR
    / "frontend"
    / "node_modules"
    / "@fontsource-variable"
    / "jetbrains-mono"
    / "files"
)

UNICODE_RANGE_VIETNAMESE = (
    "U+0102-0103, U+0110-0111, U+0128-0129, U+0168-0169, U+01A0-01A1, "
    "U+01AF-01B0, U+0300-0301, U+0303-0304, U+0308-0309, U+0323, U+0329, "
    "U+1EA0-1EF9, U+20AB"
)
UNICODE_RANGE_LATIN = (
    "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, "
    "U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, "
    "U+2212, U+2215, U+FEFF, U+FFFD"
)


def encode_image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_embedded_font_css() -> str:
    """Embed Bricolage Grotesque, Plus Jakarta Sans & JetBrains Mono WOFF2."""
    rules: list[str] = []

    def add_woff2_face(
        family: str,
        weight: str,
        path: Path,
        unicode_range: str,
    ) -> None:
        if not path.is_file():
            return
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        rules.append(
            "@font-face {\n"
            f'  font-family: "{family}";\n'
            "  font-style: normal;\n"
            "  font-display: swap;\n"
            f"  font-weight: {weight};\n"
            f'  src: url("data:font/woff2;base64,{b64}") format("woff2");\n'
            f"  unicode-range: {unicode_range};\n"
            "}"
        )

    for weight in ("600", "700", "800"):
        add_woff2_face(
            "Bricolage Grotesque",
            weight,
            BRICOLAGE_DIR / f"bricolage-grotesque-vietnamese-{weight}-normal.woff2",
            UNICODE_RANGE_VIETNAMESE,
        )
        add_woff2_face(
            "Bricolage Grotesque",
            weight,
            BRICOLAGE_DIR / f"bricolage-grotesque-latin-{weight}-normal.woff2",
            UNICODE_RANGE_LATIN,
        )

    for weight in ("400", "500", "600", "700"):
        add_woff2_face(
            "Plus Jakarta Sans",
            weight,
            JAKARTA_DIR / f"plus-jakarta-sans-vietnamese-{weight}-normal.woff2",
            UNICODE_RANGE_VIETNAMESE,
        )
        add_woff2_face(
            "Plus Jakarta Sans",
            weight,
            JAKARTA_DIR / f"plus-jakarta-sans-latin-{weight}-normal.woff2",
            UNICODE_RANGE_LATIN,
        )

    add_woff2_face(
        "JetBrains Mono",
        "400 700",
        JETBRAINS_MONO_DIR / "jetbrains-mono-vietnamese-wght-normal.woff2",
        UNICODE_RANGE_VIETNAMESE,
    )
    add_woff2_face(
        "JetBrains Mono",
        "400 700",
        JETBRAINS_MONO_DIR / "jetbrains-mono-latin-wght-normal.woff2",
        UNICODE_RANGE_LATIN,
    )
    return "\n".join(rules)


def load_showcase_bundle(path: Path = SHOWCASE_BUNDLE_PATH) -> str:
    """Load offline Three.js + GSAP + Lenis + Chart.js bundle safely."""
    if not path.is_file():
        raise FileNotFoundError(f"Showcase bundle not found: {path}")
    code = path.read_text(encoding="utf-8")
    return no_emdash(code).replace("</script>", "<\\/script>")


def safe_json_for_script(obj: Any) -> str:
    return json.dumps(sanitize_obj(obj), ensure_ascii=False).replace("</", "<\\/")


def fmt_vi_num(value: float, decimals: int = 2) -> str:
    """Format a floating-point number using Vietnamese decimal comma."""
    return f"{value:.{decimals}f}".replace(".", ",")


def fmt_vi_pct(ratio: float, decimals: int = 2) -> str:
    return f"{fmt_vi_num(ratio * 100.0, decimals)}%"


def _license_badge_html(lic: str) -> str:
    up = lic.upper()
    if "AGPL" in up:
        cls = "badge badge-amber"
        label = f"{lic} (Nội bộ)"
    elif any(k in up for k in ("APACHE", "MIT", "BSD")):
        cls = "badge badge-emerald"
        label = f"{lic} (Thương mại $0)"
    else:
        cls = "badge badge-slate"
        label = lic
    return f'<span class="{cls}">{html.escape(label)}</span>'


def _node_pill_html(label: str, extra_cls: str = "") -> str:
    cls_attr = f" {extra_cls}" if extra_cls else ""
    return (
        f'<div class="node-badge-wrap{cls_attr}">'
        '<span class="node-wing is-left" aria-hidden="true">'
        '<span class="node-dot"></span><span class="node-line"></span>'
        "</span>"
        f'<span class="node-pill"><span class="node-pill-dot" aria-hidden="true"></span>'
        f"{html.escape(label)}</span>"
        '<span class="node-wing is-right" aria-hidden="true">'
        '<span class="node-line"></span><span class="node-dot"></span>'
        "</span>"
        "</div>"
    )


def _appendix_chart_copy(index: int, filename: str, vm: dict[str, Any]) -> tuple[str, str]:
    """Return clean plain-Vietnamese caption & takeaway for each embedded PNG chart."""
    rt = vm["models"]["rt_detr_v2"]
    rf = vm["models"]["rf_detr"]
    df = vm["models"]["d_fine"]
    yo = vm["models"]["yolo26"]
    mapping = {
        "step6_01_pareto_map_vs_fps.png": (
            f"Biểu đồ gốc {index}: So sánh độ chính xác và tốc độ xử lý của 4 mô hình AI",
            (
                f"RT-DETRv2 dẫn đầu độ chính xác ({fmt_vi_pct(rt['golden_map50'])}); "
                f"D-FINE đạt {fmt_vi_num(df['cpu_openvino_fps'])} FPS trên CPU không cần card đồ họa; "
                f"YOLO26 đạt {fmt_vi_num(yo['cpu_openvino_fps'])} FPS làm mốc tham chiếu tốc độ."
            ),
        ),
        "step6_03_per_class_ap_and_confusion.png": (
            f"Biểu đồ gốc {index}: Độ chính xác chi tiết từng loại xe & ma trận nhận diện",
            (
                f"Đầu kéo container đạt {fmt_vi_pct(rt['per_class_ap50']['container_trailer'], 1)}, "
                f"xe buýt đạt {fmt_vi_pct(rt['per_class_ap50']['bus'], 1)}, "
                f"ô tô đạt {fmt_vi_pct(rt['per_class_ap50']['car'], 1)}; "
                "xe máy và xe đạp sẽ được nâng mạnh khi tinh chỉnh bằng ảnh camera trạm ở Pha 4."
            ),
        ),
        "step6_06_commercial_decision_scorecard.png": (
            f"Biểu đồ gốc {index}: Bảng điểm tổng hợp chọn mô hình triển khai thương mại",
            (
                f"RF-DETR ({fmt_vi_num(rf['scorecard']['total_score'])}/100), "
                f"D-FINE ({fmt_vi_num(df['scorecard']['total_score'])}/100) và "
                f"RT-DETRv2 ({fmt_vi_num(rt['scorecard']['total_score'])}/100) "
                "đều dùng giấy phép Apache-2.0 miễn phí bản quyền thương mại."
            ),
        ),
        "step6_05_cpu_gpu_latency_breakdown.png": (
            f"Biểu đồ gốc {index}: Phân tích tốc độ thực tế trên GPU, CPU và dung lượng mô hình",
            (
                f"Tối ưu OpenVINO giúp tăng tốc CPU lên tới 2 lần (D-FINE đạt "
                f"{fmt_vi_num(df['cpu_openvino_fps'])} FPS với dung lượng chỉ "
                f"{fmt_vi_num(df['onnx_mb'])} MB), phù hợp triển khai máy trạm phổ thông."
            ),
        ),
    }
    return mapping.get(
        filename,
        (
            f"Biểu đồ gốc {index}: Phân tích kỹ thuật chi tiết",
            "Số liệu đo đạc trực tiếp ở Giai đoạn 3.",
        ),
    )


def build_html(vm: dict[str, Any], output_path: Path = HTML_OUTPUT) -> Path:
    esc = html.escape
    project = vm["project"]
    dataset = vm["dataset"]
    summary = vm["summary"]
    qa = vm["qa"]
    load_test = vm["load_test"]

    rt = vm["models"]["rt_detr_v2"]
    rf = vm["models"]["rf_detr"]
    df = vm["models"]["d_fine"]
    yo = vm["models"]["yolo26"]

    total_images = dataset["total_images"]
    total_boxes = dataset["total_boxes"]
    visdrone_pct = dataset["visdrone_ratio_pct"]
    street_cctv_pct = 100.0 - visdrone_pct
    rain_pct = (dataset["stratum_image_counts"]["rain_reflection"] / max(total_images, 1)) * 100.0
    day_pct = (dataset["stratum_image_counts"]["day_clear"] / max(total_images, 1)) * 100.0

    total_tests = qa["pytest_passed"] + qa["pytest_failed"]
    total_vulns = qa["pip_audit_vulnerabilities"] + qa["npm_audit_vulnerabilities"]
    onnx_ready = sum(1 for m in vm["models"].values() if m.get("onnx_path"))
    total_models = len(vm["models"])
    load_threads = load_test["writer_threads"] + load_test["reader_threads"]

    phase_prog = dataset["phase_progression"]
    p1_imgs = phase_prog[0]["total_images"]
    p2_imgs = phase_prog[1]["total_images"]
    p3_imgs = phase_prog[2]["total_images"]

    mean_gain_pct = summary["delta_phase2_to_phase3_mean_map50_rel_pct"]
    rt_gain_pct = rt["delta_phase2_to_phase3"]["golden_map50_rel_pct"]
    yo_gain_pct = yo["delta_phase2_to_phase3"]["golden_map50_rel_pct"]
    rt_container_pct = rt["per_class_ap50"]["container_trailer"] * 100.0
    rt_moto_pct = rt["per_class_ap50"]["motorbike"] * 100.0
    df_moto_pct = df["per_class_ap50"]["motorbike"] * 100.0
    df_container_pct = df["per_class_ap50"]["container_trailer"] * 100.0

    best_high_speed_f1 = max(m["per_stratum_f1"]["high_speed"] for m in vm["models"].values()) * 100.0
    best_night_f1 = max(m["per_stratum_f1"]["night_glare"] for m in vm["models"].values()) * 100.0
    best_rain_f1 = max(m["per_stratum_f1"]["rain_reflection"] for m in vm["models"].values()) * 100.0

    font_css = build_embedded_font_css()
    showcase_bundle_js = load_showcase_bundle()

    # Lean numeric-only payload for window.VNTraffic3D.mountAnalyticsCharts(facts)
    charts_facts_payload = {
        "dataset": {
            "total_images": total_images,
            "source_image_counts": dataset["source_image_counts"],
            "per_split_class_boxes": dataset["per_split_class_boxes"],
            "stratum_image_counts": dataset["stratum_image_counts"],
            "golden_tier_a_strata": dataset["golden_tier_a_strata"],
            "phase_progression": [
                {"phase": "Giai đoạn 1 (v1.1)", "total_images": p1_imgs},
                {"phase": "Giai đoạn 2 (v1.2)", "total_images": p2_imgs},
                {"phase": "Giai đoạn 3 (v1.3)", "total_images": p3_imgs},
            ],
        },
        "models": [
            {
                "model_key": m["model_key"],
                "display_name": m["display_name"],
                "golden_map50": m["golden_map50"],
                "phase1_baseline": {"golden_map50": m["phase1_baseline"]["golden_map50"]},
                "phase2_baseline": {"golden_map50": m["phase2_baseline"]["golden_map50"]},
                "per_class_ap50": m["per_class_ap50"],
                "per_stratum_f1": m["per_stratum_f1"],
            }
            for m in (rt, rf, yo, df)
        ],
    }

    plain_role_map = {
        "rt_detr_v2": (
            f"Đạt độ chính xác cao nhất ({fmt_vi_pct(rt['golden_map50'])}, nhận diện đầu kéo container "
            f"{fmt_vi_num(rt_container_pct, 1)}%), miễn phí bản quyền thương mại Apache-2.0 cho trạm có GPU."
        ),
        "rf_detr": (
            f"Cân bằng tốt nhất cho máy chủ GPU ({fmt_vi_pct(rf['golden_map50'])}, tốc độ "
            f"{fmt_vi_num(rf['gpu_fps'])} FPS), giữ phong độ cao vào ban đêm và trời mưa, miễn phí bản quyền."
        ),
        "d_fine": (
            f"Lựa chọn thương mại tối ưu cho máy tính CPU không cần card đồ họa: chạy mượt "
            f"{fmt_vi_num(df['cpu_openvino_fps'])} FPS, dung lượng siêu nhẹ {fmt_vi_num(df['onnx_mb'])} MB."
        ),
        "yolo26": (
            f"Đạt tốc độ cao nhất ({fmt_vi_num(yo['cpu_openvino_fps'])} FPS CPU / "
            f"{fmt_vi_num(yo['gpu_fps'])} FPS GPU), phù hợp thử nghiệm nội bộ (cần mua bản quyền nếu thương mại hóa)."
        ),
    }
    plain_tier_map = {
        "rt_detr_v2": "Độ chính xác cao nhất · Trạm có GPU",
        "rf_detr": "Cân bằng tốc độ & chính xác · Trạm GPU",
        "d_fine": "Khuyến nghị máy tính CPU · Miễn phí bản quyền",
        "yolo26": "Nhanh nhất thử nghiệm nội bộ · AGPL-3.0",
    }

    pareto_models_payload = []
    for key in ("rt_detr_v2", "rf_detr", "d_fine", "yolo26"):
        m = vm["models"][key]
        ap = m["per_class_ap50"]
        pareto_models_payload.append(
            {
                "model_key": key,
                "display_name": m["display_name"],
                "family": m["family"],
                "license": m["license"],
                "commercial_safe": m["commercial_safe"],
                "map50": round(m["golden_map50"] * 100, 2),
                "cpu_openvino_fps": m["cpu_openvino_fps"],
                "gpu_fps": m["gpu_fps"],
                "onnx_size_mb": m["onnx_mb"],
                "params_m": m["params_m"],
                "score": m["scorecard"]["total_score"],
                "tier": plain_tier_map[key],
                "delta_rel_pct": m["delta_phase2_to_phase3"]["golden_map50_rel_pct"],
                "container_ap50": round(ap["container_trailer"] * 100, 1),
                "plain_summary": plain_role_map[key],
            }
        )

    # Marquee items (Quantix edge-faded strip)
    marquee_items = [
        ("RT-DETRv2", "accent-sky"),
        ("RF-DETR", "accent-indigo"),
        ("D-FINE", "accent-emerald"),
        ("YOLO26", "accent-amber"),
        ("OpenVINO CPU", "accent-sky"),
        ("ByteTrack", "accent-indigo"),
        ("2 Cổng Ảo", "accent-emerald"),
        ("Ô tô", "accent-sky"),
        ("Xe máy", "accent-sky"),
        ("Xe buýt", "accent-indigo"),
        ("Xe tải", "accent-amber"),
        ("Container 16m", "accent-emerald"),
        ("Xe đạp", "accent-sky"),
    ]
    marquee_unit_html = "".join(
        f'<span class="marquee-chip"><span class="marquee-dot {tone}" aria-hidden="true"></span>{esc(label)}</span>'
        for label, tone in marquee_items
    )

    # Bento Card 4: 24 Symmetric Rounded Spectrum Wave Bars (12 Left + 12 Right)
    wave_left_heights = [20, 32, 48, 36, 64, 84, 54, 94, 72, 102, 66, 86]
    wave_right_heights = list(reversed(wave_left_heights))
    wave_bars_left_html = "".join(
        f'<span class="wave-bar" data-anchor="center" style="height: {h}px;"></span>'
        for h in wave_left_heights
    )
    wave_bars_right_html = "".join(
        f'<span class="wave-bar" data-anchor="center" style="height: {h}px;"></span>'
        for h in wave_right_heights
    )

    # Bento Card 5: Quantix 5-Column Interactive Luminous Bar Showcase (35% -> 56% visual floor)
    p2_mean_pct = summary["phase2_mean_golden_map50"] * 100.0
    quantix_bars = [
        ("Mốc ·", "Pha 2 TB", p2_mean_pct, False),
        ("#4 ·", "D-FINE", df["golden_map50"] * 100.0, False),
        ("#3 ·", "YOLO26", yo["golden_map50"] * 100.0, False),
        ("#2 ·", "RF-DETR", rf["golden_map50"] * 100.0, False),
        ("#1 ·", "RT-DETRv2", rt["golden_map50"] * 100.0, True),
    ]
    quantix_bars_html_parts: list[str] = []
    for rank_lbl, label, pct_val, is_active in quantix_bars:
        bar_h_pct = max(24.0, min(90.0, ((pct_val - 34.2) / 21.1) * 100.0))
        active_cls = " is-active" if is_active else ""
        pressed = "true" if is_active else "false"
        score_txt = f"{fmt_vi_num(pct_val, 2)}%"
        short_score = f"{fmt_vi_num(pct_val, 1)}%"
        quantix_bars_html_parts.append(
            f"""
            <div class="quantix-bar-col{active_cls}" tabindex="0" role="button" aria-pressed="{pressed}" data-model="{esc(label)}" data-label="{esc(label)}">
              <div class="quantix-bar-slot" style="--bar-h: {bar_h_pct:.1f}%;">
                <div class="quantix-bar-tip" aria-hidden="true">
                  <span class="qtip-val">{score_txt}</span>
                  <span class="qtip-sub">{esc(rank_lbl)} {esc(label)}</span>
                </div>
                <span class="quantix-bar-val">{short_score}</span>
                <div class="quantix-bar-pill" style="height: {bar_h_pct:.1f}%;">
                  <span class="quantix-crest-ring" aria-hidden="true"></span>
                </div>
              </div>
              <span class="quantix-bar-label">{esc(label)}</span>
            </div>
            """
        )

    # Pareto model selector chips
    model_chips_html: list[str] = []
    for idx, mp in enumerate(pareto_models_payload):
        active_cls = " is-active" if idx == 0 else ""
        lic_cls = "chip-warn" if not mp["commercial_safe"] else "chip-ok"
        lic_short = "Miễn phí" if mp["commercial_safe"] else "Nội bộ"
        model_chips_html.append(
            f"""
            <button type="button" class="model-chip{active_cls}" data-model-key="{esc(mp['model_key'])}">
              <span class="chip-name">{esc(mp['display_name'])}</span>
              <span class="chip-meta mono-sm">{fmt_vi_num(mp['map50'])}% · {fmt_vi_num(mp['cpu_openvino_fps'], 1)} FPS</span>
              <span class="chip-tag {lic_cls}">{lic_short}</span>
            </button>
            """
        )

    # Collapsible Appendix: 4 Embedded Notebook 06 PNG Charts (ZERO duplicate base64 URI)
    png_cards_html: list[str] = []
    for idx, ch in enumerate(vm["charts"], start=1):
        data_uri = encode_image_data_uri(ch["abs_path"])
        clean_title, clean_note = _appendix_chart_copy(idx, ch["filename"], vm)
        png_cards_html.append(
            f"""
            <figure class="png-card">
              <button type="button" class="png-trigger" data-lightbox-caption="{esc(clean_title)}">
                <img src="{data_uri}" alt="{esc(clean_title)}" loading="lazy" />
              </button>
              <figcaption class="png-cap">
                <div class="png-cap-head">
                  <div class="png-title">{esc(clean_title)}</div>
                  <button type="button" class="png-zoom-pill" data-lightbox-caption="{esc(clean_title)}">Phóng to</button>
                </div>
                <p class="png-note">{esc(clean_note)}</p>
              </figcaption>
            </figure>
            """
        )

    # Collapsible Appendix: Full 4-Model Technical Specification Table
    bench_rows_html: list[str] = []
    for key in ("rt_detr_v2", "rf_detr", "d_fine", "yolo26"):
        m = vm["models"][key]
        p2_pct = fmt_vi_pct(m["phase2_baseline"]["golden_map50"])
        p3_pct = fmt_vi_pct(m["golden_map50"])
        d_rel = m["delta_phase2_to_phase3"]["golden_map50_rel_pct"]
        row_cls = "row-highlight" if key in ("rt_detr_v2", "d_fine") else ""
        bench_rows_html.append(
            f"""
            <tr class="{row_cls}">
              <td>
                <div class="tbl-strong">{esc(m['display_name'])}</div>
                <div class="muted-sub">{esc(m['family'])}</div>
              </td>
              <td class="num mono-num">{p2_pct} -> {p3_pct}</td>
              <td class="num mono-num txt-emerald">+{fmt_vi_num(d_rel, 1)}%</td>
              <td class="num mono-num">{fmt_vi_num(m['gpu_fps'])} FPS</td>
              <td class="num mono-num txt-sky">{fmt_vi_num(m['cpu_openvino_fps'])} FPS</td>
              <td class="num mono-num">{fmt_vi_num(m['onnx_mb'])} MB</td>
              <td>{_license_badge_html(m['license'])}</td>
              <td class="num mono-num"><strong>{fmt_vi_num(m['scorecard']['total_score'])}</strong>/100</td>
              <td class="tbl-desc">{esc(plain_tier_map[key])}</td>
            </tr>
            """
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Báo Cáo Tiến Độ Dự Án AI Trạm Thu Phí Việt Nam ({esc(project['current_version'])})</title>
  <style>
{font_css}

    :root {{
      --bg-canvas: #040712;
      --bg-canvas-deep: #060A18;
      --glass-card: linear-gradient(160deg, rgba(16, 25, 48, 0.92), rgba(8, 13, 28, 0.96));
      --glass-elevated: linear-gradient(165deg, rgba(22, 34, 66, 0.94), rgba(10, 16, 34, 0.98));
      --glass-pill: rgba(12, 19, 38, 0.72);
      --border-hairline: rgba(125, 211, 252, 0.16);
      --border-bright: rgba(125, 211, 252, 0.36);
      --border-subtle: rgba(148, 163, 184, 0.14);
      --ink-white: #FFFFFF;
      --ink-ice: #E0F2FE;
      --ink-body: #CBD5E1;
      --ink-muted: #94A3B8;
      --sky-core: #BAE6FD;
      --sky: #38BDF8;
      --blue: #3B82F6;
      --indigo: #6366F1;
      --indigo-deep: #4F46E5;
      --emerald: #34D399;
      --amber: #FBBF24;
      --shadow-glass: 0 24px 64px -20px rgba(2, 6, 23, 0.82), inset 0 1px 0 rgba(255, 255, 255, 0.08);
      --shadow-glow: 0 0 42px -8px rgba(56, 189, 248, 0.28);
      --radius-xl: 24px;
      --radius-lg: 20px;
      --radius-md: 16px;
      --radius-sm: 10px;
      --font-display: "Bricolage Grotesque", system-ui, sans-serif;
      --font-body: "Plus Jakarta Sans", system-ui, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, monospace;
      --max-w: 1240px;
    }}

    *, *::before, *::after {{
      box-sizing: border-box;
    }}

    html, body {{
      margin: 0;
      padding: 0;
      background-color: var(--bg-canvas);
      color: var(--ink-body);
      font-family: var(--font-body);
      font-size: 15px;
      line-height: 1.62;
      -webkit-font-smoothing: antialiased;
      overflow-x: hidden;
    }}

    /* Ambient Luminous Midnight-Indigo Atmosphere */
    .aurora-backdrop {{
      position: fixed;
      inset: 0;
      z-index: 0;
      pointer-events: none;
      background:
        radial-gradient(1280px 620px at 50% -120px, rgba(56, 189, 248, 0.16), rgba(99, 102, 241, 0.09) 44%, transparent 72%),
        radial-gradient(760px 460px at 86% 18%, rgba(79, 70, 229, 0.12), transparent 70%),
        radial-gradient(680px 420px at 14% 62%, rgba(56, 189, 248, 0.07), transparent 72%),
        linear-gradient(180deg, #040712 0%, #060A18 48%, #040712 100%);
    }}

    a {{
      color: var(--sky);
      text-decoration: none;
    }}
    a:hover {{
      color: var(--sky-core);
    }}

    main {{
      position: relative;
      z-index: 2;
    }}

    .overflow-x-hidden {{
      overflow-x: hidden;
    }}
    .w-full {{
      width: 100%;
    }}

    .container {{
      width: 100%;
      max-width: var(--max-w);
      margin: 0 auto;
      padding: 0 24px;
    }}

    h1, h2, h3, h4 {{
      font-family: var(--font-display);
      color: var(--ink-white);
      margin: 0;
      letter-spacing: -0.025em;
    }}

    /* =======================================================================
       1. FLOATING QUANTIX GLASS NAVBAR
       ======================================================================= */
    .nav-dock-wrap {{
      position: sticky;
      top: 0;
      z-index: 100;
      padding: 14px 20px 8px;
      pointer-events: none;
    }}

    .nav-island {{
      pointer-events: auto;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      width: 100%;
      max-width: var(--max-w);
      margin: 0 auto;
      padding: 8px 10px 8px 16px;
      border-radius: 999px;
      background: rgba(6, 11, 26, 0.62);
      backdrop-filter: blur(20px);
      -webkit-backdrop-filter: blur(20px);
      border: 1px solid rgba(125, 211, 252, 0.14);
      box-shadow: 0 14px 38px -14px rgba(2, 6, 23, 0.78), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }}

    .brand-mark {{
      display: inline-flex;
      align-items: center;
      gap: 10px;
      font-family: var(--font-display);
      font-weight: 800;
      font-size: 15px;
      color: var(--ink-white);
      white-space: nowrap;
      letter-spacing: -0.01em;
    }}
    .brand-mark:hover {{
      color: var(--ink-white);
    }}
    .brand-icon {{
      width: 30px;
      height: 30px;
      border-radius: 9px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.28), rgba(99, 102, 241, 0.36));
      border: 1px solid rgba(186, 230, 253, 0.34);
      box-shadow: 0 0 18px rgba(56, 189, 248, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.3);
      flex: 0 0 auto;
    }}

    .nav-pill-bar {{
      display: flex;
      align-items: center;
      gap: 4px;
      padding: 4px;
      border-radius: 999px;
      background: var(--glass-pill);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      border: 1px solid rgba(125, 211, 252, 0.16);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
      overflow-x: auto;
      scrollbar-width: none;
    }}
    .nav-pill-bar::-webkit-scrollbar {{
      display: none;
    }}

    .nav-link {{
      padding: 7px 15px;
      border-radius: 999px;
      font-size: 13.5px;
      font-weight: 600;
      color: var(--ink-muted);
      white-space: nowrap;
      transition: color 160ms ease, background 160ms ease, box-shadow 160ms ease;
    }}
    .nav-link:hover {{
      color: var(--ink-white);
      background: rgba(125, 211, 252, 0.1);
    }}
    .nav-link.is-active,
    .nav-link.active {{
      color: var(--ink-white);
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.28), rgba(99, 102, 241, 0.34));
      box-shadow: 0 0 20px rgba(56, 189, 248, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.26);
    }}

    .nav-cta-pill {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 9px 18px;
      border-radius: 999px;
      background: #FFFFFF;
      color: #050814;
      font-family: var(--font-body);
      font-size: 13.5px;
      font-weight: 700;
      white-space: nowrap;
      box-shadow: 0 0 24px rgba(186, 230, 253, 0.32), 0 6px 16px rgba(2, 6, 23, 0.45);
      transition: transform 160ms ease, box-shadow 160ms ease, background-color 160ms ease;
    }}
    .nav-cta-pill:hover {{
      color: #050814;
      transform: translateY(-1px);
      background: #F0F9FF;
      box-shadow: 0 0 32px rgba(125, 211, 252, 0.56), 0 10px 22px rgba(2, 6, 23, 0.55);
    }}

    /* =======================================================================
       AURION NODE-FLANKED MICRO PILL BADGES
       ======================================================================= */
    .node-badge-wrap {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0;
      margin: 0 auto 18px;
      max-width: 100%;
    }}
    .node-wing {{
      display: inline-flex;
      align-items: center;
      width: 68px;
    }}
    .node-wing.is-left .node-line {{
      flex: 1;
      height: 1px;
      background: linear-gradient(90deg, rgba(125, 211, 252, 0.08), rgba(186, 230, 253, 0.65));
    }}
    .node-wing.is-right .node-line {{
      flex: 1;
      height: 1px;
      background: linear-gradient(90deg, rgba(186, 230, 253, 0.65), rgba(125, 211, 252, 0.08));
    }}
    .node-dot {{
      width: 5px;
      height: 5px;
      border-radius: 999px;
      background: #E0F2FE;
      box-shadow: 0 0 10px rgba(56, 189, 248, 0.95), 0 0 4px #FFFFFF;
      flex: 0 0 auto;
    }}
    .node-pill {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 16px;
      border-radius: 999px;
      background: rgba(12, 20, 42, 0.82);
      border: 1px solid rgba(186, 230, 253, 0.28);
      box-shadow: 0 0 24px rgba(56, 189, 248, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.16);
      font-family: var(--font-body);
      font-size: 12.5px;
      font-weight: 600;
      color: var(--ink-ice);
      letter-spacing: 0.01em;
      white-space: nowrap;
    }}
    .node-pill-dot {{
      width: 6px;
      height: 6px;
      border-radius: 999px;
      background: var(--sky);
      box-shadow: 0 0 10px var(--sky);
    }}

    /* =======================================================================
       2. HERO WITH QUANTIX GLOWING ORBITAL ARC + FAINT GRID + 3D SHOWCASE
       ======================================================================= */
    .hero-section {{
      position: relative;
      padding: 44px 0 36px;
      overflow: hidden;
    }}

    .hero-grid-bg {{
      position: absolute;
      inset: 0;
      z-index: 0;
      pointer-events: none;
      background-image:
        linear-gradient(to right, rgba(125, 211, 252, 0.07) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(125, 211, 252, 0.07) 1px, transparent 1px);
      background-size: 52px 52px;
      -webkit-mask-image: radial-gradient(ellipse 74% 62% at 50% 24%, #000 10%, transparent 78%);
      mask-image: radial-gradient(ellipse 74% 62% at 50% 24%, #000 10%, transparent 78%);
    }}

    .hero-orbital-arc {{
      position: absolute;
      left: 50%;
      top: 12px;
      transform: translateX(-50%);
      width: min(1280px, 118vw);
      height: 490px;
      z-index: 0;
      pointer-events: none;
      opacity: 0.86;
      will-change: transform, opacity;
    }}
    .hero-orbital-arc svg {{
      width: 100%;
      height: 100%;
      display: block;
      overflow: visible;
    }}

    .hero-inner {{
      position: relative;
      z-index: 2;
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
    }}

    .hero-h1 {{
      font-size: clamp(2.15rem, 3.8vw, 3.45rem);
      line-height: 1.11;
      font-weight: 800;
      max-width: 1040px;
      margin: 0 auto 16px;
      background: linear-gradient(180deg, #FFFFFF 22%, #E0F2FE 76%, #BAE6FD 100%);
      -webkit-background-clip: text;
      background-clip: text;
      color: transparent;
      text-shadow: 0 0 38px rgba(56, 189, 248, 0.16);
    }}

    .hero-sub {{
      margin: 0 auto 26px;
      max-width: 710px;
      font-size: 16px;
      line-height: 1.62;
      color: var(--ink-muted);
    }}

    .hero-cta-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: center;
      gap: 12px;
      margin-bottom: 42px;
    }}

    .btn-pill-white {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 12px 24px;
      border-radius: 999px;
      background: #FFFFFF;
      color: #050814;
      border: 1px solid #FFFFFF;
      font-family: var(--font-body);
      font-size: 14px;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 0 32px rgba(186, 230, 253, 0.36), 0 12px 28px rgba(2, 6, 23, 0.55);
      transition: transform 160ms ease, box-shadow 160ms ease, background-color 160ms ease;
    }}
    .btn-pill-white:hover {{
      color: #050814;
      background: #F0F9FF;
      transform: translateY(-2px);
      box-shadow: 0 0 40px rgba(56, 189, 248, 0.54), 0 14px 32px rgba(2, 6, 23, 0.65);
    }}

    .btn-pill-glass {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 12px 24px;
      border-radius: 999px;
      background: rgba(14, 22, 44, 0.78);
      color: var(--ink-white);
      border: 1px solid rgba(125, 211, 252, 0.28);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      font-family: var(--font-body);
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 10px 24px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.1);
      transition: transform 160ms ease, border-color 160ms ease, background 160ms ease;
    }}
    .btn-pill-glass:hover {{
      color: var(--ink-white);
      border-color: rgba(186, 230, 253, 0.58);
      background: rgba(24, 38, 72, 0.88);
      transform: translateY(-2px);
    }}

    /* Quantix Central Glowing-Bezel 3D Dashboard Showcase */
    .showcase-bezel {{
      position: relative;
      width: 100%;
      border-radius: var(--radius-lg);
      background: var(--glass-card);
      border: 1px solid rgba(125, 211, 252, 0.24);
      box-shadow:
        0 -4px 48px -12px rgba(56, 189, 248, 0.36),
        0 32px 84px -20px rgba(2, 6, 23, 0.92),
        inset 0 1px 0 rgba(255, 255, 255, 0.22);
      overflow: hidden;
      text-align: left;
    }}
    .showcase-bezel::before {{
      content: "";
      position: absolute;
      top: 0;
      left: 6%;
      right: 6%;
      height: 2px;
      z-index: 4;
      pointer-events: none;
      background: linear-gradient(
        90deg,
        transparent 0%,
        rgba(99, 102, 241, 0.65) 18%,
        rgba(56, 189, 248, 0.95) 38%,
        #FFFFFF 50%,
        rgba(56, 189, 248, 0.95) 62%,
        rgba(99, 102, 241, 0.65) 82%,
        transparent 100%
      );
      box-shadow: 0 0 24px 3px rgba(125, 211, 252, 0.55);
    }}

    .twin-header {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 16px 22px;
      background: rgba(8, 14, 30, 0.78);
      border-bottom: 1px solid var(--border-hairline);
    }}

    .twin-title-group {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}

    .live-dot {{
      width: 10px;
      height: 10px;
      border-radius: 999px;
      background: var(--emerald);
      box-shadow: 0 0 12px rgba(52, 211, 153, 0.9), 0 0 0 4px rgba(52, 211, 153, 0.18);
      flex: 0 0 auto;
    }}

    .twin-title {{
      font-family: var(--font-display);
      font-size: 16.5px;
      font-weight: 700;
      color: var(--ink-white);
      line-height: 1.25;
    }}

    .twin-sub {{
      font-size: 12.5px;
      color: var(--ink-muted);
      margin-top: 2px;
    }}

    .hud-strip {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
      font-family: var(--font-mono);
      font-size: 11.5px;
    }}

    .hud-chip {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      border-radius: 8px;
      background: rgba(15, 25, 50, 0.82);
      border: 1px solid rgba(125, 211, 252, 0.18);
      color: var(--ink-muted);
      font-variant-numeric: tabular-nums;
    }}
    .hud-chip strong {{
      color: var(--ink-white);
      font-weight: 700;
    }}
    .hud-chip.is-in strong {{ color: var(--emerald); }}
    .hud-chip.is-out strong {{ color: var(--amber); }}
    .hud-chip.is-evt {{
      max-width: 340px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      background: rgba(56, 189, 248, 0.12);
      border-color: rgba(125, 211, 252, 0.34);
    }}
    .hud-chip.is-evt strong {{ color: var(--sky-core); }}

    /* 4 Sleek Glass KPI Tiles Inside Showcase Top Strip */
    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      padding: 14px 18px;
      background: rgba(6, 11, 26, 0.72);
      border-bottom: 1px solid var(--border-hairline);
    }}

    .kpi-tile {{
      position: relative;
      padding: 14px 16px;
      border-radius: 14px;
      background: linear-gradient(155deg, rgba(20, 32, 62, 0.78), rgba(10, 16, 34, 0.88));
      border: 1px solid rgba(125, 211, 252, 0.16);
      display: flex;
      flex-direction: column;
      gap: 4px;
      overflow: hidden;
    }}
    .kpi-tile::before {{
      content: "";
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 2px;
      background: linear-gradient(90deg, var(--sky), var(--indigo));
      opacity: 0.85;
    }}
    .kpi-tile.is-emerald::before {{ background: linear-gradient(90deg, var(--emerald), var(--sky)); }}
    .kpi-tile.is-amber::before {{ background: linear-gradient(90deg, var(--amber), var(--indigo)); }}

    .kpi-label {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-muted);
    }}

    .kpi-value {{
      font-family: var(--font-display);
      font-size: clamp(1.38rem, 2vw, 1.82rem);
      font-weight: 800;
      line-height: 1.15;
      color: var(--ink-white);
      font-variant-numeric: tabular-nums;
    }}
    .kpi-value.txt-sky {{ color: var(--sky-core); }}
    .kpi-value.txt-emerald {{ color: var(--emerald); }}

    .kpi-meaning {{
      font-size: 12.2px;
      color: var(--ink-muted);
      line-height: 1.45;
    }}

    .twin-viewport {{
      position: relative;
      width: 100%;
      height: 510px;
      min-height: 450px;
      background: #050B18;
    }}

    .twin-dock {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 18px;
      background: rgba(8, 14, 30, 0.88);
      border-top: 1px solid var(--border-hairline);
    }}

    .dock-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }}

    .dock-btn {{
      appearance: none;
      border: 1px solid rgba(125, 211, 252, 0.22);
      background: rgba(15, 25, 48, 0.78);
      color: var(--ink-body);
      padding: 7px 14px;
      border-radius: 999px;
      font-family: var(--font-body);
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 150ms ease;
    }}
    .dock-btn:hover {{
      border-color: rgba(186, 230, 253, 0.56);
      color: var(--ink-white);
      background: rgba(30, 48, 86, 0.88);
    }}
    .dock-btn.is-active {{
      background: #FFFFFF;
      border-color: #FFFFFF;
      color: #050814;
      font-weight: 700;
      box-shadow: 0 0 20px rgba(125, 211, 252, 0.42);
    }}
    .dock-btn-mono {{
      font-family: var(--font-mono);
      min-width: 36px;
      text-align: center;
    }}

    /* =======================================================================
       3. QUANTIX INFINITE EDGE-FADED MARQUEE STRIP
       ======================================================================= */
    .marquee-section {{
      padding: 26px 0 18px;
    }}
    .marquee-caption {{
      text-align: center;
      font-size: 12.5px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--ink-muted);
      margin-bottom: 16px;
    }}
    .marquee-viewport {{
      position: relative;
      width: 100%;
      overflow: hidden;
      -webkit-mask-image: linear-gradient(90deg, transparent, #000 12%, #000 88%, transparent);
      mask-image: linear-gradient(90deg, transparent, #000 12%, #000 88%, transparent);
    }}
    .marquee-track {{
      display: flex;
      width: max-content;
      gap: 12px;
      animation: marqueeScroll 34s linear infinite;
    }}
    .marquee-viewport:hover .marquee-track {{
      animation-play-state: paused;
    }}
    @keyframes marqueeScroll {{
      from {{ transform: translateX(0); }}
      to {{ transform: translateX(-50%); }}
    }}
    .marquee-group {{
      display: flex;
      align-items: center;
      gap: 12px;
      padding-right: 12px;
    }}
    .marquee-chip {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 9px 18px;
      border-radius: 999px;
      background: rgba(14, 22, 44, 0.78);
      border: 1px solid rgba(125, 211, 252, 0.16);
      color: var(--ink-ice);
      font-family: var(--font-display);
      font-size: 13.5px;
      font-weight: 700;
      white-space: nowrap;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }}
    .marquee-dot {{
      width: 7px;
      height: 7px;
      border-radius: 999px;
      flex: 0 0 auto;
    }}
    .marquee-dot.accent-sky {{ background: var(--sky); box-shadow: 0 0 10px var(--sky); }}
    .marquee-dot.accent-indigo {{ background: var(--indigo); box-shadow: 0 0 10px var(--indigo); }}
    .marquee-dot.accent-emerald {{ background: var(--emerald); box-shadow: 0 0 10px var(--emerald); }}
    .marquee-dot.accent-amber {{ background: var(--amber); box-shadow: 0 0 10px var(--amber); }}

    /* =======================================================================
       4. AURION FULL-BLEED TWIN-ARC LUMINOUS OPTICAL HORIZON BEAM
       ======================================================================= */
    .aurion-horizon-section {{
      position: relative;
      width: 100%;
      padding: 12px 0;
      overflow: hidden;
    }}
    .aurion-horizon-beam {{
      position: relative;
      width: 100%;
      height: 170px;
      opacity: 0.92;
      will-change: transform, opacity;
    }}
    .aurion-horizon-beam svg {{
      width: 100%;
      height: 100%;
      display: block;
    }}

    /* =======================================================================
       SHARED CHAPTER HEADERS & GLASS UTILITIES
       ======================================================================= */
    .chapter {{
      padding: 58px 0 22px;
      position: relative;
    }}

    .chapter-head {{
      max-width: 820px;
      margin: 0 auto 34px;
      text-align: center;
      display: flex;
      flex-direction: column;
      align-items: center;
    }}

    h2 {{
      font-size: clamp(1.75rem, 2.8vw, 2.55rem);
      line-height: 1.15;
      font-weight: 800;
      margin-bottom: 12px;
      color: var(--ink-white);
    }}

    .chapter-lead {{
      margin: 0;
      max-width: 700px;
      font-size: 15.5px;
      color: var(--ink-muted);
      line-height: 1.65;
    }}

    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }}
    .grid-4 {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
    }}

    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 4px 11px;
      border-radius: 999px;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.02em;
      white-space: nowrap;
    }}
    .badge-sky {{
      background: rgba(56, 189, 248, 0.16);
      color: var(--sky-core);
      border: 1px solid rgba(125, 211, 252, 0.36);
    }}
    .badge-emerald {{
      background: rgba(52, 211, 153, 0.14);
      color: #6EE7B7;
      border: 1px solid rgba(52, 211, 153, 0.36);
    }}
    .badge-amber {{
      background: rgba(251, 191, 36, 0.14);
      color: #FDE68A;
      border: 1px solid rgba(251, 191, 36, 0.38);
    }}
    .badge-indigo {{
      background: rgba(99, 102, 241, 0.18);
      color: #C7D2FE;
      border: 1px solid rgba(129, 140, 248, 0.4);
    }}
    .badge-slate {{
      background: rgba(148, 163, 184, 0.12);
      color: var(--ink-body);
      border: 1px solid rgba(148, 163, 184, 0.28);
    }}

    .mono-sm {{
      font-family: var(--font-mono);
      font-size: 11.5px;
    }}
    .mono-num {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }}
    .muted-sub {{
      font-size: 12.5px;
      color: var(--ink-muted);
    }}
    .txt-emerald {{ color: var(--emerald); }}
    .txt-sky {{ color: var(--sky); }}
    .txt-amber {{ color: var(--amber); }}

    /* =======================================================================
       5. PHẦN 1 — QUANTIX 5-CARD ASYMMETRIC BENTO GRID + LIVE SIMULATOR
       ======================================================================= */
    .bento-grid {{
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 18px;
    }}

    .bento-card {{
      grid-column: span 2;
      position: relative;
      border-radius: var(--radius-lg);
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      box-shadow: var(--shadow-glass);
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 0;
      overflow: hidden;
      transform-style: preserve-3d;
      transition: border-color 180ms ease, box-shadow 180ms ease;
    }}
    .bento-card.is-wide {{
      grid-column: span 3;
    }}
    .bento-card:hover {{
      border-color: var(--border-bright);
      box-shadow: var(--shadow-glass), var(--shadow-glow);
    }}
    /* Subtle diagonal top-right optical light sheen bleeding across the card */
    .bento-card::before {{
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      z-index: 0;
      background:
        linear-gradient(222deg, rgba(186, 230, 253, 0.13) 0%, rgba(56, 189, 248, 0.05) 24%, transparent 52%),
        radial-gradient(380px 190px at 88% -6%, rgba(56, 189, 248, 0.15), rgba(99, 102, 241, 0.06) 46%, transparent 74%);
    }}
    /* Mouse-tracking radial spotlight wired by motion.js */
    .bento-card::after {{
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      z-index: 1;
      opacity: 0;
      background: radial-gradient(
        420px circle at var(--mx, 50%) var(--my, 50%),
        rgba(125, 211, 252, 0.14),
        transparent 62%
      );
      transition: opacity 220ms ease;
    }}
    .bento-card:hover::after {{
      opacity: 1;
    }}
    .bento-card > * {{
      position: relative;
      z-index: 2;
    }}

    /* Seamless Edge-to-Edge Quantix Optical Stage (ZERO nested bordered box) */
    .bento-stage {{
      position: relative;
      width: 100%;
      height: 212px;
      border: none;
      background: transparent;
      border-radius: 0;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .bento-stage::after {{
      content: "";
      position: absolute;
      left: 0;
      right: 0;
      bottom: 0;
      height: 30px;
      pointer-events: none;
      z-index: 1;
      background: linear-gradient(180deg, rgba(8, 13, 28, 0) 0%, rgba(8, 13, 28, 0.52) 100%);
    }}
    .bento-content {{
      padding: 6px 24px 24px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}

    /* Card 1: Symmetrical Orthogonal PCB Circuit + Obsidian AI Microchip Hub */
    .bento-pcb-stage {{
      padding: 8px 14px 4px;
    }}
    .pcb-board {{
      position: relative;
      width: 100%;
      max-width: 356px;
      height: 196px;
      margin: 0 auto;
    }}
    .pcb-svg {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      display: block;
      z-index: 1;
      pointer-events: none;
    }}
    .pcb-chip-hub {{
      position: absolute;
      left: 50%;
      top: 50%;
      transform: translate(-50%, -50%);
      width: 74px;
      height: 74px;
      border-radius: 18px;
      background:
        radial-gradient(circle at 32% 24%, rgba(56, 189, 248, 0.22), rgba(10, 18, 38, 0.96) 54%, #050915 100%);
      border: 1px solid rgba(186, 230, 253, 0.34);
      box-shadow:
        0 12px 30px rgba(2, 6, 23, 0.85),
        0 0 28px rgba(56, 189, 248, 0.22),
        inset 0 1px 0 rgba(255, 255, 255, 0.24),
        inset 0 -10px 18px rgba(2, 6, 23, 0.72);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 2px;
      z-index: 3;
    }}
    .pcb-chip-ring {{
      position: absolute;
      inset: -7px;
      border-radius: 23px;
      border: 1px solid rgba(125, 211, 252, 0.44);
      box-shadow: 0 0 18px rgba(56, 189, 248, 0.32), inset 0 0 12px rgba(99, 102, 241, 0.2);
      pointer-events: none;
    }}
    .pcb-chip-emblem {{
      width: 24px;
      height: 24px;
      display: block;
    }}
    .pcb-chip-code {{
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.08em;
      color: #F0F9FF;
      line-height: 1;
    }}
    .pcb-node-pill {{
      position: absolute;
      width: 88px;
      height: 28px;
      margin-top: -14px;
      border-radius: 9px;
      background: linear-gradient(160deg, rgba(16, 27, 54, 0.92), rgba(7, 13, 28, 0.95));
      border: 1px solid rgba(125, 211, 252, 0.26);
      box-shadow:
        0 6px 16px rgba(2, 6, 23, 0.56),
        inset 0 1px 0 rgba(255, 255, 255, 0.12);
      display: flex;
      align-items: center;
      justify-content: center;
      font-family: var(--font-body);
      font-size: 11.5px;
      font-weight: 600;
      color: #E2E8F0;
      letter-spacing: 0.01em;
      white-space: nowrap;
      z-index: 4;
    }}
    .pcb-node-pill.is-left {{
      left: 0;
    }}
    .pcb-node-pill.is-right {{
      right: 0;
    }}
    .pcb-node-pill.row-1 {{ top: 20.9%; }}
    .pcb-node-pill.row-2 {{ top: 50%; }}
    .pcb-node-pill.row-3 {{ top: 79.1%; }}

    /* Card 2: Dark Radar Orbital Glass Stage + Live Two-Gate Transit Track */
    .bento-tg-stage {{
      padding: 0;
    }}
    .tg-svg {{
      display: block;
      width: 100%;
      height: 100%;
      z-index: 2;
    }}
    .tg-count-pop {{
      position: absolute;
      top: 14px;
      right: 16px;
      z-index: 5;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(6, 44, 34, 0.92);
      border: 1px solid rgba(52, 211, 153, 0.68);
      color: #A7F3D0;
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 800;
      letter-spacing: 0.04em;
      box-shadow: 0 0 18px rgba(16, 185, 129, 0.45), 0 6px 14px rgba(2, 6, 23, 0.65);
      pointer-events: none;
    }}

    /* Card 3: Multi-Stop Cubic Bezier Area Terrain + 4-Point Star Pin */
    .bento-growth-stage {{
      padding: 0;
    }}
    .bento-growth-svg {{
      display: block;
      width: 100%;
      height: 100%;
      z-index: 2;
    }}
    .growth-badge {{
      position: absolute;
      left: 18px;
      top: 14px;
      z-index: 5;
      padding: 4px 11px;
      border-radius: 999px;
      background: rgba(11, 24, 50, 0.86);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      border: 1px solid rgba(125, 211, 252, 0.38);
      color: #F0F9FF;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.01em;
      box-shadow: 0 4px 16px rgba(2, 6, 23, 0.45), 0 0 16px rgba(56, 189, 248, 0.24);
    }}

    /* Card 4: Laser Baseline + 24 Symmetric Spectrum Wave Bars + Obsidian Ring Hub */
    .bento-wave-stage {{
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      align-items: stretch;
      padding: 16px 24px 12px;
    }}
    .wave-meta-strip {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      position: relative;
      z-index: 4;
    }}
    .wave-meta-left {{
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 600;
      color: #CBD5E1;
      letter-spacing: 0.02em;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(12, 22, 46, 0.72);
      border: 1px solid rgba(148, 163, 184, 0.2);
    }}
    .wave-meta-pill {{
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 700;
      color: #6EE7B7;
      padding: 4px 11px;
      border-radius: 999px;
      background: rgba(6, 52, 40, 0.74);
      border: 1px solid rgba(52, 211, 153, 0.42);
      box-shadow: 0 0 14px rgba(16, 185, 129, 0.2);
      white-space: nowrap;
    }}
    .wave-spectrum-arena {{
      position: relative;
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 16px;
      z-index: 3;
      min-height: 140px;
    }}
    .wave-laser-baseline {{
      position: absolute;
      left: 0;
      right: 0;
      top: 50%;
      height: 1px;
      transform: translateY(-50%);
      background: linear-gradient(
        90deg,
        transparent 0%,
        rgba(99, 102, 241, 0.45) 14%,
        rgba(56, 189, 248, 0.85) 36%,
        rgba(224, 242, 254, 0.95) 50%,
        rgba(56, 189, 248, 0.85) 64%,
        rgba(99, 102, 241, 0.45) 86%,
        transparent 100%
      );
      box-shadow: 0 0 14px rgba(56, 189, 248, 0.55);
      pointer-events: none;
      z-index: 1;
    }}
    .wave-bars-wing {{
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      position: relative;
      z-index: 2;
      max-width: 174px;
    }}
    .wave-bar {{
      display: block;
      width: 5px;
      border-radius: 999px;
      background: linear-gradient(
        180deg,
        #E0F2FE 0%,
        rgba(56, 189, 248, 0.82) 15%,
        rgba(99, 102, 241, 0.46) 50%,
        rgba(56, 189, 248, 0.82) 85%,
        #E0F2FE 100%
      );
      box-shadow: 0 0 10px rgba(56, 189, 248, 0.36);
      transform-origin: center;
      flex: 0 0 auto;
    }}
    .wave-core-hub {{
      position: relative;
      width: 118px;
      height: 118px;
      border-radius: 999px;
      flex: 0 0 auto;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      z-index: 4;
      background:
        radial-gradient(circle at 36% 26%, rgba(30, 58, 106, 0.82) 0%, #081124 54%, #040814 100%);
      box-shadow:
        0 0 42px rgba(56, 189, 248, 0.24),
        0 14px 32px rgba(2, 6, 23, 0.88),
        inset 0 1px 1px rgba(255, 255, 255, 0.26),
        inset 0 -14px 24px rgba(2, 6, 23, 0.78);
    }}
    .wave-core-ring {{
      position: absolute;
      inset: 0;
      border-radius: 999px;
      border: 1.8px solid rgba(186, 230, 253, 0.62);
      box-shadow:
        0 0 18px rgba(56, 189, 248, 0.44),
        inset 0 0 14px rgba(56, 189, 248, 0.22);
      pointer-events: none;
    }}
    .wave-core-ring::after {{
      content: "";
      position: absolute;
      inset: -7px;
      border-radius: 999px;
      border: 1px dashed rgba(125, 211, 252, 0.24);
    }}
    .wave-core-val {{
      font-family: var(--font-display);
      font-size: 26px;
      font-weight: 800;
      line-height: 1.02;
      color: #FFFFFF;
      letter-spacing: -0.025em;
      font-variant-numeric: tabular-nums;
      text-shadow: 0 2px 14px rgba(56, 189, 248, 0.32);
    }}
    .wave-core-unit {{
      margin-top: 4px;
      font-family: var(--font-mono);
      font-size: 9.5px;
      font-weight: 700;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: #7DD3FC;
    }}

    /* Card 5: Quantix 5-Column Interactive Luminous Bar Stage */
    .quantix-bars-stage {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      align-items: end;
      gap: 12px;
      padding: 54px 26px 12px;
      background:
        repeating-linear-gradient(
          180deg,
          transparent 0px,
          transparent 34px,
          rgba(148, 163, 184, 0.055) 34px,
          rgba(148, 163, 184, 0.055) 35px
        );
    }}
    .quantix-bar-col {{
      position: relative;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: flex-end;
      gap: 8px;
      height: 100%;
      cursor: pointer;
      outline: none;
      z-index: 3;
    }}
    .quantix-bar-col:focus-visible .quantix-bar-pill {{
      outline: 2px solid #7DD3FC;
      outline-offset: 2px;
    }}
    .quantix-bar-slot {{
      position: relative;
      width: 100%;
      height: 122px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: flex-end;
    }}
    .quantix-bar-val {{
      position: absolute;
      bottom: calc(var(--bar-h, 50%) + 6px);
      font-family: var(--font-mono);
      font-size: 10px;
      font-weight: 600;
      color: rgba(148, 163, 184, 0.72);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      pointer-events: none;
      transition: opacity 160ms ease;
    }}
    .quantix-bar-col.is-active .quantix-bar-val {{
      opacity: 0;
    }}
    .quantix-bar-tip {{
      position: absolute;
      bottom: calc(var(--bar-h, 50%) + 10px);
      left: 50%;
      margin-left: -58px;
      width: 116px;
      padding: 5px 8px;
      border-radius: 10px;
      background: rgba(8, 15, 32, 0.94);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(186, 230, 253, 0.44);
      box-shadow: 0 10px 24px rgba(2, 6, 23, 0.74), 0 0 18px rgba(56, 189, 248, 0.3);
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 1px;
      text-align: center;
      pointer-events: none;
      opacity: 0;
      visibility: hidden;
      z-index: 10;
      transition: opacity 180ms ease, visibility 180ms ease;
    }}
    .quantix-bar-col:first-child .quantix-bar-tip {{
      left: 0;
      margin-left: 0;
    }}
    .quantix-bar-col:last-child .quantix-bar-tip {{
      left: auto;
      right: 0;
      margin-left: 0;
    }}
    .quantix-bar-col.is-active .quantix-bar-tip {{
      opacity: 1;
      visibility: visible;
    }}
    .qtip-val {{
      font-family: var(--font-mono);
      font-size: 11.5px;
      font-weight: 800;
      line-height: 1.15;
      color: #FFFFFF;
      font-variant-numeric: tabular-nums;
    }}
    .qtip-sub {{
      font-family: var(--font-mono);
      font-size: 9px;
      font-weight: 700;
      line-height: 1.15;
      color: #7DD3FC;
      white-space: nowrap;
    }}
    .quantix-bar-pill {{
      width: 100%;
      max-width: 46px;
      border-radius: 10px 10px 4px 4px;
      background: linear-gradient(
        180deg,
        rgba(148, 163, 184, 0.14) 0%,
        rgba(148, 163, 184, 0.08) 58%,
        rgba(15, 23, 42, 0.16) 100%
      );
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-top-color: rgba(224, 242, 254, 0.18);
      position: relative;
      transition: background 220ms ease, border-color 220ms ease, box-shadow 220ms ease;
    }}
    .quantix-bar-col:hover .quantix-bar-pill {{
      border-color: rgba(186, 230, 253, 0.44);
      background: linear-gradient(
        180deg,
        rgba(125, 211, 252, 0.24) 0%,
        rgba(59, 130, 246, 0.14) 60%,
        rgba(30, 41, 59, 0.24) 100%
      );
    }}
    .quantix-bar-col.is-active .quantix-bar-pill {{
      background: linear-gradient(
        180deg,
        #E0F2FE 0%,
        #7DD3FC 16%,
        #38BDF8 46%,
        #3B82F6 74%,
        #4F46E5 100%
      );
      border-color: rgba(224, 242, 254, 0.88);
      box-shadow:
        0 -8px 24px -2px rgba(125, 211, 252, 0.58),
        0 0 28px rgba(56, 189, 248, 0.44),
        inset 0 1px 0 rgba(255, 255, 255, 0.92);
    }}
    .quantix-crest-ring {{
      position: absolute;
      top: 7px;
      left: 50%;
      transform: translateX(-50%) scale(0.55);
      width: 11px;
      height: 11px;
      border-radius: 999px;
      border: 2.2px solid #FFFFFF;
      background: rgba(8, 17, 36, 0.72);
      box-shadow: 0 0 12px rgba(255, 255, 255, 0.95), 0 0 20px rgba(56, 189, 248, 0.86);
      opacity: 0;
      transition: opacity 200ms ease, transform 220ms cubic-bezier(0.22, 1, 0.36, 1);
      pointer-events: none;
    }}
    .quantix-bar-col.is-active .quantix-crest-ring {{
      opacity: 1;
      transform: translateX(-50%) scale(1);
    }}
    .quantix-bar-label {{
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 600;
      color: var(--ink-muted);
      white-space: nowrap;
      transition: color 180ms ease;
    }}
    .quantix-bar-col.is-active .quantix-bar-label {{
      color: #FFFFFF;
      font-weight: 700;
    }}

    @media (max-width: 560px) {{
      .bento-wave-stage {{
        padding: 14px 16px 10px;
      }}
      .wave-spectrum-arena {{
        gap: 10px;
      }}
      .wave-bars-wing {{
        gap: 3px;
      }}
      .wave-bar {{
        width: 3px;
      }}
      .wave-core-hub {{
        width: 96px;
        height: 96px;
      }}
      .wave-core-val {{
        font-size: 21px;
      }}
      .quantix-bars-stage {{
        padding: 52px 14px 12px;
        gap: 8px;
      }}
    }}

    .bento-title {{
      font-size: 18px;
      font-weight: 700;
      color: var(--ink-white);
      line-height: 1.28;
    }}
    .bento-copy {{
      margin: 0;
      font-size: 14px;
      color: var(--ink-muted);
      line-height: 1.58;
    }}

    /* Featured Interactive Simulator Card */
    .sim-card {{
      margin-top: 22px;
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      border-radius: var(--radius-lg);
      padding: 24px 26px;
      box-shadow: var(--shadow-glass);
    }}
    .sim-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }}
    .sim-head h3 {{
      font-size: 20px;
      font-weight: 800;
      margin-bottom: 4px;
    }}
    .sim-head p {{
      margin: 0;
      font-size: 14px;
      color: var(--ink-muted);
    }}

    /* =======================================================================
       6. PHẦN 2 — LUMINOUS CHART CARDS & REALITY CHECK
       ======================================================================= */
    .chart-stack {{
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}

    .chart-card {{
      position: relative;
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      border-radius: var(--radius-lg);
      padding: 22px 24px;
      box-shadow: var(--shadow-glass);
      display: flex;
      flex-direction: column;
      gap: 12px;
      overflow: hidden;
      transition: border-color 180ms ease;
    }}
    .chart-card:hover {{
      border-color: var(--border-bright);
    }}
    .chart-card::after {{
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      opacity: 0;
      background: radial-gradient(
        460px circle at var(--mx, 50%) var(--my, 50%),
        rgba(125, 211, 252, 0.11),
        transparent 62%
      );
      transition: opacity 220ms ease;
    }}
    .chart-card:hover::after {{
      opacity: 1;
    }}
    .chart-card > * {{
      position: relative;
      z-index: 2;
    }}

    .chart-title {{
      font-size: 18px;
      font-weight: 800;
      color: var(--ink-white);
      line-height: 1.3;
    }}

    .takeaway-banner {{
      padding: 10px 14px;
      border-radius: 0 10px 10px 0;
      border-left: 3px solid var(--sky);
      background: rgba(56, 189, 248, 0.1);
      color: var(--ink-ice);
      font-size: 13.5px;
      line-height: 1.5;
    }}
    .takeaway-banner strong {{
      color: #FFFFFF;
      font-weight: 700;
    }}
    .takeaway-banner.is-emerald {{
      border-left-color: var(--emerald);
      background: rgba(52, 211, 153, 0.1);
      color: #D1FAE5;
    }}
    .takeaway-banner.is-amber {{
      border-left-color: var(--amber);
      background: rgba(251, 191, 36, 0.1);
      color: #FEF3C7;
    }}

    .chart-canvas-wrap {{
      position: relative;
      width: 100%;
      height: 300px;
    }}
    .chart-canvas-wrap.is-tall {{
      height: 320px;
    }}

    /* Compact 2-Column Reality Check Card */
    .reality-card {{
      margin-top: 20px;
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-glass);
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      overflow: hidden;
    }}
    .reality-col {{
      padding: 24px 26px;
    }}
    .reality-col + .reality-col {{
      border-left: 1px solid var(--border-hairline);
      background: linear-gradient(160deg, rgba(28, 22, 14, 0.35), rgba(10, 14, 28, 0.55));
    }}
    .reality-col h3 {{
      font-size: 17.5px;
      font-weight: 700;
      margin: 12px 0 12px;
      color: var(--ink-white);
    }}
    .clean-list {{
      margin: 0;
      padding-left: 18px;
      display: grid;
      gap: 10px;
      font-size: 14px;
      color: var(--ink-body);
    }}

    /* =======================================================================
       7. PHẦN 3 — AURION STACKED HORIZONTAL LUMINOUS CARDS + 3D PARETO CUBE
       ======================================================================= */
    .aurion-stack {{
      display: flex;
      flex-direction: column;
      gap: 18px;
      margin-bottom: 24px;
    }}

    .aurion-card {{
      position: relative;
      display: grid;
      grid-template-columns: 0.35fr 0.65fr;
      gap: 26px;
      align-items: center;
      padding: 22px 26px 22px 22px;
      border-radius: var(--radius-xl);
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      box-shadow: var(--shadow-glass);
      overflow: hidden;
      transition: border-color 180ms ease, box-shadow 180ms ease;
    }}
    .aurion-card:hover {{
      border-color: var(--border-bright);
      box-shadow: var(--shadow-glass), var(--shadow-glow);
    }}
    .aurion-card::after {{
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      opacity: 0;
      background: radial-gradient(
        520px circle at var(--mx, 50%) var(--my, 50%),
        rgba(125, 211, 252, 0.14),
        transparent 60%
      );
      transition: opacity 220ms ease;
    }}
    .aurion-card:hover::after {{
      opacity: 1;
    }}
    .aurion-card > * {{
      position: relative;
      z-index: 2;
    }}

    .aurion-thumb {{
      position: relative;
      min-height: 210px;
      border-radius: 18px;
      padding: 18px;
      background:
        radial-gradient(220px 180px at 88% 12%, rgba(255, 255, 255, 0.85) 0%, rgba(186, 230, 253, 0.55) 18%, rgba(56, 189, 248, 0.28) 40%, transparent 72%),
        radial-gradient(240px 200px at 16% 88%, rgba(99, 102, 241, 0.32), transparent 72%),
        linear-gradient(150deg, #0A1328 0%, #050916 100%);
      border: 1px solid rgba(186, 230, 253, 0.32);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28), 0 14px 34px rgba(2, 6, 23, 0.65);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      overflow: hidden;
    }}
    .aurion-thumb.is-emerald-flare {{
      background:
        radial-gradient(220px 180px at 88% 12%, rgba(255, 255, 255, 0.82) 0%, rgba(167, 243, 208, 0.5) 18%, rgba(56, 189, 248, 0.28) 42%, transparent 72%),
        radial-gradient(240px 200px at 14% 88%, rgba(52, 211, 153, 0.26), transparent 72%),
        linear-gradient(150deg, #091826 0%, #050916 100%);
    }}

    .aurion-mini-ui {{
      padding: 14px 16px;
      border-radius: 13px;
      background: rgba(6, 11, 26, 0.78);
      border: 1px solid rgba(186, 230, 253, 0.26);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .aurion-mini-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--sky-core);
      font-weight: 700;
    }}
    .aurion-mini-val {{
      font-family: var(--font-display);
      font-size: 28px;
      font-weight: 800;
      color: var(--ink-white);
      line-height: 1.05;
      font-variant-numeric: tabular-nums;
    }}
    .aurion-mini-bar {{
      width: 100%;
      height: 6px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.2);
      overflow: hidden;
    }}
    .aurion-mini-bar span {{
      display: block;
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #38BDF8, #E0F2FE);
      box-shadow: 0 0 12px rgba(56, 189, 248, 0.8);
    }}
    .aurion-mini-bar.is-emerald span {{
      background: linear-gradient(90deg, #34D399, #BAE6FD);
      box-shadow: 0 0 12px rgba(52, 211, 153, 0.8);
    }}
    .aurion-mini-foot {{
      display: flex;
      justify-content: space-between;
      font-family: var(--font-mono);
      font-size: 10.5px;
      color: var(--ink-muted);
    }}

    .aurion-body {{
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 12px;
    }}
    .aurion-body h3 {{
      font-size: clamp(1.25rem, 1.8vw, 1.65rem);
      font-weight: 800;
      color: var(--ink-white);
      line-height: 1.24;
    }}
    .aurion-body p {{
      margin: 0;
      font-size: 14.5px;
      color: var(--ink-body);
      line-height: 1.6;
      max-width: 660px;
    }}
    .aurion-metrics {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .aurion-metric-pill {{
      padding: 5px 11px;
      border-radius: 999px;
      background: rgba(15, 25, 50, 0.82);
      border: 1px solid rgba(125, 211, 252, 0.2);
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--ink-ice);
    }}

    .aurion-cta-pill {{
      margin-top: 4px;
      appearance: none;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 20px;
      border-radius: 999px;
      background: #FFFFFF;
      color: #050814;
      border: 1px solid #FFFFFF;
      font-family: var(--font-body);
      font-size: 13.5px;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 0 26px rgba(186, 230, 253, 0.34), 0 8px 20px rgba(2, 6, 23, 0.45);
      transition: transform 150ms ease, box-shadow 150ms ease, background-color 150ms ease;
    }}
    .aurion-cta-pill:hover {{
      background: #F0F9FF;
      transform: translateY(-1px);
      box-shadow: 0 0 34px rgba(56, 189, 248, 0.56), 0 10px 24px rgba(2, 6, 23, 0.6);
    }}

    /* 3D Pareto Cube + Synced Glass Inspector */
    .pareto-card {{
      margin-top: 22px;
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-glass);
      overflow: hidden;
    }}
    .pareto-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 14px 20px;
      background: rgba(8, 14, 30, 0.84);
      border-bottom: 1px solid var(--border-hairline);
    }}
    .chip-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .model-chip {{
      appearance: none;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 13px;
      border-radius: 999px;
      background: rgba(15, 25, 48, 0.78);
      border: 1px solid rgba(125, 211, 252, 0.2);
      color: var(--ink-body);
      cursor: pointer;
      transition: all 150ms ease;
    }}
    .model-chip:hover {{
      border-color: rgba(186, 230, 253, 0.54);
      background: rgba(28, 44, 82, 0.88);
    }}
    .model-chip.is-active {{
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.26), rgba(99, 102, 241, 0.34));
      border-color: #BAE6FD;
      color: var(--ink-white);
      box-shadow: 0 0 22px rgba(56, 189, 248, 0.3);
    }}
    .chip-name {{
      font-family: var(--font-display);
      font-weight: 700;
      font-size: 13.5px;
      color: var(--ink-white);
    }}
    .chip-meta {{
      color: var(--ink-muted);
    }}
    .model-chip.is-active .chip-meta {{
      color: var(--ink-ice);
    }}
    .chip-tag {{
      font-family: var(--font-mono);
      font-size: 10px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
    }}
    .chip-ok {{
      background: rgba(52, 211, 153, 0.18);
      color: #6EE7B7;
    }}
    .chip-warn {{
      background: rgba(251, 191, 36, 0.2);
      color: #FDE68A;
    }}

    .pareto-split {{
      display: grid;
      grid-template-columns: 1.32fr 1fr;
    }}
    .pareto-viewport {{
      position: relative;
      width: 100%;
      height: 455px;
      min-height: 420px;
      background: #050B18;
      border-right: 1px solid var(--border-hairline);
    }}
    .pareto-inspector {{
      padding: 24px 26px;
      background: rgba(7, 12, 26, 0.72);
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .insp-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    .insp-copy {{
      margin: 0;
      font-size: 14px;
      color: var(--ink-body);
      line-height: 1.58;
    }}
    .insp-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    .insp-stat {{
      padding: 12px 14px;
      border-radius: 12px;
      background: rgba(15, 25, 50, 0.72);
      border: 1px solid rgba(125, 211, 252, 0.16);
    }}
    .insp-stat-k {{
      font-size: 11.5px;
      font-weight: 600;
      color: var(--ink-muted);
    }}
    .insp-stat-v {{
      font-family: var(--font-mono);
      font-size: 16px;
      font-weight: 700;
      color: var(--ink-white);
      margin-top: 3px;
    }}

    /* =======================================================================
       8. PHẦN 4 — 4-STAGE TIMELINE, PHA 4 FEATURES & EMERALD TRUST PILLS
       ======================================================================= */
    .stage-track {{
      position: relative;
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 22px;
    }}
    .stage-card {{
      position: relative;
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      border-radius: var(--radius-md);
      padding: 20px 20px 22px;
      box-shadow: var(--shadow-glass);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .stage-card.is-current {{
      border-color: rgba(125, 211, 252, 0.56);
      box-shadow: var(--shadow-glass), 0 0 32px rgba(56, 189, 248, 0.24);
    }}
    .stage-card.is-next {{
      border-style: dashed;
      border-color: rgba(251, 191, 36, 0.55);
      background: linear-gradient(160deg, rgba(32, 26, 18, 0.52), rgba(10, 15, 30, 0.92));
    }}
    .stage-title {{
      font-size: 16.5px;
      font-weight: 700;
      color: var(--ink-white);
    }}
    .stage-copy {{
      margin: 0;
      font-size: 13.5px;
      color: var(--ink-body);
      line-height: 1.56;
    }}

    .phase4-card {{
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      border-top: 2px solid var(--sky);
      border-radius: var(--radius-lg);
      padding: 26px;
      box-shadow: var(--shadow-glass);
    }}
    .phase4-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 18px;
    }}
    .phase4-head h3 {{
      font-size: 20px;
      font-weight: 800;
    }}
    .p4-feature {{
      background: rgba(14, 22, 46, 0.72);
      border: 1px solid rgba(125, 211, 252, 0.16);
      border-radius: 14px;
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .p4-feature-title {{
      font-family: var(--font-display);
      font-size: 15.5px;
      font-weight: 700;
      color: var(--ink-white);
    }}
    .p4-feature-copy {{
      margin: 0;
      font-size: 13.5px;
      color: var(--ink-muted);
      line-height: 1.55;
    }}

    .trust-strip {{
      margin-top: 20px;
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    .trust-pill {{
      background: linear-gradient(155deg, rgba(6, 56, 44, 0.52), rgba(7, 22, 26, 0.85));
      border: 1px solid rgba(52, 211, 153, 0.34);
      border-radius: 14px;
      padding: 15px 16px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      box-shadow: 0 10px 26px -14px rgba(16, 185, 129, 0.35);
    }}
    .trust-pill-title {{
      font-family: var(--font-display);
      font-size: 14.5px;
      font-weight: 700;
      color: #A7F3D0;
    }}
    .trust-pill-sub {{
      font-size: 12.5px;
      color: var(--ink-body);
    }}

    /* =======================================================================
       9. COLLAPSIBLE TECHNICAL APPENDIX & LUMINOUS LIGHTBOX
       ======================================================================= */
    .appendix-section {{
      padding: 36px 0 16px;
    }}
    details.appendix-drawer {{
      background: var(--glass-card);
      border: 1px solid var(--border-hairline);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-glass);
      overflow: hidden;
    }}
    details.appendix-drawer summary {{
      list-style: none;
      cursor: pointer;
      padding: 18px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      font-family: var(--font-display);
      font-weight: 700;
      font-size: 16px;
      color: var(--ink-white);
      background: rgba(12, 20, 42, 0.72);
      transition: background-color 150ms ease;
    }}
    details.appendix-drawer summary:hover {{
      background: rgba(24, 38, 72, 0.78);
    }}
    details.appendix-drawer summary::-webkit-details-marker {{
      display: none;
    }}
    details.appendix-drawer .appendix-state-open {{
      display: none;
    }}
    details.appendix-drawer[open] .appendix-state-closed {{
      display: none;
    }}
    details.appendix-drawer[open] .appendix-state-open {{
      display: inline-flex;
    }}
    .appendix-body {{
      padding: 24px;
      border-top: 1px solid var(--border-hairline);
      display: flex;
      flex-direction: column;
      gap: 24px;
    }}
    .appendix-subhead {{
      font-family: var(--font-display);
      font-size: 16px;
      font-weight: 700;
      color: var(--ink-white);
      margin-bottom: 12px;
    }}

    .png-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}
    .png-card {{
      margin: 0;
      border-radius: 14px;
      border: 1px solid var(--border-hairline);
      background: rgba(10, 16, 34, 0.85);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .png-trigger {{
      position: relative;
      display: block;
      width: 100%;
      padding: 0;
      border: none;
      background: #FFFFFF;
      cursor: zoom-in;
    }}
    .png-trigger img {{
      display: block;
      width: 100%;
      height: auto;
    }}
    .png-cap {{
      padding: 14px 16px;
    }}
    .png-cap-head {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 6px;
    }}
    .png-title {{
      font-weight: 700;
      font-size: 14px;
      color: var(--ink-white);
      line-height: 1.35;
    }}
    .png-zoom-pill {{
      flex: 0 0 auto;
      appearance: none;
      cursor: zoom-in;
      padding: 4px 11px;
      border-radius: 999px;
      background: rgba(56, 189, 248, 0.16);
      color: var(--sky-core);
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      border: 1px solid rgba(125, 211, 252, 0.36);
      transition: background-color 140ms ease, color 140ms ease;
    }}
    .png-zoom-pill:hover {{
      background: #FFFFFF;
      color: #050814;
      border-color: #FFFFFF;
    }}
    .png-note {{
      margin: 0;
      font-size: 13px;
      color: var(--ink-muted);
    }}

    /* Table inside Appendix */
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      border-radius: 14px;
      border: 1px solid var(--border-hairline);
      background: rgba(8, 14, 30, 0.85);
    }}
    table.data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
      text-align: left;
    }}
    table.data-table thead th {{
      padding: 10px 9px;
      background: rgba(16, 26, 52, 0.92);
      color: var(--ink-ice);
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      border-bottom: 1px solid var(--border-hairline);
      white-space: nowrap;
    }}
    table.data-table tbody td {{
      padding: 10px 9px;
      border-bottom: 1px solid rgba(125, 211, 252, 0.1);
      color: var(--ink-body);
      vertical-align: middle;
    }}
    table.data-table tbody tr:last-child td {{
      border-bottom: none;
    }}
    table.data-table tbody tr.row-highlight {{
      background: rgba(56, 189, 248, 0.07);
    }}
    table.data-table th.num,
    table.data-table td.num {{
      text-align: right;
      white-space: nowrap;
    }}
    .tbl-strong {{
      font-weight: 700;
      color: var(--ink-white);
    }}
    .tbl-desc {{
      font-size: 12.5px;
      color: var(--ink-body);
      min-width: 150px;
    }}

    /* Dark Frosted Lightbox Modal */
    .lightbox-modal {{
      position: fixed;
      inset: 0;
      z-index: 220;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 24px;
      background: rgba(4, 7, 18, 0.82);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
    }}
    .lightbox-modal.is-open {{
      display: flex;
    }}
    .lightbox-box {{
      max-width: 1140px;
      width: 100%;
      max-height: 92vh;
      display: flex;
      flex-direction: column;
      gap: 12px;
      background: linear-gradient(160deg, rgba(16, 25, 48, 0.98), rgba(8, 13, 28, 0.99));
      border: 1px solid rgba(125, 211, 252, 0.34);
      border-radius: 18px;
      padding: 16px 18px;
      box-shadow: 0 28px 70px rgba(2, 6, 23, 0.88);
    }}
    .lightbox-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      color: var(--ink-white);
    }}
    .lightbox-img-wrap {{
      overflow: auto;
      border-radius: 12px;
      border: 1px solid rgba(125, 211, 252, 0.2);
      background: #FFFFFF;
    }}
    .lightbox-img-wrap img {{
      display: block;
      width: 100%;
      height: auto;
    }}

    /* Minimal Footer */
    footer.site-footer {{
      margin-top: 44px;
      padding: 24px 0 42px;
      border-top: 1px solid var(--border-hairline);
      color: var(--ink-muted);
      font-size: 13px;
    }}
    .footer-inner {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .footer-inner strong {{
      color: var(--ink-white);
    }}

    /* =======================================================================
       RESPONSIVE BREAKPOINTS
       ======================================================================= */
    @media (max-width: 1080px) {{
      .kpi-strip,
      .stage-track,
      .trust-strip {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .bento-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .bento-card,
      .bento-card.is-wide {{
        grid-column: span 1;
      }}
      .aurion-card {{
        grid-template-columns: 1fr;
      }}
      .pareto-split {{
        grid-template-columns: 1fr;
      }}
      .pareto-viewport {{
        border-right: none;
        border-bottom: 1px solid var(--border-hairline);
      }}
    }}

    @media (max-width: 760px) {{
      .nav-island {{
        border-radius: 20px;
        flex-wrap: wrap;
        padding: 10px 14px;
      }}
      .nav-cta-pill {{
        display: none;
      }}
      .node-wing {{
        width: 28px;
      }}
      .kpi-strip,
      .bento-grid,
      .grid-2,
      .reality-card,
      .stage-track,
      .trust-strip,
      .png-grid {{
        grid-template-columns: 1fr;
      }}
      .reality-col + .reality-col {{
        border-left: none;
        border-top: 1px solid var(--border-hairline);
      }}
      .twin-viewport {{
        height: 410px;
        min-height: 380px;
      }}
    }}
  </style>
</head>
<body>
  <div class="aurora-backdrop" aria-hidden="true"></div>

  <!-- 1. FLOATING QUANTIX GLASS NAVBAR -->
  <header class="nav-dock-wrap">
    <nav class="nav-island sticky-nav" aria-label="Điều hướng chính">
      <a class="brand-mark" href="#tong-quan">
        <span class="brand-icon" aria-hidden="true">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
            <path d="M12 2.5L21 7.75V16.25L12 21.5L3 16.25V7.75L12 2.5Z" stroke="#FFFFFF" stroke-width="2" />
            <path d="M12 7L16.5 9.6V14.4L12 17L7.5 14.4V9.6L12 7Z" fill="#38BDF8" />
          </svg>
        </span>
        <span>VN-Traffic AI</span>
      </a>
      <div class="nav-pill-bar">
        <a class="nav-link is-active" href="#tong-quan">Tổng quan</a>
        <a class="nav-link" href="#tinh-nang">Tính năng</a>
        <a class="nav-link" href="#du-lieu">Dữ liệu</a>
        <a class="nav-link" href="#ket-qua">Kết quả AI</a>
        <a class="nav-link" href="#lo-trinh">Lộ trình</a>
      </div>
      <a class="nav-cta-pill" href="#twin-stage">Mô phỏng 3D -></a>
    </nav>
  </header>

  <main class="overflow-x-hidden w-full">
    <!-- 2. HERO WITH QUANTIX GLOWING ORBITAL ARC + GRID + DUAL CTAS + 3D SHOWCASE -->
    <section id="tong-quan" class="hero-section">
      <div class="hero-grid-bg" aria-hidden="true"></div>

      <div class="hero-orbital-arc" aria-hidden="true">
        <svg viewBox="0 0 1280 500" preserveAspectRatio="xMidYMin meet">
          <defs>
            <radialGradient id="orbitalDomeFill" cx="50%" cy="18%" r="54%">
              <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.32" />
              <stop offset="22%" stop-color="#7DD3FC" stop-opacity="0.22" />
              <stop offset="48%" stop-color="#3B82F6" stop-opacity="0.12" />
              <stop offset="72%" stop-color="#6366F1" stop-opacity="0.06" />
              <stop offset="100%" stop-color="#040712" stop-opacity="0" />
            </radialGradient>
            <linearGradient id="orbitalArcStroke" x1="0%" y1="50%" x2="100%" y2="50%">
              <stop offset="0%" stop-color="#4F46E5" stop-opacity="0" />
              <stop offset="18%" stop-color="#6366F1" stop-opacity="0.65" />
              <stop offset="38%" stop-color="#38BDF8" stop-opacity="0.95" />
              <stop offset="50%" stop-color="#FFFFFF" stop-opacity="1" />
              <stop offset="62%" stop-color="#38BDF8" stop-opacity="0.95" />
              <stop offset="82%" stop-color="#6366F1" stop-opacity="0.65" />
              <stop offset="100%" stop-color="#4F46E5" stop-opacity="0" />
            </linearGradient>
            <filter id="orbitalGlow" x="-20%" y="-30%" width="140%" height="180%">
              <feGaussianBlur stdDeviation="10" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          <ellipse cx="640" cy="435" rx="590" ry="370" fill="url(#orbitalDomeFill)" />
          <path
            d="M 70 430 A 570 365 0 0 1 1210 430"
            fill="none"
            stroke="url(#orbitalArcStroke)"
            stroke-width="3.2"
            filter="url(#orbitalGlow)"
          />
          <path
            d="M 140 455 A 500 320 0 0 1 1140 455"
            fill="none"
            stroke="url(#orbitalArcStroke)"
            stroke-width="1.2"
            opacity="0.45"
          />
        </svg>
      </div>

      <div class="container hero-inner">
        {_node_pill_html(f"Báo cáo tiến độ · Phiên bản {project['current_version']}", "hero-anim")}

        <h1 class="hero-h1 hero-anim">
          Hệ Thống AI Đếm &amp; Phân Loại 6 Nhóm Xe<br />
          Cho Trạm Thu Phí Việt Nam
        </h1>

        <p class="hero-sub hero-anim">
          Tự động nhận diện 6 loại phương tiện đặc thù, chống đếm trùng khi kẹt xe trước barie bằng
          2 Cổng Ảo và vận hành mượt ngay trên máy tính trạm thông thường.
        </p>

        <div class="hero-cta-row hero-anim">
          <a class="btn-pill-white" href="#twin-stage">Khám phá mô phỏng 3D -></a>
          <a class="btn-pill-glass" href="#ket-qua">Xem kết quả 4 mô hình -></a>
        </div>

        <!-- QUANTIX CENTRAL GLOWING-BEZEL 3D DASHBOARD SHOWCASE -->
        <div id="twin-stage" class="showcase-bezel hero-anim">
          <div class="twin-header">
            <div class="twin-title-group">
              <span class="live-dot" aria-hidden="true"></span>
              <div>
                <div class="twin-title">Mô Phỏng 3D Trạm Thu Phí 4 Làn &amp; 2 Cổng Ảo</div>
                <div class="twin-sub">Kéo chuột xoay 360 độ · Cuộn để phóng to · Bấm nút đổi góc camera</div>
              </div>
            </div>
            <div class="hud-strip" aria-live="polite">
              <span class="hud-chip is-in">Vào <strong id="hudIn">24</strong></span>
              <span class="hud-chip is-out">Ra <strong id="hudOut">19</strong></span>
              <span class="hud-chip">Theo dõi <strong id="hudTracks">9</strong></span>
              <span class="hud-chip">FPS <strong id="hudFps">60</strong></span>
              <span class="hud-chip is-evt">Trạng thái <strong id="hudEvent">SẴN SÀNG</strong></span>
            </div>
          </div>

          <!-- 4 Sleek Glass KPI Tiles inside Showcase Top Strip -->
          <div class="kpi-strip gsap-stagger">
            <div class="kpi-tile">
              <div class="kpi-label">Ảnh huấn luyện thật</div>
              <div class="kpi-value txt-sky">
                <span class="kpi-count" data-target="{total_images}" data-decimals="0" data-suffix=" ảnh">{fmt_int(total_images)} ảnh</span>
              </div>
              <div class="kpi-meaning">
                {fmt_int(total_boxes)} khung xe thật từ {dataset['source_datasets_count']} nguồn độc lập.
              </div>
            </div>

            <div class="kpi-tile">
              <div class="kpi-label">Độ chính xác #1 ({esc(rt['display_name'])})</div>
              <div class="kpi-value">
                <span class="kpi-count" data-target="{rt['golden_map50'] * 100:.2f}" data-decimals="2" data-suffix="%">{fmt_vi_pct(rt['golden_map50'])}</span>
              </div>
              <div class="kpi-meaning">
                Tăng +{fmt_vi_num(rt_gain_pct, 1)}% so với Pha 2 · Container {fmt_vi_num(rt_container_pct, 1)}%.
              </div>
            </div>

            <div class="kpi-tile is-emerald">
              <div class="kpi-label">Tốc độ CPU biên ({esc(df['display_name'])})</div>
              <div class="kpi-value txt-emerald">
                <span class="kpi-count" data-target="{df['cpu_openvino_fps']:.2f}" data-decimals="2" data-suffix=" FPS">{fmt_vi_num(df['cpu_openvino_fps'])} FPS</span>
              </div>
              <div class="kpi-meaning">
                Miễn phí thương mại · YOLO26 đạt {fmt_vi_num(yo['cpu_openvino_fps'])} FPS nội bộ.
              </div>
            </div>

            <div class="kpi-tile is-amber">
              <div class="kpi-label">Tiến độ dự án</div>
              <div class="kpi-value">
                <span class="kpi-count" data-target="3" data-decimals="0" data-suffix=" / 4">3 / 4</span>
              </div>
              <div class="kpi-meaning">
                Hoàn thành trọn bộ lõi AI &amp; phần mềm, sẵn sàng Pha 4.
              </div>
            </div>
          </div>

          <div id="tollTwinStage" class="twin-viewport" aria-label="Mô phỏng 3D trạm thu phí 4 làn"></div>

          <div class="twin-dock">
            <div class="dock-group">
              <button type="button" class="dock-btn is-active" data-twin-preset="iso">Góc nhìn 3D</button>
              <button type="button" class="dock-btn" data-twin-preset="gantry">Camera Cổng ETC</button>
              <button type="button" class="dock-btn" data-twin-preset="side">Mặt cắt ngang</button>
              <button type="button" class="dock-btn" data-twin-preset="top">Nhìn từ trên xuống</button>
            </div>
            <div class="dock-group">
              <button type="button" class="dock-btn dock-btn-mono" id="btnTwinZoomIn" title="Phóng to">+</button>
              <button type="button" class="dock-btn dock-btn-mono" id="btnTwinZoomOut" title="Thu nhỏ">-</button>
              <button type="button" class="dock-btn is-active" id="btnTwinBoxes">Khung nhận diện: BẬT</button>
              <button type="button" class="dock-btn is-active" id="btnTwinFov">Vùng quét Camera</button>
              <button type="button" class="dock-btn" id="btnTwinPause">Tạm dừng</button>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- 3. QUANTIX INFINITE EDGE-FADED MARQUEE STRIP -->
    <div class="marquee-section" aria-label="Công nghệ cốt lõi và 6 nhóm xe">
      <div class="container">
        <div class="marquee-caption">Công nghệ cốt lõi &amp; 6 nhóm phương tiện Việt Nam được huấn luyện</div>
        <div class="marquee-viewport">
          <div class="marquee-track">
            <div class="marquee-group">{marquee_unit_html}</div>
            <div class="marquee-group" aria-hidden="true">{marquee_unit_html}</div>
          </div>
        </div>
      </div>
    </div>

    <!-- 4. AURION FULL-BLEED TWIN-ARC LUMINOUS OPTICAL HORIZON BEAM -->
    <div class="aurion-horizon-section" aria-hidden="true">
      <div class="aurion-horizon-beam">
        <svg viewBox="0 0 1440 180" preserveAspectRatio="none">
          <defs>
            <linearGradient id="aurionWaveStroke" x1="0%" y1="50%" x2="100%" y2="50%">
              <stop offset="0%" stop-color="#040712" stop-opacity="0" />
              <stop offset="16%" stop-color="#0F4C81" stop-opacity="0.72" />
              <stop offset="36%" stop-color="#38BDF8" stop-opacity="0.96" />
              <stop offset="50%" stop-color="#FFFFFF" stop-opacity="1" />
              <stop offset="64%" stop-color="#38BDF8" stop-opacity="0.96" />
              <stop offset="84%" stop-color="#0F4C81" stop-opacity="0.72" />
              <stop offset="100%" stop-color="#040712" stop-opacity="0" />
            </linearGradient>
            <radialGradient id="aurionWaistBloom" cx="50%" cy="50%" r="48%">
              <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.95" />
              <stop offset="18%" stop-color="#E0F2FE" stop-opacity="0.58" />
              <stop offset="44%" stop-color="#38BDF8" stop-opacity="0.26" />
              <stop offset="72%" stop-color="#0F4C81" stop-opacity="0.12" />
              <stop offset="100%" stop-color="#040712" stop-opacity="0" />
            </radialGradient>
            <filter id="aurionBeamGlow" x="-10%" y="-60%" width="120%" height="220%">
              <feGaussianBlur stdDeviation="8" result="glow" />
              <feMerge>
                <feMergeNode in="glow" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          <ellipse cx="720" cy="90" rx="560" ry="64" fill="url(#aurionWaistBloom)" />
          <path
            d="M 0 18 Q 720 156 1440 18"
            fill="none"
            stroke="url(#aurionWaveStroke)"
            stroke-width="2.6"
            filter="url(#aurionBeamGlow)"
          />
          <path
            d="M 0 162 Q 720 24 1440 162"
            fill="none"
            stroke="url(#aurionWaveStroke)"
            stroke-width="2.6"
            filter="url(#aurionBeamGlow)"
          />
          <line
            x1="120"
            y1="90"
            x2="1320"
            y2="90"
            stroke="url(#aurionWaveStroke)"
            stroke-width="1.4"
            opacity="0.85"
          />
        </svg>
      </div>
    </div>

    <!-- 5. PHẦN 1 — QUANTIX 5-CARD ASYMMETRIC BENTO FEATURE GRID -->
    <section id="tinh-nang" class="chapter">
      <div class="container">
        <div class="chapter-head gsap-reveal">
          {_node_pill_html("Tính Năng Cốt Lõi")}
          <h2>Giải Quyết Trọn Vẹn 5 Bài Toán Khó Tại Trạm Thu Phí</h2>
          <p class="chapter-lead">
            Thiết kế riêng cho giao thông hỗn hợp đặc thù tại Việt Nam, kết hợp AI nhận diện sâu với
            cơ chế 2 Cổng Ảo chống đếm trùng và tối ưu vận hành biên.
          </p>
        </div>

        <div class="bento-grid gsap-stagger">
          <!-- Bento Card 1: Symmetrical Orthogonal PCB Circuit + Obsidian AI Microchip Hub -->
          <article class="bento-card">
            <div class="bento-stage bento-pcb-stage" aria-label="Sơ đồ mạch AI nhận diện 6 nhóm xe Việt Nam">
              <div class="pcb-board">
                <svg class="pcb-svg" viewBox="0 0 356 196" preserveAspectRatio="none" aria-hidden="true">
                  <defs>
                    <linearGradient id="pcbPulseL" x1="100%" y1="0%" x2="0%" y2="0%">
                      <stop offset="0%" stop-color="#818CF8" />
                      <stop offset="55%" stop-color="#38BDF8" />
                      <stop offset="100%" stop-color="#F0F9FF" />
                    </linearGradient>
                    <linearGradient id="pcbPulseR" x1="0%" y1="0%" x2="100%" y2="0%">
                      <stop offset="0%" stop-color="#818CF8" />
                      <stop offset="55%" stop-color="#38BDF8" />
                      <stop offset="100%" stop-color="#F0F9FF" />
                    </linearGradient>
                    <filter id="pcbGlow" x="-25%" y="-25%" width="150%" height="150%">
                      <feGaussianBlur stdDeviation="2.4" result="blur" />
                      <feMerge>
                        <feMergeNode in="blur" />
                        <feMergeNode in="SourceGraphic" />
                      </feMerge>
                    </filter>
                  </defs>
                  <!-- Subtle secondary PCB bus hairlines -->
                  <g stroke="rgba(125, 211, 252, 0.08)" stroke-width="1" fill="none">
                    <path d="M 178 14 L 178 60" />
                    <path d="M 178 136 L 178 182" />
                    <path d="M 122 18 L 122 178" stroke-dasharray="2 5" />
                    <path d="M 234 18 L 234 178" stroke-dasharray="2 5" />
                  </g>
                  <!-- Base orthogonal PCB traces (3 left + 3 right) -->
                  <g stroke="rgba(125, 211, 252, 0.18)" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M 162 66 L 162 41 L 88 41" />
                    <path d="M 142 98 L 88 98" />
                    <path d="M 162 130 L 162 155 L 88 155" />
                    <path d="M 194 66 L 194 41 L 268 41" />
                    <path d="M 214 98 L 268 98" />
                    <path d="M 194 130 L 194 155 L 268 155" />
                  </g>
                  <!-- Micro solder-via pads at orthogonal corners -->
                  <g fill="#081124" stroke="rgba(125, 211, 252, 0.34)" stroke-width="1.2">
                    <circle cx="162" cy="41" r="2.4" />
                    <circle cx="162" cy="155" r="2.4" />
                    <circle cx="194" cy="41" r="2.4" />
                    <circle cx="194" cy="155" r="2.4" />
                  </g>
                  <!-- 6 Animated Glowing Light-Packet SVG Paths synced by motion.js -->
                  <path class="pcb-trace-flow pcb-packet" data-node="car" d="M 162 66 L 162 41 L 88 41" fill="none" stroke="url(#pcbPulseL)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" filter="url(#pcbGlow)" />
                  <path class="pcb-trace-flow pcb-packet" data-node="motorbike" d="M 146 98 L 88 98" fill="none" stroke="url(#pcbPulseL)" stroke-width="2.2" stroke-linecap="round" filter="url(#pcbGlow)" />
                  <path class="pcb-trace-flow pcb-packet" data-node="bus" d="M 162 130 L 162 155 L 88 155" fill="none" stroke="url(#pcbPulseL)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" filter="url(#pcbGlow)" />
                  <path class="pcb-trace-flow pcb-packet" data-node="truck" d="M 194 66 L 194 41 L 268 41" fill="none" stroke="url(#pcbPulseR)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" filter="url(#pcbGlow)" />
                  <path class="pcb-trace-flow pcb-packet" data-node="container" d="M 210 98 L 268 98" fill="none" stroke="url(#pcbPulseR)" stroke-width="2.2" stroke-linecap="round" filter="url(#pcbGlow)" />
                  <path class="pcb-trace-flow pcb-packet" data-node="bicycle" d="M 194 130 L 194 155 L 268 155" fill="none" stroke="url(#pcbPulseR)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" filter="url(#pcbGlow)" />
                </svg>

                <!-- Central Obsidian-Glass AI Microchip Hub -->
                <div class="pcb-chip-hub">
                  <span class="pcb-chip-ring" aria-hidden="true"></span>
                  <svg class="pcb-chip-emblem" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <path d="M12 2.5L20.5 7.4V16.6L12 21.5L3.5 16.6V7.4L12 2.5Z" stroke="#BAE6FD" stroke-width="1.5" />
                    <path d="M12 7.2L16.2 9.6V14.4L12 16.8L7.8 14.4V9.6L12 7.2Z" fill="rgba(56, 189, 248, 0.32)" stroke="#7DD3FC" stroke-width="1.2" />
                    <circle cx="12" cy="12" r="2" fill="#F0F9FF" />
                  </svg>
                  <span class="pcb-chip-code">VN-6</span>
                </div>

                <!-- 6 Clean Non-Overlapping Frosted Dark-Glass Endpoint Pills -->
                <div class="pcb-node-pill is-left row-1" data-node="car">Ô tô</div>
                <div class="pcb-node-pill is-left row-2" data-node="motorbike">Xe máy</div>
                <div class="pcb-node-pill is-left row-3" data-node="bus">Xe buýt</div>
                <div class="pcb-node-pill is-right row-1" data-node="truck">Xe tải</div>
                <div class="pcb-node-pill is-right row-2" data-node="container">Container</div>
                <div class="pcb-node-pill is-right row-3" data-node="bicycle">Xe đạp</div>
              </div>
            </div>
            <div class="bento-content">
              <h3 class="bento-title">Nhận diện 6 nhóm xe Việt Nam</h3>
              <p class="bento-copy">
                Phân loại chuẩn xác xe máy, xe đạp, ô tô/bán tải, xe buýt, xe tải đơn và tự động hợp nhất
                xe đầu kéo container dài 16m thành đúng 1 lượt xe.
              </p>
            </div>
          </article>

          <!-- Bento Card 2: Dark Radar Orbital Glass Stage + Live Two-Gate Transit Track -->
          <article class="bento-card">
            <div class="bento-stage bento-tg-stage" aria-label="Mô phỏng radar và 2 Cổng Ảo chống đếm trùng">
              <span class="tg-count-pop">+1 HỢP LỆ</span>
              <svg class="tg-svg" viewBox="0 0 360 212" preserveAspectRatio="xMidYMid meet">
                <defs>
                  <linearGradient id="tgRadarCone" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.28" />
                    <stop offset="65%" stop-color="#6366F1" stop-opacity="0.08" />
                    <stop offset="100%" stop-color="#040712" stop-opacity="0" />
                  </linearGradient>
                  <linearGradient id="tgGateEmerald" x1="0%" y1="0%" x2="0%" y2="100%">
                    <stop offset="0%" stop-color="#34D399" stop-opacity="0.1" />
                    <stop offset="50%" stop-color="#34D399" stop-opacity="0.95" />
                    <stop offset="100%" stop-color="#34D399" stop-opacity="0.1" />
                  </linearGradient>
                  <linearGradient id="tgGateCyan" x1="0%" y1="0%" x2="0%" y2="100%">
                    <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.1" />
                    <stop offset="50%" stop-color="#7DD3FC" stop-opacity="0.98" />
                    <stop offset="100%" stop-color="#38BDF8" stop-opacity="0.1" />
                  </linearGradient>
                  <radialGradient id="tgHubCore" cx="38%" cy="28%" r="68%">
                    <stop offset="0%" stop-color="#1A2E58" />
                    <stop offset="58%" stop-color="#081124" />
                    <stop offset="100%" stop-color="#040814" />
                  </radialGradient>
                  <radialGradient id="tgPulseGlow" cx="50%" cy="50%" r="50%">
                    <stop offset="0%" stop-color="#FFFFFF" stop-opacity="1" />
                    <stop offset="42%" stop-color="#7DD3FC" stop-opacity="0.92" />
                    <stop offset="100%" stop-color="#38BDF8" stop-opacity="0" />
                  </radialGradient>
                  <filter id="tgSoftGlow" x="-40%" y="-40%" width="180%" height="180%">
                    <feGaussianBlur stdDeviation="3.2" result="blur" />
                    <feMerge>
                      <feMergeNode in="blur" />
                      <feMergeNode in="SourceGraphic" />
                    </feMerge>
                  </filter>
                  <clipPath id="tgRadarClip">
                    <circle cx="180" cy="112" r="96" />
                  </clipPath>
                </defs>

                <!-- Concentric subtle orbital radar rings -->
                <g fill="none" stroke="rgba(125, 211, 252, 0.11)" stroke-width="1">
                  <circle cx="180" cy="112" r="46" />
                  <circle cx="180" cy="112" r="74" stroke-dasharray="3 5" />
                  <circle cx="180" cy="112" r="96" stroke="rgba(125, 211, 252, 0.08)" />
                </g>

                <!-- Rotating translucent radar sweep cone -->
                <g clip-path="url(#tgRadarClip)">
                  <path
                    class="tg-radar-sweep"
                    data-origin="180 112"
                    d="M 180 112 L 180 16 A 96 96 0 0 1 263 64 Z"
                    fill="url(#tgRadarCone)"
                  />
                </g>

                <!-- Horizontal Two-Gate Transit Track -->
                <line x1="20" y1="112" x2="340" y2="112" stroke="rgba(148, 163, 184, 0.18)" stroke-width="1.5" />
                <line x1="20" y1="112" x2="340" y2="112" stroke="rgba(125, 211, 252, 0.24)" stroke-width="1" stroke-dasharray="4 6" />

                <!-- Left Entry Gate (Emerald Scan Beam) -->
                <g class="tg-gate-in" data-x="86">
                  <rect class="tg-gate-flash" x="78" y="64" width="16" height="96" rx="8" fill="rgba(52, 211, 153, 0.12)" />
                  <line x1="86" y1="62" x2="86" y2="162" stroke="url(#tgGateEmerald)" stroke-width="2.6" stroke-linecap="round" filter="url(#tgSoftGlow)" />
                  <circle cx="86" cy="62" r="2.6" fill="#6EE7B7" />
                  <circle cx="86" cy="162" r="2.6" fill="#6EE7B7" />
                </g>
                <text x="86" y="48" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" letter-spacing="0.06em" fill="#6EE7B7">CỔNG VÀO</text>

                <!-- Right Exit Gate (Ice-Cyan Scan Beam) -->
                <g class="tg-gate-out" data-x="274">
                  <rect class="tg-gate-flash" x="266" y="64" width="16" height="96" rx="8" fill="rgba(56, 189, 248, 0.12)" />
                  <line x1="274" y1="62" x2="274" y2="162" stroke="url(#tgGateCyan)" stroke-width="2.6" stroke-linecap="round" filter="url(#tgSoftGlow)" />
                  <circle cx="274" cy="62" r="2.6" fill="#BAE6FD" />
                  <circle cx="274" cy="162" r="2.6" fill="#BAE6FD" />
                </g>
                <text x="274" y="48" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" letter-spacing="0.06em" fill="#BAE6FD">CỔNG RA</text>

                <!-- Center Dark Obsidian-Glass Lock Hub -->
                <g>
                  <circle cx="180" cy="112" r="34" fill="url(#tgHubCore)" stroke="rgba(186, 230, 253, 0.44)" stroke-width="1.4" />
                  <circle cx="180" cy="112" r="39" fill="none" stroke="rgba(56, 189, 248, 0.24)" stroke-width="1" stroke-dasharray="3 4" />
                  <text x="180" y="109" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="800" letter-spacing="0.05em" fill="#F0F9FF">2 CỔNG</text>
                  <text x="180" y="123" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="700" fill="#34D399">100%</text>
                </g>

                <!-- Live Animated Luminous Vehicle Core gliding Entry -> Lock -> Exit -->
                <g class="tg-vehicle-pulse" data-x="22" data-origin="22 112">
                  <circle cx="22" cy="112" r="13" fill="url(#tgPulseGlow)" opacity="0.55" />
                  <rect x="13" y="107" width="18" height="10" rx="5" fill="#E0F2FE" stroke="#FFFFFF" stroke-width="1.2" filter="url(#tgSoftGlow)" />
                  <circle cx="22" cy="112" r="2.4" fill="#0284C7" />
                </g>
              </svg>
            </div>
            <div class="bento-content">
              <h3 class="bento-title">Chống đếm trùng bằng 2 Cổng Ảo</h3>
              <p class="bento-copy">
                Khắc phục triệt để lỗi đếm lặp khi kẹt xe rung lắc trước barie. Hệ thống chỉ chốt đúng
                1 lượt khi xe đi trọn từ Cổng Vào qua Cổng Ra.
              </p>
            </div>
          </article>

          <!-- Bento Card 3: Multi-Stop Cubic Bezier Area Terrain + 4-Point Star Pin -->
          <article class="bento-card">
            <div class="bento-stage bento-growth-stage" aria-label="Biểu đồ tăng trưởng dữ liệu thật từ 3.442 lên 8.401 ảnh">
              <span class="growth-badge">+{fmt_vi_num(mean_gain_pct, 1)}% mAP</span>
              <svg class="bento-growth-svg" viewBox="0 0 340 212" preserveAspectRatio="xMidYMid meet">
                <defs>
                  <linearGradient id="sparkTerrainFill" x1="0%" y1="0%" x2="0%" y2="100%">
                    <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.38" />
                    <stop offset="48%" stop-color="#4F46E5" stop-opacity="0.18" />
                    <stop offset="100%" stop-color="#060A18" stop-opacity="0" />
                  </linearGradient>
                  <linearGradient id="sparkTerrainStroke" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" stop-color="#818CF8" />
                    <stop offset="52%" stop-color="#38BDF8" />
                    <stop offset="100%" stop-color="#E0F2FE" />
                  </linearGradient>
                  <radialGradient id="sparkStarAura" cx="50%" cy="50%" r="50%">
                    <stop offset="0%" stop-color="#E0F2FE" stop-opacity="0.62" />
                    <stop offset="50%" stop-color="#38BDF8" stop-opacity="0.22" />
                    <stop offset="100%" stop-color="#38BDF8" stop-opacity="0" />
                  </radialGradient>
                  <filter id="sparkGlow" x="-35%" y="-35%" width="170%" height="170%">
                    <feGaussianBlur stdDeviation="3.2" result="blur" />
                    <feMerge>
                      <feMergeNode in="blur" />
                      <feMergeNode in="SourceGraphic" />
                    </feMerge>
                  </filter>
                </defs>
                <!-- Subtle vertical grid hairlines & baseline -->
                <g stroke="rgba(148, 163, 184, 0.10)" stroke-width="1">
                  <line x1="44" y1="30" x2="44" y2="168" stroke-dasharray="2 4" />
                  <line x1="108" y1="30" x2="108" y2="168" stroke-dasharray="2 5" />
                  <line x1="172" y1="30" x2="172" y2="168" stroke-dasharray="2 4" />
                  <line x1="236" y1="30" x2="236" y2="168" stroke-dasharray="2 5" />
                  <line x1="296" y1="30" x2="296" y2="168" stroke="rgba(186, 230, 253, 0.26)" stroke-dasharray="2 3" />
                  <line x1="22" y1="168" x2="318" y2="168" stroke="rgba(148, 163, 184, 0.18)" />
                </g>
                <!-- Lush vertical sapphire-indigo-to-transparent terrain fill -->
                <path d="M 44 132 C 92 124, 130 112, 172 96 C 216 79, 254 60, 296 48 L 296 168 L 44 168 Z" fill="url(#sparkTerrainFill)" />
                <!-- Base smooth cubic Bezier curve -->
                <path d="M 44 132 C 92 124, 130 112, 172 96 C 216 79, 254 60, 296 48" fill="none" stroke="url(#sparkTerrainStroke)" stroke-width="2.4" stroke-linecap="round" />
                <!-- Animated shimmer overlay path wired by motion.js -->
                <path class="spark-line-glow" d="M 44 132 C 92 124, 130 112, 172 96 C 216 79, 254 60, 296 48" fill="none" stroke="#F0F9FF" stroke-width="3" stroke-linecap="round" filter="url(#sparkGlow)" />
                <!-- Traveling luminous tracer along curve -->
                <circle class="spark-tracer" cx="44" cy="132" r="3.4" fill="#FFFFFF" filter="url(#sparkGlow)" />
                <!-- Glowing data nodes at P1, P2, P3 -->
                <circle class="spark-dot" cx="44" cy="132" r="4" fill="#081124" stroke="#818CF8" stroke-width="2.2" />
                <circle class="spark-dot" cx="172" cy="96" r="4.4" fill="#081124" stroke="#38BDF8" stroke-width="2.2" />
                <circle class="spark-dot" cx="296" cy="48" r="4.8" fill="#E0F2FE" stroke="#FFFFFF" stroke-width="2" />
                <!-- Radiating 4-point star-pin with soft aura glow at peak (P3) -->
                <circle cx="296" cy="48" r="20" fill="url(#sparkStarAura)" />
                <path
                  class="spark-star-pin"
                  data-origin="296 48"
                  d="M 296 34 Q 296 48 310 48 Q 296 48 296 62 Q 296 48 282 48 Q 296 48 296 34 Z"
                  fill="#FFFFFF"
                  filter="url(#sparkGlow)"
                />
                <!-- Neat monospace footer ticks -->
                <g font-family="JetBrains Mono, monospace" text-anchor="middle">
                  <text x="44" y="184" fill="#94A3B8" font-size="9.5" font-weight="600">P1 · {fmt_int(p1_imgs)}</text>
                  <text x="172" y="184" fill="#BAE6FD" font-size="9.5" font-weight="700">P2 · {fmt_int(p2_imgs)}</text>
                  <text x="296" y="184" fill="#FFFFFF" font-size="10" font-weight="800">P3 · {fmt_int(p3_imgs)}</text>
                </g>
              </svg>
            </div>
            <div class="bento-content">
              <h3 class="bento-title">Dữ liệu thật {fmt_int(total_images)} ảnh sạch 100%</h3>
              <p class="bento-copy">
                Tổng hợp {fmt_int(total_boxes)} khung nhãn xe từ {dataset['source_datasets_count']} nguồn giao thông thật,
                tách biệt hoàn toàn tập học và tập kiểm tra không trùng lặp.
              </p>
            </div>
          </article>

          <!-- Bento Card 4 (Wide): Laser Baseline + 24 Symmetric Spectrum Bars + Obsidian Ring Hub -->
          <article class="bento-card is-wide bento-wave-card">
            <div class="bento-stage bento-wave-stage" aria-label="Tốc độ suy luận biên OpenVINO CPU 26,22 FPS">
              <div class="wave-meta-strip">
                <span class="wave-meta-left">OpenVINO CPU · {fmt_vi_num(df['onnx_mb'])} MB</span>
                <span class="wave-meta-pill">Miễn phí bản quyền</span>
              </div>
              <div class="wave-spectrum-arena">
                <div class="wave-laser-baseline" aria-hidden="true"></div>
                <div class="wave-bars-wing" aria-hidden="true">
                  {wave_bars_left_html}
                </div>
                <div class="wave-core-hub">
                  <span class="wave-core-ring" aria-hidden="true"></span>
                  <span class="wave-core-val">{fmt_vi_num(df['cpu_openvino_fps'])}</span>
                  <span class="wave-core-unit">FPS CPU</span>
                </div>
                <div class="wave-bars-wing" aria-hidden="true">
                  {wave_bars_right_html}
                </div>
              </div>
            </div>
            <div class="bento-content">
              <h3 class="bento-title">Tốc độ biên vượt trội trên cả CPU phổ thông lẫn máy chủ GPU</h3>
              <p class="bento-copy">
                Tối ưu OpenVINO giúp {esc(df['display_name'])} đạt {fmt_vi_num(df['cpu_openvino_fps'])} FPS trực tiếp trên máy tính trạm không cần card rời,
                trong khi {esc(rf['display_name'])} đạt {fmt_vi_num(rf['gpu_fps'])} FPS trên máy chủ GPU.
              </p>
            </div>
          </article>

          <!-- Bento Card 5 (Wide): 5-Column Interactive Quantix Luminous Bar Showcase -->
          <article class="bento-card is-wide">
            <div class="bento-stage quantix-bars-stage" aria-label="So sánh độ chính xác mAP@50 giữa 4 mô hình AI và mốc Pha 2">
              {"".join(quantix_bars_html_parts)}
            </div>
            <div class="bento-content">
              <h3 class="bento-title">Độ chính xác dẫn đầu &amp; minh bạch giữa 4 mô hình AI</h3>
              <p class="bento-copy">
                {esc(rt['display_name'])} đứng đầu bảng với {fmt_vi_pct(rt['golden_map50'])} độ chính xác tổng thể
                và {fmt_vi_num(rt_container_pct, 1)}% trên đầu kéo container, tăng trưởng đồng loạt trên cả 4 kiến trúc.
              </p>
            </div>
          </article>
        </div>

        <!-- Featured Interactive 1-Line vs Two-Gate Live Simulator -->
        <div class="sim-card gsap-reveal">
          <div class="sim-head">
            <div>
              <h3>Thử Nghiệm Trực Tiếp: Vì Sao 2 Cổng Ảo Không Đếm Nhầm?</h3>
              <p>
                Bấm chọn 2 nút tình huống bên dưới để quan sát trực tiếp sự khác biệt giữa cách đếm 1 vạch cũ và 2 Cổng Ảo mới.
              </p>
            </div>
            <span class="badge badge-emerald">Đếm chuẩn xác 100%</span>
          </div>
          <div id="two-gate-sim"></div>
        </div>
      </div>
    </section>

    <!-- 6. PHẦN 2 — DỮ LIỆU HUẤN LUYỆN & CHẤT LƯỢNG THỰC TẾ -->
    <section id="du-lieu" class="chapter">
      <div class="container">
        <div class="chapter-head gsap-reveal">
          {_node_pill_html("Dữ Liệu Huấn Luyện")}
          <h2>{fmt_int(total_images)} Ảnh Thật &amp; Đánh Giá Chất Lượng Trung Thực</h2>
          <p class="chapter-lead">
            Dữ liệu được tổng hợp từ {dataset['source_datasets_count']} bộ ảnh giao thông thực tế với {fmt_int(total_boxes)} khung nhãn xe,
            tách riêng hoàn toàn tập học và tập kiểm tra để phản ánh đúng năng lực ngoài hiện trường.
          </p>
        </div>

        <div class="chart-stack">
          <div class="chart-card gsap-reveal">
            <h3 class="chart-title">Biểu đồ 1: {fmt_int(total_images)} ảnh thật được lấy từ những nguồn nào?</h3>
            <div class="takeaway-banner">
              <strong>Điểm nổi bật:</strong> Ảnh đường phố và camera giao thông chiếm {fmt_vi_num(street_cctv_pct, 1)}%;
              ảnh góc bay trên cao được khống chế chặt ở mức {fmt_vi_num(visdrone_pct, 1)}% để không lệch góc nhìn trạm thu phí.
            </div>
            <div class="chart-canvas-wrap">
              <canvas id="chartDataSources"></canvas>
            </div>
          </div>

          <div class="grid-2 gsap-stagger">
            <div class="chart-card">
              <h3 class="chart-title">Biểu đồ 2: Số lượng mẫu huấn luyện của 6 loại xe Việt Nam</h3>
              <div class="takeaway-banner is-amber">
                <strong>Điểm nổi bật:</strong> Ô tô ({fmt_int(dataset['per_class_boxes']['car'])} mẫu) và xe buýt
                ({fmt_int(dataset['per_class_boxes']['bus'])} mẫu) rất dồi dào; xe máy và xe đạp sẽ bổ sung thêm ở Pha 4.
              </div>
              <div class="chart-canvas-wrap is-tall">
                <canvas id="chartClassBalance"></canvas>
              </div>
            </div>

            <div class="chart-card">
              <h3 class="chart-title">Biểu đồ 3: Mức độ bao phủ 5 điều kiện thời tiết &amp; giờ cao điểm</h3>
              <div class="takeaway-banner is-emerald">
                <strong>Điểm nổi bật:</strong> Ảnh mưa phản quang ({fmt_vi_num(rain_pct, 1)}%) và ban ngày ({fmt_vi_num(day_pct, 1)}%)
                chiếm tỷ trọng lớn; mọi mô hình được chấm điểm công bằng trên bộ kiểm tra chia đều 20% mỗi điều kiện.
              </div>
              <div class="chart-canvas-wrap is-tall">
                <canvas id="chartStrata"></canvas>
              </div>
            </div>
          </div>
        </div>

        <!-- Compact 2-Column Reality Check Glass Card -->
        <div class="reality-card gsap-reveal">
          <div class="reality-col">
            <span class="badge badge-emerald">Điểm đã làm rất tốt</span>
            <h3>Vững chắc với xe lớn &amp; kiểm soát dữ liệu sạch 100%</h3>
            <ul class="clean-list">
              <li>Tổng cộng {fmt_int(total_images)} ảnh thật và {fmt_int(total_boxes)} khung xe, hoàn toàn không bị lặp ảnh giữa tập học và tập kiểm tra.</li>
              <li>Nhận diện xe lớn rất chuẩn xác: đầu kéo container đạt {fmt_vi_num(df_container_pct, 1)}% đến {fmt_vi_num(rt_container_pct, 1)}%, xe buýt và ô tô đạt 60% đến 72%.</li>
              <li>Giảm tỷ lệ ảnh góc bay xuống {fmt_vi_num(visdrone_pct, 2)}% giúp độ chính xác trung bình cả 4 mô hình tăng vọt +{fmt_vi_num(mean_gain_pct, 2)}% so với Pha 2.</li>
            </ul>
          </div>
          <div class="reality-col">
            <span class="badge badge-amber">Cần bổ sung khi gắn camera trạm ở Pha 4</span>
            <h3>Thu hẹp khoảng cách thực tế tại đúng làn thu phí</h3>
            <ul class="clean-list">
              <li>Xe máy và xe đạp ở xa có kích thước rất nhỏ nên độ nhận diện còn thấp ({fmt_vi_num(df_moto_pct, 1)}% đến {fmt_vi_num(rt_moto_pct, 1)}% với xe máy).</li>
              <li>Các bộ ảnh công khai chưa có đúng góc camera cố định tại barie thu phí Việt Nam với đèn pha chói ban đêm.</li>
              <li>Giải pháp Pha 4: trích xuất 500 đến 2.000 ảnh từ chính camera trạm của công ty để tinh chỉnh riêng cho từng làn.</li>
            </ul>
          </div>
        </div>
      </div>
    </section>

    <!-- 7. PHẦN 3 — KẾT QUẢ THỬ NGHIỆM 4 MÔ HÌNH AI -->
    <section id="ket-qua" class="chapter">
      <div class="container">
        <div class="chapter-head gsap-reveal">
          {_node_pill_html("Kết Quả 4 Mô Hình AI")}
          <h2>Chọn Mô Hình Tối Ưu Cho Từng Hạ Tầng Trạm Thu Phí</h2>
          <p class="chapter-lead">
            Mở rộng dữ liệu lên {fmt_int(total_images)} ảnh giúp cả 4 mô hình tăng trung bình
            <strong>+{fmt_vi_num(mean_gain_pct, 2)}%</strong> độ chính xác. Hai phương án dưới đây đáp ứng
            trọn vẹn cả trạm có máy chủ GPU lẫn máy tính CPU phổ thông.
          </p>
        </div>

        <!-- 2 Aurion-Style Stacked Horizontal Luminous Cards -->
        <div class="aurion-stack gsap-stagger">
          <article class="aurion-card">
            <div class="aurion-thumb">
              <span class="badge badge-sky" style="align-self:flex-start;">Trạm máy chủ GPU</span>
              <div class="aurion-mini-ui">
                <div class="aurion-mini-top">
                  <span>{esc(rt['display_name'])} · #1</span>
                  <span style="color:#6EE7B7;">+{fmt_vi_num(rt_gain_pct, 1)}%</span>
                </div>
                <div class="aurion-mini-val">{fmt_vi_pct(rt['golden_map50'])}</div>
                <div class="aurion-mini-bar"><span style="width: 92%;"></span></div>
                <div class="aurion-mini-foot">
                  <span>Container {fmt_vi_num(rt_container_pct, 1)}%</span>
                  <span>{esc(rt['license'])}</span>
                </div>
              </div>
            </div>
            <div class="aurion-body">
              <span class="badge badge-sky">Khuyến nghị #1 cho trạm có GPU</span>
              <h3>Trạm có GPU: Chọn {esc(rt['display_name'])} (hoặc {esc(rf['display_name'])})</h3>
              <p>
                {esc(rt['display_name'])} dẫn đầu độ chính xác toàn diện ({fmt_vi_pct(rt['golden_map50'])},
                đầu kéo container đạt {fmt_vi_num(rt_container_pct, 1)}%) với giấy phép mở {esc(rt['license'])} miễn phí thương mại.
                Nếu cần tốc độ GPU cao hơn, chọn {esc(rf['display_name'])} ({fmt_vi_num(rf['gpu_fps'])} FPS GPU, cùng giấy phép miễn phí).
              </p>
              <div class="aurion-metrics">
                <span class="aurion-metric-pill">Chính xác {fmt_vi_pct(rt['golden_map50'])}</span>
                <span class="aurion-metric-pill">Container {fmt_vi_num(rt_container_pct, 1)}%</span>
                <span class="aurion-metric-pill">RF-DETR {fmt_vi_num(rf['gpu_fps'])} FPS GPU</span>
                <span class="aurion-metric-pill">Bản quyền thương mại $0</span>
              </div>
              <button type="button" class="aurion-cta-pill" data-focus-pareto="rt_detr_v2">Xem trong 3D -></button>
            </div>
          </article>

          <article class="aurion-card">
            <div class="aurion-thumb is-emerald-flare">
              <span class="badge badge-emerald" style="align-self:flex-start;">Máy tính CPU biên</span>
              <div class="aurion-mini-ui">
                <div class="aurion-mini-top">
                  <span>{esc(df['display_name'])} / {esc(yo['display_name'])} · CPU</span>
                  <span style="color:#6EE7B7;">{fmt_vi_num(df['onnx_mb'])} MB</span>
                </div>
                <div class="aurion-mini-val">{fmt_vi_num(df['cpu_openvino_fps'])} FPS</div>
                <div class="aurion-mini-bar is-emerald"><span style="width: 84%;"></span></div>
                <div class="aurion-mini-foot">
                  <span>YOLO26 {fmt_vi_num(yo['cpu_openvino_fps'])} FPS nội bộ</span>
                  <span>{esc(df['license'])}</span>
                </div>
              </div>
            </div>
            <div class="aurion-body">
              <span class="badge badge-emerald">Khuyến nghị máy tính trạm thường CPU</span>
              <h3>Máy tính CPU: Chọn {esc(df['display_name'])} (hoặc {esc(yo['display_name'])} nội bộ)</h3>
              <p>
                {esc(df['display_name'])} chạy mượt {fmt_vi_num(df['cpu_openvino_fps'])} FPS trực tiếp trên CPU không cần card đồ họa rời,
                gọn nhẹ chỉ {fmt_vi_num(df['onnx_mb'])} MB và miễn phí thương mại ({esc(df['license'])}).
                {esc(yo['display_name'])} đạt tốc độ tối đa {fmt_vi_num(yo['cpu_openvino_fps'])} FPS CPU, phù hợp thử nghiệm nội bộ.
              </p>
              <div class="aurion-metrics">
                <span class="aurion-metric-pill">D-FINE {fmt_vi_num(df['cpu_openvino_fps'])} FPS CPU</span>
                <span class="aurion-metric-pill">Siêu nhẹ {fmt_vi_num(df['onnx_mb'])} MB</span>
                <span class="aurion-metric-pill">YOLO26 {fmt_vi_num(yo['cpu_openvino_fps'])} FPS nội bộ</span>
                <span class="aurion-metric-pill">Không cần GPU rời</span>
              </div>
              <button type="button" class="aurion-cta-pill" data-focus-pareto="d_fine">Xem trong 3D -></button>
            </div>
          </article>
        </div>

        <!-- 3 Luminous Interactive Chart.js Cards -->
        <div class="chart-stack">
          <div class="chart-card gsap-reveal">
            <h3 class="chart-title">Biểu đồ 4: AI cải thiện độ chính xác thế nào qua 3 giai đoạn?</h3>
            <div class="takeaway-banner is-emerald">
              <strong>Điểm nổi bật:</strong> Khi nâng dữ liệu từ {fmt_int(p1_imgs)} lên {fmt_int(p3_imgs)} ảnh thật,
              cả 4 mô hình đều tăng trưởng mạnh từ +{fmt_vi_num(rt_gain_pct, 1)}% đến +{fmt_vi_num(yo_gain_pct, 1)}% (trung bình +{fmt_vi_num(mean_gain_pct, 2)}%).
            </div>
            <div class="chart-canvas-wrap">
              <canvas id="chartPhaseGrowth"></canvas>
            </div>
          </div>

          <div class="grid-2 gsap-stagger">
            <div class="chart-card">
              <h3 class="chart-title">Biểu đồ 5: Độ chính xác nhận diện theo từng loại xe (Container đạt {fmt_vi_num(rt_container_pct, 1)}%)</h3>
              <div class="takeaway-banner">
                <strong>Điểm nổi bật:</strong> Đầu kéo container, xe buýt và ô tô nhận diện rất sắc nét; xe máy và xe đạp là trọng tâm nâng cấp ở Pha 4.
              </div>
              <div class="chart-canvas-wrap is-tall">
                <canvas id="chartPerClassAP"></canvas>
              </div>
            </div>

            <div class="chart-card">
              <h3 class="chart-title">Biểu đồ 6: Độ ổn định trong 5 điều kiện thời tiết &amp; mật độ xe</h3>
              <div class="takeaway-banner">
                <strong>Điểm nổi bật:</strong> Hệ thống giữ độ ổn định cao nhất trên cao tốc ({fmt_vi_num(best_high_speed_f1, 1)}%),
                ban đêm chói đèn ({fmt_vi_num(best_night_f1, 1)}%) và mưa phản quang ({fmt_vi_num(best_rain_f1, 1)}%).
              </div>
              <div class="chart-canvas-wrap is-tall">
                <canvas id="chartWeatherRadar"></canvas>
              </div>
            </div>
          </div>
        </div>

        <!-- Luminous 3D Pareto Model Comparison Cube + Synced Glass Inspector -->
        <div class="pareto-card gsap-reveal" id="paretoCard">
          <div class="pareto-bar">
            <div class="chip-row" id="paretoChipRow">
              {"".join(model_chips_html)}
            </div>
            <button type="button" class="dock-btn" id="btnParetoReset">Đặt lại góc nhìn 3D</button>
          </div>

          <div class="pareto-split">
            <div id="pareto-stage" class="pareto-viewport" aria-label="Không gian 3D so sánh 4 mô hình AI"></div>
            <aside class="pareto-inspector" id="modelInspector" aria-live="polite">
              <div class="insp-top">
                <span class="badge badge-indigo" id="inspFamily">Hybrid-DETR</span>
                <span id="inspLicenseBadge"></span>
              </div>
              <h3 style="font-size: 24px; font-weight: 800;" id="inspName">{esc(rt['display_name'])}</h3>
              <div class="badge badge-sky" style="align-self: flex-start;" id="inspTier"></div>
              <p class="insp-copy" id="inspPlainSummary"></p>
              <div class="insp-grid">
                <div class="insp-stat">
                  <div class="insp-stat-k">Độ chính xác chung</div>
                  <div class="insp-stat-v txt-sky" id="inspMap50">{fmt_vi_pct(rt['golden_map50'])}</div>
                </div>
                <div class="insp-stat">
                  <div class="insp-stat-k">Tốc độ CPU tại trạm</div>
                  <div class="insp-stat-v txt-emerald" id="inspCpuFps">{fmt_vi_num(rt['cpu_openvino_fps'])} FPS</div>
                </div>
                <div class="insp-stat">
                  <div class="insp-stat-k">Tốc độ máy chủ GPU</div>
                  <div class="insp-stat-v" id="inspGpuFps">{fmt_vi_num(rt['gpu_fps'])} FPS</div>
                </div>
                <div class="insp-stat">
                  <div class="insp-stat-k">Dung lượng mô hình</div>
                  <div class="insp-stat-v" id="inspOnnxMb">{fmt_vi_num(rt['onnx_mb'])} MB</div>
                </div>
                <div class="insp-stat">
                  <div class="insp-stat-k">Nhận diện Container</div>
                  <div class="insp-stat-v txt-emerald" id="inspContainerAp">{fmt_vi_num(rt_container_pct, 1)}%</div>
                </div>
                <div class="insp-stat">
                  <div class="insp-stat-k">Điểm tổng hợp</div>
                  <div class="insp-stat-v" id="inspScore">{fmt_vi_num(rt['scorecard']['total_score'])}/100</div>
                </div>
              </div>
            </aside>
          </div>
        </div>
      </div>
    </section>

    <!-- 8. PHẦN 4 — TIẾN ĐỘ 4 GIAI ĐOẠN & BƯỚC TIẾP THEO PHA 4 -->
    <section id="lo-trinh" class="chapter">
      <div class="container">
        <div class="chapter-head gsap-reveal">
          {_node_pill_html("Tiến Độ & Lộ Trình")}
          <h2>Hành Trình 4 Giai Đoạn &amp; Kế Hoạch Triển Khai Camera Thật</h2>
          <p class="chapter-lead">
            Dự án đã hoàn thành 3 trên 4 giai đoạn theo đúng lộ trình. Bước tiếp theo tập trung kết nối
            camera trực tiếp tại làn thu phí và tinh chỉnh riêng theo góc máy thực tế.
          </p>
        </div>

        <!-- 4-Stage Luminous Horizontal Timeline -->
        <div class="stage-track gsap-stagger">
          <article class="stage-card">
            <span class="badge badge-emerald" style="align-self: flex-start;">Hoàn thành</span>
            <h3 class="stage-title">Giai đoạn 1</h3>
            <p class="stage-copy">
              Xây dựng nền tảng phần mềm lõi, thuật toán 2 Cổng Ảo và huấn luyện thử nghiệm trên {fmt_int(p1_imgs)} ảnh thật đầu tiên.
            </p>
          </article>

          <article class="stage-card">
            <span class="badge badge-emerald" style="align-self: flex-start;">Hoàn thành</span>
            <h3 class="stage-title">Giai đoạn 2</h3>
            <p class="stage-copy">
              Mở rộng lên {fmt_int(p2_imgs)} ảnh thật, hoàn tất kiểm tra chịu tải, bảo mật 7 lớp kèm làm mờ biển số và đóng gói triển khai.
            </p>
          </article>

          <article class="stage-card is-current">
            <span class="badge badge-sky" style="align-self: flex-start;">Hoàn thành · Hiện tại</span>
            <h3 class="stage-title">Giai đoạn 3 ({esc(project['current_version'])})</h3>
            <p class="stage-copy">
              Nâng lên {fmt_int(p3_imgs)} ảnh thật, giúp cả 4 mô hình tăng +{fmt_vi_num(mean_gain_pct, 2)}% độ chính xác và nâng cấp giao diện điều hành.
            </p>
          </article>

          <article class="stage-card is-next">
            <span class="badge badge-amber" style="align-self: flex-start;">Camera Realtime · Tiếp theo</span>
            <h3 class="stage-title">Giai đoạn 4</h3>
            <p class="stage-copy">
              Kết nối camera thật tại làn thu phí, chụp ảnh bằng chứng đối soát và bật cảnh báo vận hành tức thời.
            </p>
          </article>
        </div>

        <!-- Pha 4 4-Feature Glass Cards -->
        <div class="phase4-card gsap-reveal">
          <div class="phase4-head">
            <h3>Kế Hoạch Triển Khai Giai Đoạn 4 (Camera Giám Sát Thời Gian Thực)</h3>
            <span class="badge badge-sky">4 Hạng Mục Trọng Tâm</span>
          </div>
          <div class="grid-2">
            <div class="p4-feature">
              <div class="p4-feature-title">1. Kết nối Camera thật tự nối lại khi rớt mạng</div>
              <p class="p4-feature-copy">
                Đọc luồng hình ảnh trực tiếp từ camera tại làn thu phí và tự động khôi phục kết nối ngay khi đường truyền gián đoạn.
              </p>
            </div>

            <div class="p4-feature">
              <div class="p4-feature-title">2. Chụp ảnh bằng chứng từng xe qua cổng</div>
              <p class="p4-feature-copy">
                Tự động lưu ảnh chụp khoảnh khắc xe đi qua cổng kèm giờ, tên làn và loại phương tiện để phục vụ đối soát doanh thu.
              </p>
            </div>

            <div class="p4-feature">
              <div class="p4-feature-title">3. Gửi cảnh báo tức thời qua Web &amp; Telegram</div>
              <p class="p4-feature-copy">
                Thông báo ngay trên bảng điều khiển và điện thoại quản lý khi phát hiện ùn tắc kéo dài, xe container quá khổ hoặc mất tín hiệu.
              </p>
            </div>

            <div class="p4-feature">
              <div class="p4-feature-title">4. Tối ưu chạy mượt ngay trên CPU trạm</div>
              <p class="p4-feature-copy">
                Hoàn thiện bộ tăng tốc suy luận để máy tính trạm thông thường chạy ổn định ở tốc độ cao mà không cần mua card đồ họa rời.
              </p>
            </div>
          </div>
        </div>

        <!-- 4 Clean Emerald Trust Pills -->
        <div class="trust-strip gsap-stagger">
          <div class="trust-pill">
            <div class="trust-pill-title">Kiểm thử tự động đạt 100%</div>
            <div class="trust-pill-sub">Toàn bộ {qa['pytest_passed']}/{total_tests} kịch bản kiểm tra đều vượt qua</div>
          </div>
          <div class="trust-pill">
            <div class="trust-pill-title">{total_vulns} lỗ hổng bảo mật</div>
            <div class="trust-pill-sub">Đã rà quét an toàn {qa['pip_audit_packages_scanned']} thư viện thành phần</div>
          </div>
          <div class="trust-pill">
            <div class="trust-pill-title">{onnx_ready}/{total_models} trọng số sẵn sàng</div>
            <div class="trust-pill-sub">Đã đóng gói gọn nhẹ, sẵn sàng chạy tại trạm</div>
          </div>
          <div class="trust-pill">
            <div class="trust-pill-title">Chịu tải ổn định không trùng lượt</div>
            <div class="trust-pill-sub">Thử tải {load_threads} luồng đồng thời ghi nhận {load_test['error_count']} lỗi</div>
          </div>
        </div>
      </div>
    </section>

    <!-- 9. PHỤ LỤC KỸ THUẬT THU GỌN (COLLAPSED BY DEFAULT) -->
    <section class="appendix-section">
      <div class="container">
        <details class="appendix-drawer" id="technicalAppendix">
          <summary>
            <span>Phụ Lục Kỹ Thuật Chi Tiết: 4 Biểu Đồ Gốc &amp; Bảng Thông Số 4 Mô Hình</span>
            <span class="badge badge-slate appendix-state-closed">Thu gọn mặc định · Bấm để mở rộng</span>
            <span class="badge badge-sky appendix-state-open">Đang mở · Bấm để thu gọn</span>
          </summary>
          <div class="appendix-body">
            <div>
              <div class="appendix-subhead">A. 4 Biểu Đồ Phân Tích Gốc Độ Phân Giải Cao (Bấm vào từng ảnh để phóng to)</div>
              <div class="png-grid">
                {"".join(png_cards_html)}
              </div>
            </div>

            <div>
              <div class="appendix-subhead">B. Bảng Thông Số Kỹ Thuật Đầy Đủ Của 4 Mô Hình AI</div>
              <div class="table-wrap">
                <table class="data-table">
                  <thead>
                    <tr>
                      <th>Mô hình AI</th>
                      <th class="num">Độ chính xác (P2 -> P3)</th>
                      <th class="num">Tăng trưởng</th>
                      <th class="num">Tốc độ GPU</th>
                      <th class="num">Tốc độ CPU</th>
                      <th class="num">Dung lượng</th>
                      <th>Bản quyền</th>
                      <th class="num">Điểm</th>
                      <th>Vai trò khuyến nghị</th>
                    </tr>
                  </thead>
                  <tbody>
                    {"".join(bench_rows_html)}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </details>
      </div>
    </section>

    <footer class="site-footer">
      <div class="container footer-inner">
        <div>
          <strong>Hệ Thống AI Đếm &amp; Phân Loại Phương Tiện Trạm Thu Phí Việt Nam</strong>
        </div>
        <div>
          Phiên bản {esc(project['current_version'])} · Ngày {esc(vm['report_date_vi'])}
        </div>
      </div>
    </footer>
  </main>

  <!-- Dark Frosted Lightbox Modal -->
  <div id="chartLightbox" class="lightbox-modal" role="dialog" aria-modal="true" aria-label="Phóng to biểu đồ">
    <div class="lightbox-box">
      <div class="lightbox-top">
        <strong id="lightboxCaption" style="font-size: 15px;"></strong>
        <button type="button" class="dock-btn" id="btnCloseLightbox">Đóng (Esc)</button>
      </div>
      <div class="lightbox-img-wrap">
        <img id="lightboxImg" src="" alt="" />
      </div>
    </div>
  </div>

  <!-- Embedded Offline Showcase Bundle (Three.js + GSAP + Lenis + Chart.js) -->
  <script>
{showcase_bundle_js}
  </script>

  <!-- Page Controller -->
  <script>
    (function () {{
      const FACTS_FOR_CHARTS = {safe_json_for_script(charts_facts_payload)};
      const PARETO_MODELS = {safe_json_for_script(pareto_models_payload)};

      function escapeHtml(str) {{
        return String(str == null ? '' : str)
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;');
      }}

      function fmtVi(num, decimals) {{
        return Number(num || 0).toFixed(decimals).replace('.', ',');
      }}

      function renderLicenseBadge(lic) {{
        const up = String(lic || '').toUpperCase();
        let cls = 'badge badge-slate';
        let label = lic || '';
        if (up.includes('AGPL')) {{
          cls = 'badge badge-amber';
          label = lic + ' (Nội bộ)';
        }} else if (up.includes('APACHE') || up.includes('MIT') || up.includes('BSD')) {{
          cls = 'badge badge-emerald';
          label = lic + ' (Thương mại $0)';
        }}
        return '<span class="' + cls + '">' + escapeHtml(label) + '</span>';
      }}

      function initLightbox() {{
        const modal = document.getElementById('chartLightbox');
        const imgEl = document.getElementById('lightboxImg');
        const capEl = document.getElementById('lightboxCaption');
        const closeBtn = document.getElementById('btnCloseLightbox');
        if (!modal || !imgEl || !capEl || !closeBtn) return;

        function closeModal() {{
          modal.classList.remove('is-open');
        }}

        document.querySelectorAll('.png-card').forEach(function (card) {{
          const cardImg = card.querySelector('img');
          if (!cardImg) return;
          card.querySelectorAll('.png-trigger, .png-zoom-pill').forEach(function (btn) {{
            btn.addEventListener('click', function () {{
              imgEl.src = cardImg.getAttribute('src') || '';
              capEl.textContent = btn.getAttribute('data-lightbox-caption') || cardImg.getAttribute('alt') || '';
              modal.classList.add('is-open');
            }});
          }});
        }});

        closeBtn.addEventListener('click', closeModal);
        modal.addEventListener('click', function (ev) {{
          if (ev.target === modal) closeModal();
        }});
        document.addEventListener('keydown', function (ev) {{
          if (ev.key === 'Escape') closeModal();
        }});
      }}

      function bootShowcase() {{
        initLightbox();

        const api = window.VNTraffic3D;
        if (!api) return;

        // 1. Mount Luminous 3D Toll Plaza Digital Twin
        const twinEl = document.getElementById('tollTwinStage');
        if (twinEl && typeof api.mountTollTwin3D === 'function') {{
          const hudIn = document.getElementById('hudIn');
          const hudOut = document.getElementById('hudOut');
          const hudTracks = document.getElementById('hudTracks');
          const hudFps = document.getElementById('hudFps');
          const hudEvent = document.getElementById('hudEvent');

          const twinCtrl = api.mountTollTwin3D(twinEl, {{
            onUpdate: function (hud) {{
              if (hudIn) hudIn.textContent = String(hud.inCount);
              if (hudOut) hudOut.textContent = String(hud.outCount);
              if (hudTracks) hudTracks.textContent = String(hud.activeTracks);
              if (hudFps) hudFps.textContent = String(hud.fps);
              if (hudEvent) hudEvent.textContent = String(hud.lastEvent);
            }}
          }});

          const presetBtns = Array.from(document.querySelectorAll('[data-twin-preset]'));
          presetBtns.forEach(function (btn) {{
            btn.addEventListener('click', function () {{
              const preset = btn.getAttribute('data-twin-preset') || 'iso';
              presetBtns.forEach(function (b) {{
                b.classList.toggle('is-active', b === btn);
              }});
              twinCtrl.setPreset(preset);
            }});
          }});

          const btnZoomIn = document.getElementById('btnTwinZoomIn');
          const btnZoomOut = document.getElementById('btnTwinZoomOut');
          const btnBoxes = document.getElementById('btnTwinBoxes');
          const btnFov = document.getElementById('btnTwinFov');
          const btnPause = document.getElementById('btnTwinPause');

          if (btnZoomIn) btnZoomIn.addEventListener('click', function () {{ twinCtrl.zoom(-1); }});
          if (btnZoomOut) btnZoomOut.addEventListener('click', function () {{ twinCtrl.zoom(1); }});
          if (btnBoxes) {{
            btnBoxes.addEventListener('click', function () {{
              const visible = twinCtrl.toggleBoxes();
              btnBoxes.classList.toggle('is-active', visible);
              btnBoxes.textContent = visible ? 'Khung nhận diện: BẬT' : 'Khung nhận diện: TẮT';
            }});
          }}
          if (btnFov) {{
            btnFov.addEventListener('click', function () {{
              const visible = twinCtrl.toggleFov();
              btnFov.classList.toggle('is-active', visible);
            }});
          }}
          if (btnPause) {{
            btnPause.addEventListener('click', function () {{
              const paused = twinCtrl.togglePause();
              btnPause.classList.toggle('is-active', paused);
              btnPause.textContent = paused ? 'Chạy tiếp' : 'Tạm dừng';
            }});
          }}
        }}

        // 2. Mount Interactive 1-Line vs Two-Gate Simulator
        const simEl = document.getElementById('two-gate-sim');
        if (simEl && typeof api.mountTwoGateSim === 'function') {{
          api.mountTwoGateSim(simEl);
        }}

        // 3. Mount 6 Interactive Luminous Chart.js Charts
        if (typeof api.mountAnalyticsCharts === 'function') {{
          api.mountAnalyticsCharts(FACTS_FOR_CHARTS);
        }}

        // 4. Mount Luminous 3D Model Comparison Cube + Synced Glass Inspector
        const paretoEl = document.getElementById('pareto-stage');
        const paretoCardEl = document.getElementById('paretoCard') || paretoEl;
        const chipRow = document.getElementById('paretoChipRow');
        const chipBtns = chipRow ? Array.from(chipRow.querySelectorAll('.model-chip[data-model-key]')) : [];
        let paretoCtrl = null;

        function updateModelInspector(rawModel) {{
          const m = PARETO_MODELS.find(function (x) {{
            return x.model_key === (rawModel && rawModel.model_key);
          }}) || PARETO_MODELS[0];
          if (!m) return;

          chipBtns.forEach(function (btn) {{
            btn.classList.toggle('is-active', btn.getAttribute('data-model-key') === m.model_key);
          }});

          const setTxt = function (id, val) {{
            const el = document.getElementById(id);
            if (el) el.textContent = val;
          }};
          setTxt('inspFamily', m.family);
          setTxt('inspName', m.display_name);
          setTxt('inspTier', m.tier);
          setTxt('inspPlainSummary', m.plain_summary);
          setTxt('inspMap50', fmtVi(m.map50, 2) + '% (+' + fmtVi(m.delta_rel_pct, 1) + '%)');
          setTxt('inspCpuFps', fmtVi(m.cpu_openvino_fps, 2) + ' FPS');
          setTxt('inspGpuFps', fmtVi(m.gpu_fps, 2) + ' FPS');
          setTxt('inspOnnxMb', fmtVi(m.onnx_size_mb, 2) + ' MB');
          setTxt('inspContainerAp', fmtVi(m.container_ap50, 1) + '%');
          setTxt('inspScore', fmtVi(m.score, 2) + '/100');

          const badgeSlot = document.getElementById('inspLicenseBadge');
          if (badgeSlot) badgeSlot.innerHTML = renderLicenseBadge(m.license);
        }}

        updateModelInspector(PARETO_MODELS[0]);

        if (paretoEl && typeof api.mountPareto3D === 'function') {{
          paretoCtrl = api.mountPareto3D(paretoEl, PARETO_MODELS, function (selected) {{
            updateModelInspector(selected);
          }});

          chipBtns.forEach(function (btn) {{
            btn.addEventListener('click', function () {{
              const key = btn.getAttribute('data-model-key');
              if (key && paretoCtrl) paretoCtrl.focusModel(key);
            }});
          }});

          const btnReset = document.getElementById('btnParetoReset');
          if (btnReset) {{
            btnReset.addEventListener('click', function () {{
              if (paretoCtrl) paretoCtrl.resetView();
            }});
          }}
        }}

        // 5. Init GSAP ScrollTrigger + Lenis Smooth Scroll & wire Aurion 3D CTAs
        let motionCtrl = null;
        if (typeof api.initShowcaseMotion === 'function') {{
          motionCtrl = api.initShowcaseMotion();
        }}

        document.querySelectorAll('[data-focus-pareto]').forEach(function (btn) {{
          btn.addEventListener('click', function () {{
            const modelKey = btn.getAttribute('data-focus-pareto');
            if (paretoCardEl) {{
              if (motionCtrl && motionCtrl.lenis && typeof motionCtrl.lenis.scrollTo === 'function') {{
                motionCtrl.lenis.scrollTo(paretoCardEl, {{ offset: -86, duration: 1.0 }});
              }} else {{
                paretoCardEl.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
              }}
            }}
            if (modelKey) {{
              updateModelInspector({{ model_key: modelKey }});
              if (paretoCtrl && typeof paretoCtrl.focusModel === 'function') {{
                paretoCtrl.focusModel(modelKey);
              }}
            }}
          }});
        }});

        const appendixEl = document.getElementById('technicalAppendix');
        if (appendixEl) {{
          appendixEl.addEventListener('toggle', function () {{
            if (motionCtrl && typeof motionCtrl.refresh === 'function') {{
              setTimeout(function () {{
                motionCtrl.refresh();
                if (motionCtrl.lenis && typeof motionCtrl.lenis.resize === 'function') {{
                  motionCtrl.lenis.resize();
                }}
              }}, 60);
            }}
          }});
        }}
      }}

      if (document.readyState === 'loading') {{
        document.addEventListener('DOMContentLoaded', bootShowcase);
      }} else {{
        bootShowcase();
      }}
    }})();
  </script>
</body>
</html>
"""
    html_doc = no_emdash(html_doc)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


def main() -> None:
    facts = load_facts(FACTS_PATH)
    vm = build_view_model(facts)
    docx_path = build_docx(vm, DOCX_OUTPUT)
    html_path = build_html(vm, HTML_OUTPUT)
    print(
        f"BUILT_OK | docx={docx_path} ({docx_path.stat().st_size:,} bytes) "
        f"| html={html_path} ({html_path.stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
