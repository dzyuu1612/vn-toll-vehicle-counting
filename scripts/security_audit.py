"""Automated Security & Dependency Audit CLI (Step 9).

Quét toàn bộ `git ls-files` tìm secret rò rỉ, quét mã nguồn `src/`, `backend/`, `database/`,
`frontend/src/` tìm execution sink nguy hiểm, chạy `pip-audit` & `npm audit`,
và xuất báo cáo JSON tại `reports/step9_security_audit_report.json`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "reports" / "step9_security_audit_report.json"

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    (
        "hardcoded_rtsp_credentials",
        re.compile(
            r"rtsp://(?!\*\*\*:\*\*\*@|user:pass@(?:ip|host|example\.com)\b)[^:\s'\"`]+:[^@\s'\"`]+@"
        ),
    ),
]

DANGEROUS_SINK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("eval_call", re.compile(r"(?<![.\w])eval\s*\(")),
    ("exec_call", re.compile(r"(?<![.\w])exec\s*\(")),
    ("subprocess_shell_true", re.compile(r"subprocess\.\w+\([^)\n]*shell\s*=\s*True")),
    ("dangerously_set_inner_html", re.compile(r"\bdangerouslySetInnerHTML\b")),
    ("pickle_loads", re.compile(r"\bpickle\.loads\s*\(")),
]

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".md",
        ".txt",
        ".sh",
        ".ps1",
        ".env",
        ".sql",
        ".cfg",
    }
)

SOURCE_SCAN_DIRS: tuple[str, ...] = ("src", "backend", "database", "frontend/src")
SOURCE_EXTENSIONS: frozenset[str] = frozenset({".py", ".ts", ".tsx", ".js", ".jsx"})


def _list_tracked_files(root: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [root / line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _is_test_or_audit_script(rel_posix: str) -> bool:
    return rel_posix.startswith("tests/") or rel_posix == "scripts/security_audit.py"


def scan_secrets(root: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for path in _list_tracked_files(root):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if path.name == ".env":
            findings.append(
                {
                    "rule": "tracked_dotenv_file",
                    "file": rel,
                    "line": 1,
                    "detail": "File .env không được phép track trong Git.",
                }
            )
            continue

        if path.suffix.lower() not in TEXT_EXTENSIONS and path.name not in {"Dockerfile"}:
            continue
        if _is_test_or_audit_script(rel):
            continue

        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        for line_no, line in enumerate(content.splitlines(), start=1):
            for rule_name, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append(
                        {
                            "rule": rule_name,
                            "file": rel,
                            "line": line_no,
                            "detail": f"Phát hiện mẫu nghi vấn secret '{rule_name}'.",
                        }
                    )
    return findings


def scan_dangerous_sinks(root: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for rel_dir in SOURCE_SCAN_DIRS:
        scan_dir = root / rel_dir
        if not scan_dir.is_dir():
            continue
        for path in sorted(scan_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SOURCE_EXTENSIONS:
                continue
            rel = path.relative_to(root).as_posix()
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            for line_no, line in enumerate(content.splitlines(), start=1):
                stripped = line.strip()
                if stripped.startswith(("#", "//")):
                    continue
                for rule_name, pattern in DANGEROUS_SINK_PATTERNS:
                    if pattern.search(line):
                        findings.append(
                            {
                                "rule": rule_name,
                                "file": rel,
                                "line": line_no,
                                "detail": f"Phát hiện execution sink nguy hiểm '{rule_name}'.",
                            }
                        )
    return findings


def run_pip_audit(root: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "pip_audit", "--format", "json"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    vulnerabilities = 0
    packages_scanned = 0
    error: str | None = None
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
            deps = parsed.get("dependencies", [])
            packages_scanned = len(deps)
            vulnerabilities = sum(len(d.get("vulns", [])) for d in deps)
        except json.JSONDecodeError:
            error = "Không phân tích được JSON đầu ra của pip-audit."
    elif proc.returncode != 0:
        error = (proc.stderr or "pip-audit thất bại.").strip()[:400]

    return {
        "available": True,
        "exit_code": proc.returncode,
        "packages_scanned": packages_scanned,
        "vulnerabilities_found": vulnerabilities,
        "error": error,
    }


def run_npm_audit(root: Path) -> dict[str, Any]:
    pkg_json = root / "frontend" / "package.json"
    if not pkg_json.is_file():
        return {"available": False, "skipped": True, "reason": "Không có frontend/package.json"}

    npm_bin = shutil.which("npm")
    if not npm_bin:
        return {"available": False, "skipped": True, "reason": "Không tìm thấy lệnh npm"}

    proc = subprocess.run(
        [npm_bin, "--prefix", "frontend", "audit", "--json"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    summary: dict[str, Any] = {
        "available": True,
        "exit_code": proc.returncode,
        "vulnerabilities": {},
        "error": None,
    }
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
            meta = parsed.get("metadata", {})
            summary["vulnerabilities"] = meta.get("vulnerabilities", {})
        except json.JSONDecodeError:
            summary["error"] = "Không phân tích được JSON đầu ra của npm audit."
    elif proc.returncode != 0:
        summary["error"] = (proc.stderr or "npm audit thất bại.").strip()[:400]
    return summary


def run_audit(root: Path = PROJECT_ROOT, output_path: Path = REPORT_PATH) -> dict[str, Any]:
    secret_findings = scan_secrets(root)
    sink_findings = scan_dangerous_sinks(root)
    pip_audit_res = run_pip_audit(root)
    npm_audit_res = run_npm_audit(root)

    passed = len(secret_findings) == 0 and len(sink_findings) == 0
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "passed": passed,
        "secret_findings_count": len(secret_findings),
        "secret_findings": secret_findings,
        "dangerous_sink_findings_count": len(sink_findings),
        "dangerous_sink_findings": sink_findings,
        "dependency_audit": {
            "pip_audit": pip_audit_res,
            "npm_audit": npm_audit_res,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    report = run_audit()
    print(
        f"[security_audit] passed={report['passed']} "
        f"secrets={report['secret_findings_count']} "
        f"sinks={report['dangerous_sink_findings_count']} "
        f"report={REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
