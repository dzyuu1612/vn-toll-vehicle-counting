<#
.SYNOPSIS
    Cài đặt môi trường Local RTX 5060 (Blackwell sm_120, PyTorch cu128) bằng `uv`.
.DESCRIPTION
    Script có thể chạy lại nhiều lần (idempotent):
    1. Kiểm tra `uv` đã được cài đặt chưa.
    2. Bảo đảm Python 3.11 có sẵn qua `uv python install 3.11`.
    3. Tạo `.venv` (nếu chưa có) và đồng bộ toàn bộ gói từ `pyproject.toml` (gồm PyTorch cu128 + dev tools).
    4. Đăng ký Jupyter Kernel `vn-toll-vehicle-counting` cho VS Code / JupyterLab.
    5. Chạy kiểm tra nhanh `pytest` và chẩn đoán CUDA `sm_120`.
#>

[CmdletBinding()]
param(
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

Write-Host "=== [1/5] Kiem tra trinh quan ly goi 'uv' ===" -ForegroundColor Cyan
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Chua tim thay 'uv'. Cai dat bang PowerShell:" -ForegroundColor Yellow
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"' -ForegroundColor White
    exit 1
}
uv --version

Write-Host "`n=== [2/5] Cai dat / xac nhan Python 3.11 ===" -ForegroundColor Cyan
uv python install 3.11
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [3/5] Tao .venv & dong bo dependencies (PyTorch cu128) ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    uv venv --python 3.11 .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

uv sync --extra dev
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [4/5] Dang ky Jupyter Kernel: vn-toll-vehicle-counting ===" -ForegroundColor Cyan
uv run python -m ipykernel install --user --name "vn-toll-vehicle-counting" --display-name "VN Toll Counting (Python 3.11 cu128)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipVerify) {
    Write-Host "`n=== [5/5] Chay kiem tra nhanh pytest & CUDA matmul ===" -ForegroundColor Cyan
    uv run pytest -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run python -c "import json; from vn_traffic.env_check import check_torch_and_cuda; print(json.dumps(check_torch_and_cuda(), indent=2))"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "`nHoan tat! Hay chon kernel 'VN Toll Counting (Python 3.11 cu128)' trong VS Code." -ForegroundColor Green
