@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "TEMP=D:\.cache\tmp"
set "TMP=D:\.cache\tmp"
if not exist "D:\.cache\tmp" mkdir "D:\.cache\tmp"

echo ======================================================================
echo   VN-TOLL AI - DANG TAT HE THONG...
echo ======================================================================
echo.

echo [INFO] Dang dong cua so Backend va Dashboard...
taskkill /FI "WINDOWTITLE eq VN-Toll AI Backend*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq VN-Toll AI Dashboard*" /T /F >nul 2>&1

echo [INFO] Kiem tra va giai phong cong 8000 va 5173 neu con tien trinh chay ngam...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ports=@(8000,5173); $pids=Get-NetTCPConnection -LocalPort $ports -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique; foreach($p in $pids){ if($p -gt 4){ Stop-Process -Id $p -Force -ErrorAction SilentlyContinue } }"

echo.
echo ======================================================================
echo   DA TAT TOAN BO HE THONG VN-TOLL AI (BACKEND + DASHBOARD).
echo ======================================================================
echo.
timeout /t 2 /nobreak >nul
exit /b 0
