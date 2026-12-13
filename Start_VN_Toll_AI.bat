@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "TEMP=D:\.cache\tmp"
set "TMP=D:\.cache\tmp"
set "npm_config_cache=D:\.cache\npm"
if not exist "D:\.cache\tmp" mkdir "D:\.cache\tmp"
if not exist "D:\.cache\npm" mkdir "D:\.cache\npm"

echo ======================================================================
echo   VN-TOLL AI - KHOI DONG HE THONG DEM XE TRAM THU PHI
echo ======================================================================
echo.

if not exist "%~dp0.venv\Scripts\uvicorn.exe" goto :missing_venv
if not exist "%~dp0frontend\node_modules" goto :missing_node

powershell -NoProfile -ExecutionPolicy Bypass -Command "if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >nul 2>&1
if not errorlevel 1 goto :backend_already_up
echo [INFO] Dang khoi dong VN-Toll AI Backend tren cong 8000...
start "VN-Toll AI Backend (Port 8000)" /min cmd /k ""%~dp0.venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000"
goto :check_frontend

:backend_already_up
echo [INFO] Backend da dang chay san tren cong 8000.

:check_frontend
powershell -NoProfile -ExecutionPolicy Bypass -Command "if (Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >nul 2>&1
if not errorlevel 1 goto :frontend_already_up
echo [INFO] Dang khoi dong VN-Toll AI Dashboard tren cong 5173...
start "VN-Toll AI Dashboard (Port 5173)" /min cmd /k "npm --prefix "%~dp0frontend" run dev -- --host 127.0.0.1 --port 5173"
goto :wait_health

:frontend_already_up
echo [INFO] Dashboard da dang chay san tren cong 5173.

:wait_health
echo [INFO] Dang cho Backend san sang tai http://127.0.0.1:8000/api/v1/health ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ok=$false; for($i=1;$i -le 30;$i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/v1/health' -TimeoutSec 2; if($r.StatusCode -eq 200){ $ok=$true; break } } catch {}; Write-Host -NoNewline '.'; Start-Sleep -Seconds 1 }; Write-Host ''; if(-not $ok){ exit 1 }"
if errorlevel 1 goto :health_timeout

echo.
echo ======================================================================
echo   HE THONG VN-TOLL AI DA SAN SANG!
echo ----------------------------------------------------------------------
echo   Backend:   http://127.0.0.1:8000
echo   Dashboard: http://127.0.0.1:5173
echo   Tai khoan dang nhap xem trong file .env
echo   De tat he thong, bam dup Stop_VN_Toll_AI.bat
echo ======================================================================
echo.
start "" "http://127.0.0.1:5173"
timeout /t 3 /nobreak >nul
exit /b 0

:health_timeout
echo.
echo [CANH BAO] Backend chua phan hoi sau 30 giay.
echo Kiem tra cua so "VN-Toll AI Backend (Port 8000)" de xem chi tiet log.
pause
exit /b 1

:missing_venv
echo [LOI] Khong tim thay ".venv\Scripts\uvicorn.exe".
echo Vui long cai dat moi truong Python (.venv) truoc khi khoi chay.
pause
exit /b 1

:missing_node
echo [LOI] Khong tim thay "frontend\node_modules".
echo Vui long chay "npm install" trong thu muc frontend truoc khi khoi chay.
pause
exit /b 1
