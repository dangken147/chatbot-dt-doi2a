@echo off
chcp 65001 >nul
title Chatbot AI DT Food - Doi 2A (Port 8000)
cd /d "%~dp0"
echo ====================================================================
echo   CHATBOT AI DT FOOD - DOI 2A (FANPAGE WEBHOOK + ADMIN 5 PHAN HE)
echo ====================================================================
if not exist ".env" if exist ".env.example" (
    copy /y ".env.example" ".env" >nul
    echo [+] Da tao file .env tu .env.example.
)

if not exist ".venv\Scripts\uvicorn.exe" call :setup_venv
if errorlevel 1 exit /b 1

REM Neu server da chay san tren cong 8000 -> mo thang trinh duyet khong bao loi trung cong
powershell -NoProfile -Command "if (Test-NetConnection -ComputerName 127.0.0.1 -Port 8000 -InformationLevel Quiet -WarningAction SilentlyContinue) { exit 0 } else { exit 1 }"
if %errorlevel%==0 (
    echo [+] Server da chay san tai http://127.0.0.1:8000 - dang mo trinh duyet...
    start "" "http://127.0.0.1:8000"
    exit /b 0
)

echo [+] Dang khoi dong server, trinh duyet se tu mo ngay khi cong 8000 san sang...
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 25; $i++) { Start-Sleep -Milliseconds 400; try { $r = Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8000/api/health' -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {} }"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
exit /b 0

:setup_venv
echo [+] Lan chay dau tien: dang tu dong tao moi truong ao .venv va cai thu vien...
set "SYS_PY="
py -3 --version >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3"
if not defined SYS_PY (
    python --version >nul 2>&1
    if not errorlevel 1 set "SYS_PY=python"
)
if not defined SYS_PY (
    echo [!] Chua tim thay Python 3. Hay cai Python 3.10+ tu https://www.python.org/downloads/ va tich "Add python.exe to PATH".
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    %SYS_PY% -m venv .venv
    if errorlevel 1 (
        echo [!] Khong tao duoc .venv. Hay kiem tra lai ban cai Python.
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [!] Cai thu vien that bai. Kiem tra ket noi mang va chay lai Chay_Chatbot_Local.bat.
    pause
    exit /b 1
)
echo [OK] Da cai xong moi truong .venv.
exit /b 0
