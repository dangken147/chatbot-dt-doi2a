@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   CHATBOT AI SIEU THI DT - DOI 2A (LOCAL SERVER PORT 8000)
echo ============================================================
if not exist ".venv\Scripts\python.exe" (
    echo [!] Chua co moi truong ao .venv. Vui long chay setup truoc.
    pause
    exit /b 1
)
echo [+] Dang mo trinh duyet tai http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
