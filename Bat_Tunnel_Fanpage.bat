@echo off
chcp 65001 >nul
title Tunnel HTTPS - Facebook Fanpage Webhook (Port 8000)
cd /d "%~dp0"
echo ====================================================================
echo  BAT TUNNEL HTTPS CHO FACEBOOK FANPAGE WEBHOOK (Port 8000)
echo  Chuyen tiep URL cong khai sang http://127.0.0.1:8000
echo ====================================================================
echo.

REM Doc NGROK_DOMAIN trong .env (neu co -> dung link co dinh vinh vien)
set "NGROK_DOMAIN="
set "TUNNEL_DONE=0"
if exist ".env" (
    for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
        if /i "%%A"=="NGROK_DOMAIN" set "NGROK_DOMAIN=%%B"
    )
)
if defined NGROK_DOMAIN call :run_ngrok
if "%TUNNEL_DONE%"=="1" exit /b 0

REM Fallback: Cloudflare Quick Tunnel (cho may chua cau hinh NGROK_DOMAIN)
set "CF_BIN="
for /f "delims=" %%I in ('where cloudflared 2^>nul') do if not defined CF_BIN set "CF_BIN=%%I"
if not defined CF_BIN if exist "C:\Program Files (x86)\cloudflared\cloudflared.exe" set "CF_BIN=C:\Program Files (x86)\cloudflared\cloudflared.exe"
if not defined CF_BIN if exist "C:\Program Files\cloudflared\cloudflared.exe" set "CF_BIN=C:\Program Files\cloudflared\cloudflared.exe"
if not defined CF_BIN if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe" set "CF_BIN=%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe"

if not defined CF_BIN (
    echo [CHUA CAI TUNNEL] Hay cai ngrok hoac cloudflared trong PowerShell:
    echo     winget install --id Ngrok.Ngrok -e
    echo     winget install --id Cloudflare.cloudflared -e
    pause
    exit /b 1
)

echo [OK] Phat hien cloudflared tai: "%CF_BIN%"
echo [LUU Y] Hay dam bao ban da chay Chay_Chatbot_Local.bat truoc khi bat tunnel.
echo Copy duong dan https://xxxx.trycloudflare.com ben duoi + /webhook dan vao Meta for Developers.
echo.
"%CF_BIN%" tunnel --url http://127.0.0.1:8000
pause
exit /b 0

:run_ngrok
set "NGROK_BIN="
for /f "delims=" %%I in ('where ngrok 2^>nul') do if not defined NGROK_BIN set "NGROK_BIN=%%I"
if not defined NGROK_BIN if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\ngrok.exe" set "NGROK_BIN=%LOCALAPPDATA%\Microsoft\WinGet\Links\ngrok.exe"
if not defined NGROK_BIN (
    for /f "delims=" %%I in ('dir /b /s "%LOCALAPPDATA%\Microsoft\WinGet\Packages\Ngrok.Ngrok*\ngrok.exe" 2^>nul') do if not defined NGROK_BIN set "NGROK_BIN=%%I"
)
if not defined NGROK_BIN (
    echo [!] Co NGROK_DOMAIN trong .env nhung chua tim thay ngrok.exe. Chuyen sang cloudflared...
    exit /b 0
)
set "TUNNEL_DONE=1"
echo [OK] Dang bat NGROK LINK CO DINH VINH VIEN:
echo      Webhook URL: https://%NGROK_DOMAIN%/webhook
echo [LUU Y] Giu cua so nay mo khi test/chay Fanpage. Lan sau mo lai van dung dung link nay!
echo.
"%NGROK_BIN%" http --domain=%NGROK_DOMAIN% 8000
pause
exit /b 0
