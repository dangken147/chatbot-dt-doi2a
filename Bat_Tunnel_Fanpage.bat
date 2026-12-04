@echo off
chcp 65001 >nul
title Cloudflared Tunnel - Facebook Fanpage Webhook (Port 8000)
echo ====================================================================
echo  BAT TUNNEL HTTPS CHO FACEBOOK FANPAGE WEBHOOK (CLOUDFLARED)
echo  Chuyen tiep URL cong khai sang http://127.0.0.1:8000
echo ====================================================================
echo.

set "CF_BIN="
for /f "delims=" %%I in ('where cloudflared 2^>nul') do if not defined CF_BIN set "CF_BIN=%%I"
if not defined CF_BIN if exist "C:\Program Files (x86)\cloudflared\cloudflared.exe" set "CF_BIN=C:\Program Files (x86)\cloudflared\cloudflared.exe"
if not defined CF_BIN if exist "C:\Program Files\cloudflared\cloudflared.exe" set "CF_BIN=C:\Program Files\cloudflared\cloudflared.exe"
if not defined CF_BIN if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe" set "CF_BIN=%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe"

if not defined CF_BIN (
    echo [CHUA CAI CLOUDFLARED] Hay chay lenh sau trong PowerShell de cai trong 10 giay:
    echo.
    echo     winget install --id Cloudflare.cloudflared -e
    echo.
    echo Sau khi cai xong, dong cua so nay va mo lai Bat_Tunnel_Fanpage.bat.
    pause
    exit /b 1
)

echo [OK] Phat hien cloudflared tai: "%CF_BIN%"
echo [LUU Y] Hay dam bao ban da chay Chay_Chatbot_Local.bat truoc khi bat tunnel.
echo Copy duong dan https://xxxx.trycloudflare.com ben duoi + /webhook dan vao Meta for Developers.
echo.
"%CF_BIN%" tunnel --url http://127.0.0.1:8000
pause
