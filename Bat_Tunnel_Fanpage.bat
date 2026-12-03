@echo off
chcp 65001 >nul
echo ====================================================================
echo  BAT TUNNEL HTTPS CHO FACEBOOK FANPAGE WEBHOOK (CLOUDFLARED)
echo  Chuyen tiep URL cong khai -> http://127.0.0.1:8000
echo ====================================================================
echo.

where cloudflared >nul 2>&1
if %errorlevel% neq 0 (
    echo [CHUA CAI CLOUDFLARED] Hay chay lenh sau trong PowerShell de cai trong 10 giay:
    echo.
    echo     winget install --id Cloudflare.cloudflared -e
    echo.
    echo Sau khi cai xong, dong cua so nay va mo lai Bat_Tunnel_Fanpage.bat.
    pause
    exit /b 1
)

echo [LUU Y] Hay dam bao ban da chay Chay_Chatbot_Local.bat truoc khi bat tunnel.
echo Copy duong dan https://xxxx.trycloudflare.com ben duoi + /webhook dan vao Meta for Developers.
echo.
cloudflared tunnel --url http://127.0.0.1:8000
pause
