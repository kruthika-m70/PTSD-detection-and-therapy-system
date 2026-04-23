@echo off
title PTSD Detection and AR-VR Therapy
color 0A

echo.
echo ================================================
echo    PTSD Detection and AR-VR Therapy Launcher
echo ================================================
echo.
echo Starting all services...
echo.

set "PTSD_PATH=C:\Users\Admin\Desktop\PTSD X DS\PTSD"
set "ARVR_PATH=C:\Users\Admin\Desktop\PTSD X DS\PTSD\AR-VR THERAPY"

cd /d "%PTSD_PATH%"

echo Checking for AR-VR Therapy app...
if exist "%ARVR_PATH%\package.json" (
    echo Starting AR-VR Therapy server in background...
    start "AR-VR Therapy" cmd /k "cd /d "%ARVR_PATH%" && npm run dev"
    timeout /t 3 /nobreak >nul
    echo AR-VR Therapy server started!
)

echo.
echo ================================================
echo  Applications are starting...
echo ================================================
echo.
echo  Main Dashboard: http://127.0.0.1:5000
echo  Demo Page:      http://127.0.0.1:5000/demo
echo  AR-VR Therapy:  http://127.0.0.1:5000/therapy
echo  VR Direct:      http://127.0.0.1:5173?mode=vr
echo  AR Direct:      http://127.0.0.1:5173?mode=ar
echo.
echo ================================================
echo  Press Ctrl+C to stop the Flask application
echo ================================================
echo.

start "" http://127.0.0.1:5000
C:/ProgramData/anaconda3/python.exe flask_app.py

echo.
echo Application stopped.
pause
