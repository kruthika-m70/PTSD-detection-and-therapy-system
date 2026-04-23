@echo off
title PTSD Detection and AR-VR Therapy
color 0D

echo.
echo ========================================================
echo     PTSD Detection and AR-VR Therapy - Launcher
echo ========================================================
echo.
echo This will start both the Flask app and AR-VR Therapy server.
echo.

set "PTSD_PATH=C:\Users\Admin\Desktop\PTSD X DS\PTSD"
set "ARVR_PATH=C:\Users\Admin\Desktop\PTSD X DS\PTSD\AR-VR THERAPY"

cd /d "%PTSD_PATH%"

:: Start AR-VR Therapy server in a new window
echo Starting AR-VR Therapy server...
if exist "%ARVR_PATH%\package.json" (
    start "AR-VR Therapy Server" cmd /k "cd /d "%ARVR_PATH%" && npm run dev"
    echo AR-VR Therapy server starting on http://127.0.0.1:5173
) else (
    echo WARNING: AR-VR THERAPY folder not found. Skipping VR server.
)

:: Wait a moment for VR server to initialize
timeout /t 2 /nobreak >nul

:: Start Flask app in a new window
echo Starting Flask application...
start "PTSD Detection Flask" cmd /k "cd /d "%PTSD_PATH%" && C:/ProgramData/anaconda3/python.exe flask_app.py"

:: Wait for servers to start
timeout /t 3 /nobreak >nul

:: Open browser
echo.
echo ========================================================
echo  Both servers are starting...
echo ========================================================
echo.
echo  Flask Dashboard:  http://127.0.0.1:5000
echo  AR-VR Therapy:    http://127.0.0.1:5173
echo.
echo  Quick Links:
echo  - Home:     http://127.0.0.1:5000
echo  - Demo:     http://127.0.0.1:5000/demo
echo  - Therapy:  http://127.0.0.1:5000/therapy
echo  - VR Mode:  http://127.0.0.1:5173?mode=vr
echo  - AR Mode:  http://127.0.0.1:5173?mode=ar
echo.
echo ========================================================
echo.

start "" http://127.0.0.1:5000

echo Opening browser to main dashboard...
echo.
echo To stop the servers, close the terminal windows or press Ctrl+C in each.
echo.
pause
