@echo off
title PTSD Detection - Quick Start
color 0B

echo.
echo ==========================================
echo    PTSD Detection - Quick Launch
echo ==========================================
echo.

set "PTSD_PATH=C:\Users\Admin\Desktop\PTSD X DS\PTSD"
cd /d "%PTSD_PATH%"

echo Starting Flask application...
echo.
echo Main App: http://127.0.0.1:5000
echo.
echo Note: For AR-VR Therapy, run start_ptsd_app.bat or launch_all.bat instead.
echo.
start "" http://127.0.0.1:5000
C:/ProgramData/anaconda3/python.exe flask_app.py
