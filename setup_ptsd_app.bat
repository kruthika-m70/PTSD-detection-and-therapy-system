@echo off
title PTSD Detection & AR/VR Therapy - Setup
color 0E

echo.
echo ==========================================
echo    PTSD Detection ^& AR/VR Therapy Setup
echo ==========================================
echo.
echo This script will set up the complete PTSD Detection
echo and AR/VR Therapy application.
echo.

cd /d "C:\Users\Admin\Desktop\PTSD X DS\PTSD"

echo Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH!
    echo Please install Python 3.8+ and try again.
    pause
    exit /b 1
)

echo.
echo Creating virtual environment...
if not exist ".venv" (
    python -m venv .venv
    echo Virtual environment created successfully!
) else (
    echo Virtual environment already exists.
)

echo.
echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo.
echo Installing/updating Python dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo ERROR: Failed to install Python dependencies!
    echo Please check your internet connection and try again.
    pause
    exit /b 1
)

echo.
echo ==========================================
echo    Python Setup Completed!
echo ==========================================
echo.

echo Checking Node.js installation for AR/VR Therapy...
node --version >nul 2>&1
if errorlevel 1 (
    echo WARNING: Node.js is not installed!
    echo AR/VR Therapy features require Node.js 16+
    echo Download from: https://nodejs.org/
    echo.
) else (
    echo Node.js found. Setting up AR/VR Therapy...
    cd /d "C:\Users\Admin\Desktop\PTSD X DS\PTSD\AR-VR THERAPY"
    if exist "package.json" (
        echo Installing AR/VR Therapy dependencies...
        call npm install
        echo AR/VR Therapy setup complete!
    )
    cd /d "C:\Users\Admin\Desktop\PTSD X DS\PTSD"
)

echo.
echo ==========================================
echo    Setup Completed Successfully!
echo ==========================================
echo.
echo Available launch options:
echo - start_ptsd_app.bat    : Full application launcher
echo - quick_start.bat       : Quick launch (Flask only)
echo.
echo URLs after starting:
echo - Main App: http://127.0.0.1:5000
echo - AR/VR:    http://127.0.0.1:5173
echo.
set /p choice="Start application now? (Y/N): "

if /i "%choice%"=="Y" (
    echo.
    echo Starting application...
    echo Application will be available at: http://127.0.0.1:5000
    echo.
    start "" http://127.0.0.1:5000
    python flask_app.py
)

echo.
echo Setup complete!
pause
