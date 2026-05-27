@echo off
title Multi-Agent Research Engine Launcher

echo ============================================================
echo  Starting Autonomous Multi-Agent Research Engine...
echo ============================================================

REM Check if virtual environment exists
if not exist ".venv" (
    echo [ERROR] Virtual environment .venv not found.
    echo Please run setup or create a virtual environment first.
    pause
    exit /b 1
)

REM Start FastAPI backend in a new terminal window
echo [INFO] Launching FastAPI Backend on port 8000...
start "Research Engine Backend" cmd /k ".venv\Scripts\python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000"

REM Wait a brief moment (3 seconds) for backend to warm up
ping 127.0.0.1 -n 4 >nul

REM Launch Streamlit dashboard in the current window
echo [INFO] Launching Streamlit Dashboard...
.venv\Scripts\python dashboard.py

pause
