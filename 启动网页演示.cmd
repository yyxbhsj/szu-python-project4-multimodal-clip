@echo off
setlocal EnableExtensions
title OpenCLIP Studio - Project 4
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo [ERROR] Python was not found in PATH.
    echo         Install Python and enable "Add Python to PATH", then try again.
    echo.
    pause
    exit /b 1
)

echo ============================================================
echo   OpenCLIP Studio - Project 4 Image-Text Retrieval Demo
echo   Local URL: http://127.0.0.1:8000
echo   First run builds the 10-image index cache - CPU, about 1 minute.
echo   Later starts take about 1 second.
echo   Keep this window open. Press Ctrl+C to stop the server.
echo ============================================================
echo.
echo [Tip] If port 8000 is already in use, the demo is already running.
echo       Just open http://127.0.0.1:8000 in your browser.
echo.

python -X utf8 webapp\app.py --host 127.0.0.1 --port 8000 --open-browser

if errorlevel 1 (
    echo.
    echo [ERROR] The demo failed to start.
    echo         Install dependencies: python -m pip install -r requirements.txt
    echo         If port 8000 is occupied, open http://127.0.0.1:8000 directly.
    echo.
    pause
)
endlocal
