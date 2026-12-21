@echo off
chcp 65001 >nul
title OpenCLIP Studio - Project 4
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo [错误] 没有找到 python 命令。请先安装 Python 并勾选 "Add Python to PATH"。
    echo.
    pause
    exit /b 1
)

echo ============================================================
echo   OpenCLIP Studio - Project 4 本地图文检索演示
echo   浏览器地址： http://127.0.0.1:8000
echo   首次启动需要建立 10 张图片的向量缓存，纯 CPU 约需 1 分钟。
echo   之后启动约 1 秒。请保持本窗口开启，按 Ctrl+C 停止服务。
echo ============================================================
echo.
echo [提示] 如果提示端口已被占用，说明演示已经在运行，直接打开上面的网址即可。
echo.

python -X utf8 webapp\app.py --host 127.0.0.1 --port 8000 --open-browser

if errorlevel 1 (
    echo.
    echo [错误] 演示启动失败。请先运行： python -m pip install -r requirements.txt
    echo        如果 8000 端口已被占用，可直接打开 http://127.0.0.1:8000
    echo.
    pause
)
