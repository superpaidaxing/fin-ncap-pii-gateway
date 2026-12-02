@echo off
setlocal
cd /d "%~dp0"
set "UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple"
set "UV_HTTP_TIMEOUT=300"
echo ============================================================
echo   FinPII-Gateway v0.3.0 (Windows Launcher)
echo   Web Console : http://127.0.0.1:8788/
echo   DeepSeek URL: http://127.0.0.1:8788/proxy/deepseek/v1
echo   MiniMax  URL: http://127.0.0.1:8788/proxy/minimax/v1
echo ============================================================

where uv >nul 2>nul
if %errorlevel%==0 (
    echo [INFO] Found uv, starting FinPII-Gateway with CN PyPI mirror...
    uv run finpii-gateway --host 127.0.0.1 --port 8788
    goto :end
)

echo [INFO] uv not found, using local Python venv...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Python 3.10-3.13 not found. Please install uv or Python 3.12.
        goto :end
    )
    .venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip
    .venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
)
.venv\Scripts\finpii-gateway.exe --host 127.0.0.1 --port 8788

:end
echo.
pause
