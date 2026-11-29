@echo off
setlocal
cd /d "%~dp0"

set OLLAMA_MODELS=E:\ollama

rem 复用原项目的虚拟环境；如果本目录自带 .venv 则优先用本地的
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=E:\AI\rag\.venv\Scripts\python.exe
if not exist "%PY%" (
    echo       python venv not found: .venv or E:\AI\rag\.venv
    pause
    exit /b 1
)

echo [0/3] self check ...
"%PY%" doctor.py
if errorlevel 1 (
    echo.
    echo       blocking issues found, fix them before starting
    pause
    exit /b 1
)

echo [1/3] checking ollama ...
curl -s -o nul -m 3 http://127.0.0.1:11434/api/tags
if errorlevel 1 (
    echo       ollama not running, starting in background ...
    start "ollama" /min cmd /c "set OLLAMA_MODELS=E:\ollama && ollama serve"
    timeout /t 10 /nobreak >nul
) else (
    echo       ollama already up
)

echo [2/3] starting demo on http://127.0.0.1:8000
start "" http://127.0.0.1:8000
"%PY%" -m uvicorn app:app --host 127.0.0.1 --port 8000

endlocal
