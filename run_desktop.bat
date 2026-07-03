@echo off
set ROOT=%~dp0
set PY=%ROOT%.venv\Scripts\python.exe

if not exist "%PY%" (
    echo [ERROR] 仮想環境が見つかりません。setup_env.ps1 を先に実行してください。
    pause
    exit /b 1
)

"%PY%" "%ROOT%main.py"
pause
