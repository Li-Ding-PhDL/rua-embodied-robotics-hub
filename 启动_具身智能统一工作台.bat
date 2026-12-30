@echo off
setlocal
set "VENV_PY=%USERPROFILE%\.embodied_ai_venv\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Python venv not found: %VENV_PY%
    echo Run: python setup_22_repos.py --help
    pause
    exit /b 1
)
"%VENV_PY%" "%~dp0launch_workbench.py" %*
if errorlevel 1 pause
