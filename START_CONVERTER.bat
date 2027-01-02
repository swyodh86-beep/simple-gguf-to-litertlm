@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================================
echo   Simple GGUF -^> LiteRT-LM Converter (Handy AI)
echo ========================================================
echo.

REM Find Python 3.12+ (tries py launcher first, then python)
set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.12 -V >nul 2>&1 && set "PY_CMD=py -3.12"
    if not defined PY_CMD (
        py -3 -V >nul 2>&1 && set "PY_CMD=py -3"
    )
)
if not defined PY_CMD (
    where python >nul 2>&1 && set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [!] Python was not found on this PC.
    echo     Install Python 3.12 from: https://www.python.org/downloads/
    echo     (Make sure to check "Add Python to PATH" during install!)
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [*] First-time setup: creating local Python environment...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [!] Failed to create .venv. Try installing Python 3.12 from python.org.
        pause
        exit /b 1
    )
)

if not exist ".venv\.deps_installed_v2" (
    echo [*] Installing lightweight GGUF tools (one-time)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [!] Dependency install failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
    echo ok> ".venv\.deps_installed_v2"
)

echo [*] Launching Simple Converter window...
start "" ".venv\Scripts\pythonw.exe" "%~dp0simple_gui.py"
exit /b 0
