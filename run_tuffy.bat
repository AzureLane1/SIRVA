@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   TUFFY — Siri-like Desktop AI Assistant (Windows)
echo ==================================================

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Python 3.10+ is required. Install Python from https://www.python.org/downloads/
        pause
        exit /b 1
    )
    echo Installing Tuffy dependencies (first run only)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -r requirements.txt
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo Created .env template. You can paste your GEMINI_API_KEY in .env or inside Tuffy Settings.
    )
)

echo Launching Tuffy...
".venv\Scripts\python.exe" -m tuffy
endlocal
