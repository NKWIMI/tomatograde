@echo off
title TomatoGrade
REM Double-click this file to start TomatoGrade and open it in your browser.
REM Keep it in the TomatoGrade folder (next to the "app" folder).

cd /d "%~dp0"
if not exist "app\main.py" (
    echo This file must be inside the TomatoGrade folder, next to the "app" folder.
    echo It is now in: %CD%
    pause
    exit /b 1
)
set PORT=7860
set URL=http://localhost:%PORT%

REM 1. Check that Python is installed
where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.10+ from https://www.python.org and tick "Add Python to PATH".
    pause
    exit /b 1
)

REM 2. First run only: create a private environment and install the packages
if not exist ".venv\Scripts\python.exe" (
    echo First start: setting up TomatoGrade. This can take several minutes...
    python -m venv .venv
    if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 ( echo Installing the packages failed. Check your internet connection. & pause & exit /b 1 )
)

REM 3. If the app is already running, just open it
curl -s -o nul %URL%/health && (
    start "" %URL%
    exit /b 0
)

REM 4. Open the browser as soon as the server answers (hidden, waits up to 5 minutes)
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 300;$i++){try{Invoke-WebRequest -UseBasicParsing %URL%/health -TimeoutSec 2 | Out-Null; Start-Process '%URL%'; break}catch{Start-Sleep 1}}"

REM 5. Start the server (close this window to stop TomatoGrade)
echo TomatoGrade is starting at %URL%
echo Close this window to stop the app.
".venv\Scripts\python.exe" -m uvicorn app.main:app --port %PORT%
pause
