@echo off
setlocal
cd /d "%~dp0"
title AI Surface Defect Analysis - Setup and Run

echo =====================================================
echo  AI-BASED INTELLIGENT IMAGE PROCESSING SYSTEM
echo =====================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Creating the project's Python environment...
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3.11 -m venv .venv 2>nul
        if errorlevel 1 py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo Could not create Python environment.
    echo Install Python 3.11 or newer from https://www.python.org/downloads/
    echo During installation, tick Add Python to PATH.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
echo.
echo Installing required packages. This happens only on first run...
python -m pip install --upgrade pip
if errorlevel 1 goto failed
python -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo.
echo Starting your project website in the browser...
echo First launch downloads the dataset and trains the AI model automatically.
echo Keep this window open while the app is running.
echo.
python -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Something went wrong. Take a screenshot of this window and send it to ChatGPT.
pause
exit /b 1
