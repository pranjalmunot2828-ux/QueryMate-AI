@echo off
echo ============================================
echo   QueryMate AI - Starting Application
echo ============================================
echo.

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
) else (
    echo No virtual environment found. Using system Python.
)

echo.
echo Starting Flask server...
echo Open http://127.0.0.1:5000 in your browser.
echo Press CTRL+C to stop.
echo.
python app.py

pause
