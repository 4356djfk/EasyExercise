@echo off
cd /d "%~dp0"

echo.
echo ============================================================
echo   Fitness Coach - AI
echo ============================================================
echo.

taskkill /F /IM python.exe >nul 2>&1

echo [1/3] Building frontend...
cd frontend
call npx vite build
if %errorlevel% neq 0 (
    echo Frontend build failed!
    pause
    exit /b 1
)
cd ..

echo [2/3] Starting server on port 8000...
set DEEPSEEK_API_KEY=your-deepseek-api-key-here
start "Fitness Coach" python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

echo [3/3] Waiting for server...
ping -n 6 127.0.0.1 >nul

start "" http://localhost:8000

echo.
echo   Opened http://localhost:8000
echo   Close the "Fitness Coach" window to stop.
echo ============================================================
echo.
pause
