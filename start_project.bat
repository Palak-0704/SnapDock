@echo off
setlocal
cd /d "%~dp0"

set "VENV_DIR=%~dp0backend\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Creating project virtual environment in backend\.venv...
    python -m venv "%VENV_DIR%" || goto :error
    echo Installing backend dependencies...
    "%VENV_PY%" -m pip install --upgrade pip || goto :error
    "%VENV_PY%" -m pip install -r "%~dp0backend\requirements.txt" || goto :error
) else (
    echo Reusing existing virtual environment: backend\.venv
)

where npx >nul 2>&1
if errorlevel 1 (
    echo Warning: npx ^(Node.js^) was not found on PATH. REA model inspection requires Node.js.
)

set "PORT=8000"
netstat -ano | findstr /R ":8000 .*LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo Port 8000 is already in use; starting on port 8001 instead.
    set "PORT=8001"
)

echo Starting SnapDock ^(backend + frontend^) on http://127.0.0.1:%PORT% ...
start "" "http://127.0.0.1:%PORT%"
cd /d "%~dp0backend"
"%VENV_PY%" -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Startup failed. Check the messages above.
pause
exit /b 1
