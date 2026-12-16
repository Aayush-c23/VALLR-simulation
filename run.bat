@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [VALLR] .venv not found. See README_SETUP.md for setup steps.
  exit /b 1
)

if not exist ".env" copy ".env.example" ".env" >nul

set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set VALLR_PORT=8000

echo Starting VALLR Visual Speech Recognition demo on http://127.0.0.1:%VALLR_PORT%
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:%VALLR_PORT%"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port %VALLR_PORT%
