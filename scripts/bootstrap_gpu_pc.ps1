# VALLR demo — one-command setup & verification for the GPU PC (Windows)
# Installs CUDA PyTorch, both isolated venvs, clones VALLR, downloads weights, runs a full smoke test.
$ProgressPreference = 'SilentlyContinue'
Set-Location (Join-Path $PSScriptRoot '..')
Write-Host "=== VALLR demo — GPU PC bootstrap (Windows) ===" -ForegroundColor Cyan

try {
    py -3.11 --version | Out-Null
} catch {
    Write-Host "Python 3.11 not found. Install Python 3.11 (64-bit) and re-run this script." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path '.venv\Scripts\python.exe')) { py -3.11 -m venv .venv }
if (-not (Test-Path '.venv_tts\Scripts\python.exe')) { py -3.11 -m venv .venv_tts }
$venvPy = '.venv\Scripts\python.exe'
$ttsPy = '.venv_tts\Scripts\python.exe'

Write-Host "[1/6] Upgrading pip in both venvs..." -ForegroundColor Yellow
& $venvPy -m pip install --upgrade pip
& $ttsPy -m pip install --upgrade pip

Write-Host "[2/6] Installing CUDA PyTorch 2.4.1 + torchvision 0.19.1 (cu121)..." -ForegroundColor Yellow
& $venvPy -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
if ($LASTEXITCODE -ne 0) { Write-Host "CUDA torch install failed — trying cu124 index..." -ForegroundColor Yellow; & $venvPy -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124 }

Write-Host "[3/6] Installing main requirements (.venv)..." -ForegroundColor Yellow
& $venvPy -m pip install -r requirements-main.txt

Write-Host "[4/6] Installing isolated TTS requirements (.venv_tts)..." -ForegroundColor Yellow
& $ttsPy -m pip install -r requirements-tts.txt

Write-Host "[5/6] Cloning MarshallT-99/VALLR + downloading weights..." -ForegroundColor Yellow
if (-not (Test-Path 'external\VALLR\.git')) {
    New-Item -ItemType Directory -Force -Path external | Out-Null
    git clone --depth 1 https://github.com/MarshallT-99/VALLR.git external\VALLR
}
& $venvPy scripts\download_weights.py --timeout 900

if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env' }

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "WARNING: ffmpeg/ffprobe not found in PATH. Install ffmpeg (https://ffmpeg.org/download.html) and re-run." -ForegroundColor Red
}

Write-Host "[6/6] Verifying CUDA + running GPU smoke test..." -ForegroundColor Yellow
& $venvPy -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
& $venvPy scripts\gpu_smoke_test.py

Write-Host "Bootstrap finished. Start the app with run.bat" -ForegroundColor Green
