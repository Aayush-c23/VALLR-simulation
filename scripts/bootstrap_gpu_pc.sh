#!/usr/bin/env bash
# VALLR demo — one-command setup & verification for the GPU PC (Linux / WSL2)
set -euo pipefail
cd "$(dirname "$0")/.."
echo "=== VALLR demo — GPU PC bootstrap (Linux/WSL2) ==="

PY="${PYTHON:-python3.11}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "python3.11 not found. Install Python 3.11 and re-run." >&2
  exit 1
fi

[ -d .venv ] || "$PY" -m venv .venv
[ -d .venv_tts ] || "$PY" -m venv .venv_tts

.venv/bin/python -m pip install --upgrade pip
.venv_tts/bin/python -m pip install --upgrade pip

echo "[1/6] Installing CUDA PyTorch 2.4.1 (cu121)..."
.venv/bin/python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121 \
  || .venv/bin/python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

echo "[2/6] Installing main requirements..."
.venv/bin/python -m pip install -r requirements-main.txt

echo "[3/6] Installing isolated TTS requirements..."
.venv_tts/bin/python -m pip install -r requirements-tts.txt

echo "[4/6] Cloning MarshallT-99/VALLR..."
if [ ! -d external/VALLR/.git ]; then
  mkdir -p external
  git clone --depth 1 https://github.com/MarshallT-99/VALLR.git external/VALLR
fi

echo "[5/6] Downloading VALLR weights (bounded timeout)..."
.venv/bin/python scripts/download_weights.py --timeout 900 || true

[ -f .env ] || cp .env.example .env
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "WARNING: ffmpeg not found — install ffmpeg first (sudo apt install ffmpeg)."
fi

echo "[6/6] Verifying CUDA + running GPU smoke test..."
.venv/bin/python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
.venv/bin/python scripts/gpu_smoke_test.py || echo "Smoke test reported issues — check output above"

echo "Bootstrap finished. Start the app with ./run.sh"
