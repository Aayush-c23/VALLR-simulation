#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PORT="${VALLR_PORT:-8000}"

if [ ! -x ".venv/bin/python" ]; then
  echo "[VALLR] .venv not found. See README_SETUP.md for setup steps." >&2
  exit 1
fi

[ -f .env ] || cp .env.example .env

export OMP_NUM_THREADS="${VALLR_CPU_THREADS:-4}"
export MKL_NUM_THREADS="${VALLR_CPU_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${VALLR_CPU_THREADS:-4}"

echo "Starting VALLR Visual Speech Recognition demo on http://127.0.0.1:${PORT}"
exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port "$PORT"
