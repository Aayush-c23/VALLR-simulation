"""Central configuration: paths, hardware profiles, thread caps, asset discovery."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
WORKERS_DIR = BACKEND_DIR / "workers"
FRONTEND_DIR = ROOT / "frontend"
EXTERNAL_DIR = ROOT / "external"
VALLR_REPO_DIR = EXTERNAL_DIR / "VALLR"
WEIGHTS_DIR = ROOT / "weights"
VALLR_WEIGHTS_DIR = WEIGHTS_DIR / "vallr"
STAGE2_DIR_DEFAULT = VALLR_WEIGHTS_DIR / "stage2_llm"
SAMPLES_DIR = ROOT / "samples"
TEMP_DIR = ROOT / "temp"
HISTORY_FILE = TEMP_DIR / "history.json"

VALLR_WEIGHTS_URL = (
    "https://drive.google.com/file/d/14u7MRTxXL1psHMnlssw_Drq-zRMGC7zD/view?usp=sharing"
)
VALLR_WEIGHTS_FILENAME = "vallr_pretrained.pth"
VALLR_WEIGHTS_EXPECTED = VALLR_WEIGHTS_DIR / VALLR_WEIGHTS_FILENAME
VALLR_WEIGHTS_REL = "weights/vallr/vallr_pretrained.pth"
STAGE2_DIR_REL = "weights/vallr/stage2_llm"

# Working sentence-level visual-only engine (Auto-AVSR LRS3 visual, int8 ONNX).
AUTOAVSR_DIR = WEIGHTS_DIR / "autoavsr"
AUTOAVSR_DIR_REL = "weights/autoavsr"
AUTOAVSR_MODEL_FILENAME = "lipread_ctc.int8.onnx"
AUTOAVSR_TOKENS_FILENAME = "tokens.json"
AUTOAVSR_MEANFACE_FILENAME = "20words_mean_face.npy"
AUTOAVSR_MODEL_REL = f"{AUTOAVSR_DIR_REL}/{AUTOAVSR_MODEL_FILENAME}"
AUTOAVSR_REPO_URL = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx"
AUTOAVSR_MEANFACE_URL = (
    "https://raw.githubusercontent.com/mpc001/auto_avsr/main/"
    "preparation/detectors/mediapipe/20words_mean_face.npy"
)


def display_path(p: Any) -> str:
    """Portable display path: project-relative POSIX when inside the repo."""
    if p is None:
        return ""
    try:
        path = Path(str(p))
        if path.is_absolute():
            try:
                return path.relative_to(ROOT).as_posix()
            except Exception:
                return path.name
        return str(p).replace("\\", "/")
    except Exception:
        return str(p)

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
MAIN_PYTHON = Path(sys.executable)


def _tts_python() -> Path:
    if os.name == "nt":
        return ROOT / ".venv_tts" / "Scripts" / "python.exe"
    return ROOT / ".venv_tts" / "bin" / "python"


TTS_PYTHON = _tts_python()
TTS_VENV_DIR = ROOT / ".venv_tts"
TTS_PYTHON_REL = ".venv_tts/Scripts/python.exe" if os.name == "nt" else ".venv_tts/bin/python"
MAIN_VENV_DIR = ROOT / ".venv"

# ---------------------------------------------------------------------------
# Hardware profile
# ---------------------------------------------------------------------------

CUDA_PROBE_CACHE: Optional[Dict[str, Any]] = None


def probe_cuda() -> Dict[str, Any]:
    """Probe CUDA in a short-lived subprocess so the server never imports torch."""
    global CUDA_PROBE_CACHE
    if CUDA_PROBE_CACHE is not None:
        return CUDA_PROBE_CACHE

    code = (
        "import json\n"
        "try:\n"
        "    import torch\n"
        "    cuda = bool(torch.cuda.is_available())\n"
        "    name = torch.cuda.get_device_name(0) if cuda else None\n"
        "    print(json.dumps({'cuda': cuda, 'name': name, 'torch': torch.__version__}))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'cuda': False, 'name': None, 'torch': None, 'error': str(e)}))\n"
    )
    info = {"cuda": False, "name": None, "torch": None}
    try:
        proc = subprocess.run(
            [str(MAIN_PYTHON), "-c", code],
            capture_output=True,
            text=True,
            timeout=40,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        lines = [l for l in proc.stdout.strip().splitlines() if l.strip()]
        if lines:
            info = json.loads(lines[-1])
    except Exception as exc:
        info = {"cuda": False, "name": None, "torch": None, "error": str(exc)}
    CUDA_PROBE_CACHE = info
    return info


def cuda_available() -> bool:
    return bool(probe_cuda().get("cuda"))


def resolve_hw_mode(requested: Optional[str] = None) -> str:
    """Return 'LAPTOP_CPU' or 'GPU_FULL'. Requested mode forces that profile."""
    if requested:
        req = requested.strip().upper()
        if req in ("LAPTOP_CPU", "CPU", "LAPTOP"):
            return "LAPTOP_CPU"
        if req in ("GPU_FULL", "GPU", "CUDA"):
            return "GPU_FULL"
    raw = os.getenv("VALLR_HW_MODE", "auto").strip().upper()
    if raw in ("LAPTOP_CPU", "CPU", "LAPTOP"):
        return "LAPTOP_CPU"
    if raw in ("GPU_FULL", "GPU", "CUDA"):
        return "GPU_FULL"
    return "GPU_FULL" if cuda_available() else "LAPTOP_CPU"


def cpu_threads() -> int:
    try:
        return max(1, int(os.getenv("VALLR_CPU_THREADS", "4")))
    except ValueError:
        return 4


def ffmpeg_threads() -> int:
    try:
        return max(1, int(os.getenv("VALLR_FFMPEG_THREADS", "2")))
    except ValueError:
        return 2


def apply_thread_env(mode: Optional[str] = None) -> Dict[str, str]:
    """Return env overrides that enforce the laptop thread caps.

    Mutates os.environ only for values not already set by the user.
    """
    mode = resolve_hw_mode(mode)
    env = {
        "VALLR_JOB_HW_MODE": mode,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    }
    if mode == "LAPTOP_CPU":
        n = str(cpu_threads())
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "TOKENIZERS_PARALLELISM",
        ):
            if key == "TOKENIZERS_PARALLELISM":
                env[key] = "false"
            else:
                env[key] = os.environ.get(key, n)
        env["OMP_NUM_THREADS"] = n
        env["MKL_NUM_THREADS"] = n
        env["OPENBLAS_NUM_THREADS"] = n
    return env


def worker_env(mode: Optional[str] = None) -> Dict[str, str]:
    env = os.environ.copy()
    env.update(apply_thread_env(mode))
    return env


# ---------------------------------------------------------------------------
# Asset discovery
# ---------------------------------------------------------------------------


def find_vallr_weights() -> Optional[Path]:
    explicit = os.getenv("VALLR_VALLR_WEIGHTS")
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_file():
            return p
        return None
    for pattern in ("*.pth", "*.pt", "*.safetensors"):
        for p in sorted(VALLR_WEIGHTS_DIR.glob(pattern)):
            if p.is_file():
                return p
    return None


def find_stage2_dir() -> Optional[Path]:
    explicit = os.getenv("VALLR_STAGE2_DIR")
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_dir() and (p / "config.json").is_file():
            return p
        return None
    for candidate in (
        STAGE2_DIR_DEFAULT,
        VALLR_WEIGHTS_DIR / "llama_phonemes_to_text_lora_merged",
        VALLR_WEIGHTS_DIR / "llama_phonemes_to_text_lora",
    ):
        if candidate.is_dir() and (candidate / "config.json").is_file():
            return candidate
    return None


def find_autoavsr_assets() -> Dict[str, Any]:
    """Locate the Auto-AVSR LRS3 visual ONNX model + tokens + mean-face reference."""
    explicit = os.getenv("VALLR_AUTOAVSR_DIR")
    if explicit:
        base = Path(explicit)
        if not base.is_absolute():
            base = ROOT / base
    else:
        base = AUTOAVSR_DIR
    model = base / AUTOAVSR_MODEL_FILENAME
    tokens = base / AUTOAVSR_TOKENS_FILENAME
    meanface = base / AUTOAVSR_MEANFACE_FILENAME
    present = model.is_file() and tokens.is_file() and meanface.is_file()
    return {
        "present": present,
        "dir": base,
        "model": model,
        "tokens": tokens,
        "meanface": meanface,
        "missing": [
            name
            for name, p in (
                (AUTOAVSR_MODEL_FILENAME, model),
                (AUTOAVSR_TOKENS_FILENAME, tokens),
                (AUTOAVSR_MEANFACE_FILENAME, meanface),
            )
            if not p.is_file()
        ],
    }


def resolve_visual_engine() -> str:
    """'auto_avsr' when the working ONNX engine is installed, else 'vallr'.

    VALLR_VISUAL_ENGINE=vallr forces the original VALLR checkpoint path.
    """
    choice = os.getenv("VALLR_VISUAL_ENGINE", "auto").strip().lower()
    if choice == "vallr":
        return "vallr"
    if find_autoavsr_assets()["present"]:
        return "auto_avsr"
    return "vallr"


def tts_venv_status() -> Dict[str, Any]:
    python_exists = TTS_PYTHON.is_file()
    chatterbox_dir = None
    if python_exists:
        if os.name == "nt":
            site = TTS_VENV_DIR / "Lib" / "site-packages"
        else:
            site = TTS_VENV_DIR / "lib"
        if site.is_dir():
            for p in site.glob("**/chatterbox"):
                if p.is_dir():
                    chatterbox_dir = p
                    break
    tts_rel = ".venv_tts/Scripts/python.exe" if os.name == "nt" else ".venv_tts/bin/python"
    return {
        "python_path": tts_rel,
        "venv_present": python_exists,
        "chatterbox_installed": chatterbox_dir is not None,
    }


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _ffmpeg_version() -> Optional[str]:
    try:
        proc = subprocess.run(
            [FFMPEG, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        first = proc.stdout.splitlines()[0] if proc.stdout else ""
        return first.strip() or None
    except Exception:
        return None


def _ollama_probe() -> Dict[str, Any]:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        import urllib.request

        with urllib.request.urlopen(f"{host}/api/tags", timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            models = [m.get("name") for m in data.get("models", []) if isinstance(m, dict)]
            return {"reachable": True, "host": host, "models": models}
    except Exception:
        return {"reachable": False, "host": host, "models": []}


def llm_config_info() -> Dict[str, Any]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    api_base = os.getenv("LLM_API_BASE", "").strip()
    return {
        "api_configured": bool(api_key and api_base),
        "api_base": api_base or None,
        "api_model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
        "ollama_host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        "allow_cpu_hf_llm": os.getenv("ALLOW_CPU_HF_LLM", "false").lower() == "true",
        "hf_model": os.getenv("HF_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
    }


def asset_status() -> Dict[str, Any]:
    weights = find_vallr_weights()
    stage2 = find_stage2_dir()
    tts = tts_venv_status()
    autoavsr = find_autoavsr_assets()
    main_site = None
    if os.name == "nt":
        main_site = MAIN_VENV_DIR / "Lib" / "site-packages"
    return {
        "visual_engine": resolve_visual_engine(),
        "auto_avsr": {
            "present": autoavsr["present"],
            "path": display_path(autoavsr["model"]) if autoavsr["present"] else None,
            "expected_path": AUTOAVSR_MODEL_REL,
            "expected_paths": [
                AUTOAVSR_MODEL_REL,
                f"{AUTOAVSR_DIR_REL}/{AUTOAVSR_TOKENS_FILENAME}",
                f"{AUTOAVSR_DIR_REL}/{AUTOAVSR_MEANFACE_FILENAME}",
            ],
            "missing": autoavsr["missing"],
            "download_url": AUTOAVSR_REPO_URL,
            "license": "LRS3 / TED research-only, non-commercial (Auto-AVSR LRS3_V_WER19.1 derivative)",
            "manual_hint": (
                "Download lipread_ctc.int8.onnx + tokens.json from "
                f"{AUTOAVSR_REPO_URL} and 20words_mean_face.npy from the auto_avsr "
                f"repository into {AUTOAVSR_DIR_REL}/, or run scripts/download_weights.py"
            ),
        },
        "vallr": {
            "present": weights is not None,
            "path": display_path(weights) if weights else None,
            "expected_path": VALLR_WEIGHTS_REL,
            "download_url": VALLR_WEIGHTS_URL,
            "manual_hint": (
                f"Download the pretrained VALLR checkpoint from {VALLR_WEIGHTS_URL} "
                f"and save it to {VALLR_WEIGHTS_REL}"
            ),
        },
        "stage2": {
            "present": stage2 is not None,
            "path": display_path(stage2) if stage2 else None,
            "expected_path": STAGE2_DIR_REL,
            "manual_hint": (
                "Stage 2 (phoneme-to-sentence LLM) weights are not shipped in the public repo. "
                "Fine-tune with external/VALLR/Models/Llama.py or place a merged/LoRA model in "
                f"{STAGE2_DIR_REL}. A deterministic CMUdict decoder is used as fallback."
            ),
        },
        "tts": {
            **tts,
            "expected_package": "chatterbox-tts",
            "manual_hint": (
                f"Run: {tts['python_path']} -m pip install chatterbox-tts soundfile"
            ),
        },
        "ffmpeg": {"path": "ffmpeg (PATH)", "ffprobe": "ffprobe (PATH)", "version": _ffmpeg_version()},
        "faster_whisper": {
            "installed": _module_available("faster_whisper"),
            "cpu_model": os.getenv("WHISPER_CPU_MODEL", "tiny.en"),
            "gpu_model": os.getenv("WHISPER_GPU_MODEL", "small.en"),
        },
        "mediapipe": {"installed": _module_available("mediapipe")},
        "llm": llm_config_info(),
    }


def ensure_dirs() -> None:
    for p in (WEIGHTS_DIR, VALLR_WEIGHTS_DIR, SAMPLES_DIR, TEMP_DIR):
        p.mkdir(parents=True, exist_ok=True)
