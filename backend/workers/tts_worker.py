"""Chatterbox zero-shot voice-cloning worker.

Runs inside the isolated `.venv_tts` environment (Python 3.11) so its
numpy/torch/torchaudio pins never conflict with VALLR's `.venv`.

LAPTOP_CPU -> Chatterbox-Nano (110M, nano=True, device="cpu")
GPU_FULL   -> Chatterbox-Turbo (350M, device="cuda")

Writes WAV output with soundfile.write() (avoids torchcodec/FFmpeg backend errors).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402

TARGET_REF_SECONDS = 6.5
MIN_REF_SECONDS = 1.0
PAD_BELOW_SECONDS = 5.5
MAX_REF_SECONDS = 15.0


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


def _turbo_cached() -> bool:
    """True when the ~3.9 GB Chatterbox-Turbo snapshot is already in the HF cache."""
    try:
        hub = os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE")
        if hub:
            base = Path(hub)
        else:
            hf_home = os.getenv("HF_HOME")
            base = (Path(hf_home) / "hub") if hf_home else Path.home() / ".cache" / "huggingface" / "hub"
        repo = base / "models--ResembleAI--chatterbox-turbo"
        if not repo.is_dir():
            return False
        for p in repo.rglob("t3_turbo_v1.safetensors"):
            if p.is_file() and p.stat().st_size > 100_000_000:
                return True
    except Exception:
        pass
    return False


def _turbo_file() -> Path | None:
    """Locate chatterbox/tts_turbo.py without importing the (heavy) package."""
    try:
        import importlib.util

        spec = importlib.util.find_spec("chatterbox")
        if not spec or not spec.submodule_search_locations:
            return None
        for loc in spec.submodule_search_locations:
            f = Path(loc) / "tts_turbo.py"
            if f.is_file():
                return f
    except Exception:
        return None
    return None


def _nano_supported() -> bool:
    """Check the installed chatterbox tts_turbo source for a Nano variant without importing torch."""
    f = _turbo_file()
    if f is None:
        return False
    try:
        return "nano" in f.read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        return True


def _prepare_reference(ref_path: Path, out_dir: Path):
    """Validate, trim, or pad the reference clip. Returns (path_or_None, info dict)."""
    info = {"input": str(ref_path), "used": False, "padded": False, "trimmed": False, "note": ""}
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(ref_path), dtype="float32", always_2d=True)
        if data.size == 0 or sr <= 0:
            info["note"] = "reference clip is empty"
            return None, info
        mono = data.mean(axis=1)
        dur = len(mono) / float(sr)
        rms = float(np.sqrt(np.mean(mono ** 2)))
        info["duration_in"] = round(dur, 3)
        info["rms"] = round(rms, 5)
        if dur < MIN_REF_SECONDS or rms < 0.002:
            info["note"] = "reference clip too short or silent; falling back to default voice"
            return None, info

        if dur > MAX_REF_SECONDS:
            target = min(10.0, MAX_REF_SECONDS - 5.0)
            mono = mono[: int(target * sr)].copy()
            fade = min(len(mono), int(0.05 * sr))
            if fade > 0:
                mono[:fade] *= np.linspace(0.0, 1.0, fade, dtype="float32")
                mono[-fade:] *= np.linspace(1.0, 0.0, fade, dtype="float32")
            info["trimmed"] = True
            info["duration_out"] = round(len(mono) / float(sr), 3)
            out = out_dir / "ref_prepared.wav"
            sf.write(str(out), mono, sr, subtype="PCM_16")
            info["used"] = True
            return out, info

        if dur < PAD_BELOW_SECONDS:
            target_len = int(TARGET_REF_SECONDS * sr)
            gap_len = int(0.08 * sr)
            gap = np.zeros(gap_len, dtype="float32")
            pieces = []
            total = 0
            while total < target_len:
                pieces.append(mono)
                total += len(mono)
                if total < target_len:
                    pieces.append(gap)
                    total += gap_len
            joined = np.concatenate(pieces)[:target_len].copy()
            fade = min(len(joined), int(0.04 * sr))
            if fade > 0:
                joined[:fade] *= np.linspace(0.0, 1.0, fade, dtype="float32")
                joined[-fade:] *= np.linspace(1.0, 0.0, fade, dtype="float32")
            info["padded"] = True
            info["duration_out"] = round(len(joined) / float(sr), 3)
            info["note"] = f"reference clip padded from {dur:.2f}s to {len(joined) / sr:.2f}s"
            out = out_dir / "ref_padded.wav"
            sf.write(str(out), joined, sr, subtype="PCM_16")
            info["used"] = True
            return out, info

        info["used"] = True
        info["duration_out"] = round(dur, 3)
        return ref_path, info
    except Exception as exc:
        info["note"] = f"reference inspection failed: {exc}"
        return None, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--output", required=True, help="recreated.wav path")
    ap.add_argument("--result", default=None, help="result JSON path")
    ap.add_argument("--voice-source", default="clone_input", choices=["clone_input", "upload_ref", "default"])
    ap.add_argument("--ref-audio", default=None)
    ap.add_argument("--mode", default=None)
    args = ap.parse_args()

    started = time.perf_counter()
    output_path = Path(args.output)
    result_path = Path(args.result) if args.result else output_path.with_suffix(".json")
    text = (args.text or "").strip()
    mode = config.resolve_hw_mode(args.mode or os.getenv("VALLR_JOB_HW_MODE"))
    device = "cpu"
    if mode == "GPU_FULL" and config.cuda_available():
        device = "cuda"
    elif os.getenv("CHATTERBOX_DEVICE"):
        device = os.getenv("CHATTERBOX_DEVICE", device)

    base_result = {
        "status": "ok",
        "output_path": str(output_path),
        "voice_source_requested": args.voice_source,
        "device": device,
        "mode": mode,
    }

    if not text:
        base_result.update({"status": "skipped", "note": "No text to synthesize."})
        base_result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        _write_result(result_path, base_result)
        return 0

    if mode == "LAPTOP_CPU":
        allow_turbo_cpu = os.getenv("CHATTERBOX_ALLOW_TURBO_CPU", "false").lower() in ("1", "true", "yes")
        turbo_file = _turbo_file()
        if turbo_file is None:
            base_result.update(
                {
                    "status": "tts_unavailable",
                    "error": "chatterbox.tts_turbo is not importable in .venv_tts.",
                    "expected_package": "chatterbox-tts",
                    "expected_venv": ".venv_tts",
                    "manual_hint": (
                        f"Install chatterbox in the isolated TTS venv: {config.TTS_PYTHON_REL} -m pip install chatterbox-tts soundfile"
                    ),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            )
            _write_result(result_path, base_result)
            return 0
        if not (_nano_supported() or allow_turbo_cpu or _turbo_cached()):
            base_result.update(
                {
                    "status": "tts_unavailable",
                    "error": "Installed chatterbox-tts does not support nano=True (Chatterbox-Nano).",
                    "expected_package": "chatterbox-tts build exposing Chatterbox-Nano (from_pretrained(device='cpu', nano=True))",
                    "expected_path": "Hugging Face cache: ResembleAI/chatterbox-turbo (~3.9 GB)",
                    "nano_supported": False,
                    "manual_hint": (
                        "Laptop-safe guard: the installed chatterbox-tts 0.1.7 has no Nano model and "
                        "Chatterbox-Turbo is ~3.9 GB (needs GPU_FULL). Install a chatterbox-tts build "
                        "that supports nano=True, run on the GPU PC, or set CHATTERBOX_ALLOW_TURBO_CPU=true "
                        "to force the Turbo model on CPU."
                    ),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            )
            _write_result(result_path, base_result)
            return 0

    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore
    except Exception as exc:
        base_result.update(
            {
                "status": "tts_unavailable",
                "error": f"{type(exc).__name__}: {exc}",
                "expected_package": "chatterbox-tts",
                "expected_venv": ".venv_tts",
                "manual_hint": (
                    f"Install chatterbox in the isolated TTS venv: {config.TTS_PYTHON_REL} -m pip install chatterbox-tts soundfile"
                ),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
        _write_result(result_path, base_result)
        return 0

    # Reference selection + short-clip guardrail
    ref_used = None
    ref_info: dict = {"used": False, "note": ""}
    if args.voice_source in ("clone_input", "upload_ref") and args.ref_audio:
        ref_path = Path(args.ref_audio)
        if ref_path.is_file():
            ref_used, ref_info = _prepare_reference(ref_path, output_path.parent)
        else:
            ref_info["note"] = "reference audio path not found; using default voice"

    model_label = "chatterbox-turbo-nano" if mode == "LAPTOP_CPU" else "chatterbox-turbo"
    try:
        import soundfile as sf

        try:
            if mode == "LAPTOP_CPU":
                model = ChatterboxTurboTTS.from_pretrained(device=device, nano=True)
            else:
                model = ChatterboxTurboTTS.from_pretrained(device=device)
        except TypeError:
            # Installed chatterbox-tts build does not expose the Nano variant
            # (PyPI 0.1.7 only ships Chatterbox-Turbo, ~3.9 GB of weights).
            allow_turbo_cpu = os.getenv("CHATTERBOX_ALLOW_TURBO_CPU", "false").lower() in ("1", "true", "yes")
            if mode == "LAPTOP_CPU" and not (allow_turbo_cpu or _turbo_cached()):
                base_result.update(
                    {
                        "status": "tts_unavailable",
                        "error": "Installed chatterbox-tts does not support nano=True (Chatterbox-Nano).",
                        "expected_package": "chatterbox-tts build exposing Chatterbox-Nano (from_pretrained(device='cpu', nano=True))",
                        "expected_path": "Hugging Face cache: ResembleAI/chatterbox-turbo (~3.9 GB)",
                        "nano_supported": False,
                        "manual_hint": (
                            "Laptop-safe guard: the installed chatterbox-tts 0.1.7 has no Nano model and "
                            "Chatterbox-Turbo is ~3.9 GB (needs GPU_FULL). Install a chatterbox-tts build "
                            "that supports nano=True, run on the GPU PC, or set CHATTERBOX_ALLOW_TURBO_CPU=true "
                            "to force the Turbo model on CPU."
                        ),
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    }
                )
                _write_result(result_path, base_result)
                return 0
            model = ChatterboxTurboTTS.from_pretrained(device=device)
            model_label = "chatterbox-turbo"

        gen_kwargs = {}
        if ref_used is not None:
            gen_kwargs["audio_prompt_path"] = str(ref_used)
        try:
            wav = model.generate(text, **gen_kwargs)
        except TypeError:
            if gen_kwargs:
                wav = model.generate(text)
                ref_info["note"] = (ref_info.get("note") or "") + " audio_prompt_path unsupported; default voice used"
            else:
                raise

        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().float().numpy()
        try:
            import numpy as np

            arr = np.asarray(wav, dtype="float32").squeeze()
        except Exception:
            arr = wav
        sr = int(getattr(model, "sr", 24000) or 24000)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), arr, sr, subtype="PCM_16")

        duration = float(len(arr)) / float(sr) if hasattr(arr, "__len__") else 0.0
        base_result.update(
            {
                "status": "ok",
                "output_path": str(output_path),
                "model": model_label,
                "sample_rate": sr,
                "duration": round(duration, 3),
                "voice_source_used": "cloned_reference" if ref_used is not None else "default_voice",
                "ref_used": bool(ref_used is not None),
                "ref_padded": bool(ref_info.get("padded")),
                "fallback_default_voice": bool(args.voice_source != "default" and ref_used is None),
                "ref_info": ref_info,
                "note": ref_info.get("note", ""),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
    except Exception as exc:
        base_result.update(
            {
                "status": "tts_error",
                "error": f"{type(exc).__name__}: {exc}",
                "model": model_label,
                "expected_package": "chatterbox-tts",
                "manual_hint": (
                    "Chatterbox downloads weights from Hugging Face on first run. Ensure the GPU PC "
                    "has internet access (or pre-cache the model) and that chatterbox-tts is installed in .venv_tts."
                ),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
    _write_result(result_path, base_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
