"""Download pretrained VALLR weights from the official Google Drive link.

Bounded timeout, non-blocking: if the download fails (quota, confirmation page,
network issue) the exact URL, target path and manual command are written into
MANUAL_NEXT_STEPS.md and the script exits cleanly.

Usage:
  .venv/Scripts/python.exe scripts/download_weights.py
  .venv/Scripts/python.exe scripts/download_weights.py --timeout 180
  .venv/Scripts/python.exe scripts/download_weights.py --prefetch-whisper
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights" / "vallr"
TARGET = WEIGHTS_DIR / "vallr_pretrained.pth"
FILE_ID = "14u7MRTxXL1psHMnlssw_Drq-zRMGC7zD"
DRIVE_URL = "https://drive.google.com/file/d/14u7MRTxXL1psHMnlssw_Drq-zRMGC7zD/view?usp=sharing"
DIRECT_URL = f"https://drive.google.com/uc?id={FILE_ID}&export=download"
MANUAL_FILE = ROOT / "MANUAL_NEXT_STEPS.md"
START_MARK = "<!-- AUTO_WEIGHT_STATUS_START -->"
END_MARK = "<!-- AUTO_WEIGHT_STATUS_END -->"


def _write_auto_status(success: bool, detail: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if success:
        block = (
            f"{START_MARK}\n"
            f"### VALLR weights download status — {stamp}\n\n"
            f"- Status: **downloaded** to `weights/vallr/vallr_pretrained.pth`.\n"
            f"- Stage 2 LLM weights are still a separate manual item (see below).\n\n"
            f"{END_MARK}"
        )
    else:
        block = (
            f"{START_MARK}\n"
            f"### VALLR weights download status — {stamp}\n\n"
            f"- Status: **automatic download did not complete** ({detail}).\n"
            f"- Official Google Drive link: {DRIVE_URL}\n"
            f"- Direct download URL: {DIRECT_URL}\n"
            f"- Expected destination path: `weights/vallr/vallr_pretrained.pth`\n"
            f"- Manual command (after installing gdown in `.venv`):\n"
            f"  ```bash\n"
            f"  .venv/Scripts/python.exe -m gdown \"{DIRECT_URL}\" -O weights/vallr/vallr_pretrained.pth\n"
            f"  ```\n"
            f"- Or download the file in a browser from the Drive link and save it as\n"
            f"  `weights/vallr/vallr_pretrained.pth`. No code changes are needed afterwards.\n\n"
            f"{END_MARK}"
        )
    existing = ""
    if MANUAL_FILE.is_file():
        existing = MANUAL_FILE.read_text(encoding="utf-8")
    if START_MARK in existing and END_MARK in existing:
        pre = existing.split(START_MARK)[0]
        post = existing.split(END_MARK, 1)[1]
        MANUAL_FILE.write_text(pre + block + post, encoding="utf-8")
    else:
        MANUAL_FILE.write_text(existing.rstrip() + "\n\n" + block + "\n", encoding="utf-8")


def _looks_like_html(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            head = f.read(512).lstrip().lower()
        return head.startswith(b"<!doctype html") or head.startswith(b"<html")
    except Exception:
        return False


def download_vallr(timeout: int) -> bool:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET.is_file() and TARGET.stat().st_size > 1_000_000 and not _looks_like_html(TARGET):
        print(f"[ok] VALLR weights already present: {TARGET}")
        _write_auto_status(True, "already present")
        return True

    cmd = [sys.executable, "-m", "gdown", DIRECT_URL, "-O", str(TARGET)]
    print(f"[info] downloading VALLR weights (timeout {timeout}s) -> {TARGET}")
    started = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        detail = f"timed out after {timeout}s"
        print(f"[warn] {detail}")
        if TARGET.exists() and TARGET.stat().st_size < 1_000_000:
            TARGET.unlink(missing_ok=True)
        _write_auto_status(False, detail)
        return False
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        print(f"[warn] download failed: {detail}")
        _write_auto_status(False, detail)
        return False

    elapsed = round(time.time() - started, 1)
    if TARGET.is_file() and TARGET.stat().st_size > 1_000_000 and not _looks_like_html(TARGET):
        size_mb = TARGET.stat().st_size / (1024 * 1024)
        print(f"[ok] downloaded VALLR weights ({size_mb:.1f} MB in {elapsed}s)")
        _write_auto_status(True, f"{size_mb:.1f} MB")
        return True

    tail = (proc.stderr or proc.stdout or "").strip()[-400:]
    if TARGET.exists():
        TARGET.unlink(missing_ok=True)
    detail = f"gdown rc={proc.returncode}; {tail or 'no file produced'}"
    print(f"[warn] VALLR weights not available automatically: {detail}")
    print(f"[info] exact URL: {DRIVE_URL}")
    print(f"[info] expected path: {TARGET}")
    _write_auto_status(False, f"gdown rc={proc.returncode}")
    return False


def prefetch_whisper(timeout: int = 180) -> bool:
    """Optional: pre-download faster-whisper tiny.en into the Hugging Face cache."""
    code = (
        "from faster_whisper import WhisperModel; "
        "WhisperModel('tiny.en', device='cpu', compute_type='int8'); "
        "print('WHISPER_OK')"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
        ok = proc.returncode == 0 and "WHISPER_OK" in proc.stdout
        print("[ok] faster-whisper tiny.en cached" if ok else f"[warn] whisper prefetch failed: {proc.stderr[-200:]}")
        return ok
    except Exception as exc:
        print(f"[warn] whisper prefetch failed: {exc}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=180, help="hard timeout per download attempt (seconds)")
    ap.add_argument("--prefetch-whisper", action="store_true", help="also pre-download faster-whisper tiny.en")
    ap.add_argument("--prefetch-chatterbox", action="store_true",
                    help="pre-download Chatterbox Turbo weights from Hugging Face (large; GPU PC only recommended)")
    args = ap.parse_args()

    ok = download_vallr(args.timeout)
    print("[info] Chatterbox weights (ResembleAI/chatterbox-turbo) download from Hugging Face on first TTS run.")
    print("[info] faster-whisper models download from Hugging Face on first ASR run.")
    if args.prefetch_whisper:
        prefetch_whisper(min(args.timeout, 180))
    if args.prefetch_chatterbox:
        print("[info] Chatterbox prefetch requested — run it inside .venv_tts on the GPU PC.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
