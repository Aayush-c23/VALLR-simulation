# Handoff Report

## What was built

A complete local web app at the repository root:

- **Backend (FastAPI)** — `backend/main.py`: job queue (single worker), polling telemetry,
  `/api/health`, `/api/samples`, `/api/process`, `/api/jobs/{id}`, `/api/history`, isolated
  `/api/test/fixture-job`, static SPA + `/media` and `/samples-media` serving.
- **Pipeline** — `backend/pipeline.py`: sequential stage orchestration, every ML stage runs in its
  own short-lived subprocess (RAM reclaimed per stage), per-stage telemetry, history persisted to
  `temp/history.json`, structured `weights_missing` / `tts_unavailable` handling, RAM cache flag.
- **Media** — `backend/media_utils.py`: FFmpeg normalize to 25 fps H.264 yuv420p, audio extraction
  to 16 kHz mono WAV, strict `-an` silent copy, ffprobe proof (0 audio streams), thumbnails.
- **Metrics** — `backend/metrics.py`: WER, CER, word-level diffs (equal/replace/insert/delete),
  match status, Block 2 → Block 3 change chips.
- **Workers** (all runnable standalone with `--input/--output` CLI flags):
  - `crop_worker.py` — MediaPipe FaceMesh face crop (VALLR input) + mouth ROI preview video +
    thumbnail; graceful center-crop fallback; no-face counting.
  - `vallr_worker.py` — real MarshallT-99/VALLR Stage 1 (VideoMAE + Conv1d + adapter + Wav2Vec2 CTC
    head) + Stage 2 (official LLM path w/ `<S2S>/<PHONEMES>/<TEXT>` prompt, or deterministic
    CMUdict Viterbi fallback tagged `dictionary_fallback`).
  - `llm_worker.py` — Block 3 cascade: OpenAI-compatible API → Ollama (2s probe) → local HF
    (GPU only unless `ALLOW_CPU_HF_LLM=true`) → `fallback_rule_cleaner`; structured change list.
  - `asr_worker.py` — faster-whisper on `audio.wav` only; silent/no-audio returns `has_audio:false`.
  - `tts_worker.py` — Chatterbox worker run via `.venv_tts`; `nano=True` attempted in `LAPTOP_CPU`,
    reference length guardrails (pad 1.0–5.5s → 6.5s, trim >15s, fallback for <1s/silent),
    `soundfile.write` output, laptop-safe guard against the 3.9 GB Turbo download.
- **Frontend** — `frontend/`: static modular HTML/CSS/ES6 SPA (no build step, no external CDNs):
  top status bar with hardware toggle/CUDA readout/pipeline pill/audio-strip pill/history button;
  input feed with webcam recording (MediaRecorder, live timer, 30s cap, audio toggle), upload,
  reference voice upload, sample clip buttons; mouth ROI preview; telemetry card with 5-stage
  stepper + per-stage latency + device/RAM; 3 stage decode cards (cyan/blue/violet accents,
  phoneme chips, confidence bar, sentence quotes, diff chips); ground-truth evaluation with
  color-coded word diffs, WER/CER/match badge; voice recreation A/B waveform players with custom
  Canvas/Web Audio players, voice-source selector, WAV download; footer (job id, silent path,
  audio-stream proof, RAM/cache-cleared); history drawer; fixture banner when using the isolated
  test hook.
- **Scripts** — `scripts/download_weights.py` (bounded GDrive download + auto status block in
  `MANUAL_NEXT_STEPS.md`, optional whisper prefetch), `scripts/gpu_smoke_test.py`,
  `scripts/bootstrap_gpu_pc.ps1`, `scripts/bootstrap_gpu_pc.sh`, `run.bat`, `run.sh`.
- **Tests** — `tests/test_laptop_safe.py` (9 pytest tests) + optional `tests/ui_check.py`.

## Verification results (this laptop, 16 GB RAM, CPU-only)

| Check | Result |
|---|---|
| pytest `tests/test_laptop_safe.py` | **9 passed** (31.9 s) |
| FFmpeg strict audio strip | normalized `silent.mp4` → ffprobe `0` audio streams, stdout empty |
| MediaPipe crop worker | OK on 3 s synthetic clip; 75 frames, 25 fps, audio_streams 0 |
| VALLR weights download | **696 MB downloaded** → `weights/vallr/vallr_pretrained.pth` |
| VALLR checkpoint | V1, 427 keys; strict `load_state_dict` → 0 missing / 0 unexpected |
| Real VALLR worker smoke test | `status=ok`, Stage 1 8.4 s on CPU (4 threads), Stage 2 dict fallback 1.4 s, RAM healthy |
| Real API job (`POST /api/process`, silent sample) | completed stages: crop 6.0 s, vallr_stage1 28.5 s, vallr_stage2 3.7 s, llm 4.7 s, asr silent, tts skipped in test session; `SILENT INPUT`; status `partial` (TTS skipped by test env) |
| FastAPI `/api/health` | profile `LAPTOP_CPU`, VALLR weights `present: true`, `.venv_tts` + chatterbox `true`, faster-whisper `true` |
| Playwright headless UI check (`tests/ui_check.py`, Chrome) | **UI_CHECK_PASSED** — fixture layout, 5/5 stepper done, WER 0.0% PERFECT MATCH, history drawer, both waveform players decoded, live sample job via real pipeline, zero page/console errors, **0 px mobile overflow at 390 px** |
| Chatterbox import in `.venv_tts` | `CHATTERBOX_IMPORT_OK 0.1.7`, torch 2.6.0+cpu |

Screenshots (not committed): `temp/ui_shots/desktop_fixture.png`, `laptop_fixture.png`,
`tablet_fixture.png`, `mobile_fixture.png`, `desktop_fixture_history.png`, `desktop_live_job.png`.

## Environment installed

- `.venv` (Python 3.11.9): torch 2.4.1+cpu, torchvision 0.19.1+cpu, transformers 4.44.2,
  numpy 1.26.4, mediapipe 0.10.21, opencv-python 4.10.0.84, fastapi 0.115.6, uvicorn 0.34.0,
  faster-whisper 1.1.1, jiwer 3.0.4, rapidfuzz 3.10.0, soundfile 0.12.1, pronouncing 0.2.0,
  gdown 5.2.0, pytest 8.3.4, httpx 0.28.1.
- `.venv_tts` (Python 3.11.9): chatterbox-tts 0.1.7, torch 2.6.0+cpu, torchaudio 2.6.0,
  transformers 5.2.0, soundfile 0.14.0, numpy 1.26.4.
- `external/VALLR`: cloned from https://github.com/MarshallT-99/VALLR.git (gitignored).
- FFmpeg/ffprobe 9.1 on PATH.

## VALLR wiring summary

- **Input framing:** `crop_worker.py` produces `face_crop.mp4` (224×224, 25 fps, H.264) per the
  official preprocessing flow (MediaPipe FaceMesh cropped/roll-corrected face, resized to 224×224,
  RGB). `vallr_worker.py` samples 16 frames uniformly (`np.linspace`) and feeds a float32 tensor
  `(1, 16, 3, 224, 224)` with raw 0–255 pixel values — matching VALLR's `load_videos` and
  `VideoMAE` input expectations.
- **Stage 1:** `Models/VALLR.py` V1 (VideoMAE default config + temporal downsampling adapter_dim=256
  + adapter + Wav2Vec2 CTC head, vocab_size=40); greedy CTC collapse (blank=0) → ARPAbet phoneme
  sequence; confidence = mean max-softmax over emitted phonemes.
- **Stage 2:** official path loads a fine-tuned causal LM from `weights/vallr/stage2_llm/` with
  the exact prompt from `Models/Llama.py` (`<S2S>\n<PHONEMES>\n...\n</PHONEMES>\n<TEXT>\n`).
  No public Stage 2 checkpoint exists, so the CMUdict Viterbi decoder (tagged
  `dictionary_fallback`) is active until one is placed there.

## What is left for manual action / GPU PC

See `MANUAL_NEXT_STEPS.md` for full commands. Summary:

1. **Stage 2 LLM checkpoint** — not published by VALLR; train with `Models/Llama.py` or supply a
   merged/LoRA model in `weights/vallr/stage2_llm/`.
2. **Chatterbox on the laptop** — installed chatterbox-tts 0.1.7 has no Nano variant; the worker
   requests `nano=True` and the laptop-safe guard returns `tts_unavailable` rather than
   downloading the 3.9 GB Turbo model on CPU. Use a Nano-capable package, set
   `CHATTERBOX_ALLOW_TURBO_CPU=true` (not recommended on 16 GB CPU), or run GPU_FULL on the GPU PC
   where Chatterbox-Turbo loads on CUDA. Voice recreation could therefore not be model-smoke-tested
   on this laptop tonight (import + worker guard verified, weights intentionally not downloaded).
3. **faster-whisper model cache** — downloads on first non-silent ASR run (or run
   `scripts/download_weights.py --prefetch-whisper`).
4. **Block 3 real LLM** — currently `fallback_rule_cleaner`; set OpenAI-compatible env vars or run
   Ollama `qwen2.5:3b`.
5. **GPU PC** — run `scripts/bootstrap_gpu_pc.ps1` (Windows) or `scripts/bootstrap_gpu_pc.sh`
   (Linux/WSL2); it installs CUDA PyTorch 2.4.1, both venvs, clones VALLR if needed, downloads
   weights, verifies CUDA, and runs `scripts/gpu_smoke_test.py`.

## Launch commands

```powershell
# Laptop (this machine) — app at http://127.0.0.1:8000
run.bat

# Tests
.venv\Scripts\python.exe -m pytest tests\test_laptop_safe.py -v

# GPU PC (Windows)
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_gpu_pc.ps1
run.bat
```

```bash
# GPU PC (Linux/WSL2)
bash scripts/bootstrap_gpu_pc.sh
./run.sh
```
