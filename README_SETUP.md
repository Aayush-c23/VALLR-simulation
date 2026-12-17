# VALLR Visual Speech Recognition & Voice Recreation Demo

An end-to-end local demo for English **visual speech recognition (lip-reading)** using a working
sentence-level visual CTC engine (**Auto-AVSR LRS3 visual, int8 ONNX**) with the original
**MarshallT-99/VALLR** checkpoint kept as a fallback, plus zero-shot voice recreation with
**resemble-ai/chatterbox** and ground-truth evaluation with **faster-whisper**.

> Why Auto-AVSR by default? The public VALLR checkpoint is word-level with only 8 CTC steps per
> 16-frame input (upstream issues #2, #3) and a reproduction on real LRS3 clips reports ~97%
> phoneme error (upstream issue #5). We reproduced the same near-random phonemes. The VALLR worker
> remains fully wired (`VALLR_VISUAL_ENGINE=vallr` forces it); Auto-AVSR becomes the active engine
> whenever its ONNX assets are present in `weights/autoavsr/`.

The app runs a single FastAPI server that serves a warm neo-brutalist editorial single-page
frontend and orchestrates isolated worker subprocesses:

```
video ──► normalize (25 fps H.264) ──► audio.wav (16 kHz mono, kept for ASR + voice clone)
                                     └► silent.mp4 (ffmpeg -an, ffprobe-verified 0 audio streams)
silent.mp4 ──► crop_worker.py (MediaPipe FaceMesh: face_crop.mp4 + mouth_roi.mp4 preview)
silent.mp4 ──► lipread_worker.py  (Auto-AVSR LRS3 int8 ONNX, primary visual engine)
                 ├─ Block 1: ARPAbet phonemes derived from the recognised words
                 └─ Block 2: raw sentence from greedy CTC decode
face_crop.mp4 ─► vallr_worker.py  (fallback when Auto-AVSR assets are missing / forced)
Block 1 + 2 ──► llm_worker.py ──► Block 3 refined sentence + word-level change list
audio.wav  ──► asr_worker.py (faster-whisper, beam 5) ──► ground-truth transcript (WER / CER)
Block 3 ──► tts_worker.py (isolated .venv_tts, Chatterbox) ──► recreated.wav
```

Every heavy ML stage runs in a short-lived subprocess so RAM/VRAM is returned to the OS when the
stage completes. Jobs are serialized (one at a time) by the FastAPI server.

## Repository layout

```
backend/
  config.py           hardware profiles, paths, thread caps, asset discovery
  media_utils.py      FFmpeg normalization / audio extraction / strict audio-strip proof
  metrics.py          WER, CER, word-level diff, Block2→Block3 change list
  pipeline.py         sequential stage orchestrator, subprocess runner, telemetry, history, fixture
  main.py             FastAPI server, job queue, polling endpoints, static + media serving
  workers/
    crop_worker.py    MediaPipe FaceMesh face + mouth ROI cropper
    lipread_worker.py Auto-AVSR LRS3 visual CTC (int8 ONNX) — primary sentence-level engine
    vallr_worker.py   VALLR Stage 1 (phoneme CTC) + Stage 2 (sentence reconstruction) — fallback
    llm_worker.py     Block 3 viseme/homophone post-processor
    asr_worker.py     faster-whisper transcription (audio.wav only)
    tts_worker.py     Chatterbox zero-shot voice cloning (runs in .venv_tts)
frontend/             static warm neo-brutalist editorial SPA (index.html, styles.css, app.js, api.js, waveform.js)
external/VALLR/       clone of https://github.com/MarshallT-99/VALLR (gitignored)
weights/autoavsr/     Auto-AVSR ONNX model + tokens + mean-face reference (gitignored)
weights/vallr/        VALLR fallback checkpoint + optional Stage 2 LLM directory (gitignored)
samples/              real built-in speech demo clips (see samples/README.md)
scripts/
  download_weights.py       VALLR + Auto-AVSR downloads with bounded timeouts
  evaluate_clip.py          single-clip accuracy report through the active engine
  gpu_smoke_test.py         full-pipeline smoke test for the GPU PC
  bootstrap_gpu_pc.ps1/.sh  one-command GPU PC setup + verification
tests/
  test_laptop_safe.py       laptop-safe automated tests (pytest)
  test_accuracy.py          WER regression tests on the real bundled speech clips
  ui_check.py               optional Playwright headless UI check
temp/                 per-job artifacts + history.json (gitignored)
run.bat / run.sh      single-command launcher (http://127.0.0.1:8000)
```

## Requirements

- Python **3.11** (main `.venv` and isolated `.venv_tts`)
- **FFmpeg + ffprobe** on PATH
- git (to clone VALLR)
- Windows 10/11 or Linux/WSL2
- A browser with `MediaRecorder` + Web Audio API (Chrome/Edge recommended for webcam recording)

Node is not required: the frontend is modular HTML/CSS/ES6 modules served directly by FastAPI.

## Laptop setup (16 GB RAM, CPU-only)

```powershell
# 1. Clone the VALLR repo next to this project
git clone --depth 1 https://github.com/MarshallT-99/VALLR.git external\VALLR

# 2. Main env (FastAPI + VALLR + MediaPipe + faster-whisper)
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-torch-cpu.txt
.venv\Scripts\python.exe -m pip install -r requirements-main.txt

# 3. Isolated TTS env (so chatterbox pins never break VALLR)
py -3.11 -m venv .venv_tts
.venv_tts\Scripts\python.exe -m pip install --upgrade pip
.venv_tts\Scripts\python.exe -m pip install -r requirements-tts.txt

# 4. Config + weights (downloads Auto-AVSR ONNX ~194 MB + VALLR fallback + tokens; bounded timeouts;
#    failures are written to MANUAL_NEXT_STEPS.md)
copy .env.example .env
.venv\Scripts\python.exe scripts\download_weights.py --timeout 600

# 5. Verify (laptop-safe suite + accuracy regression on the real speech samples)
.venv\Scripts\python.exe -m pytest tests\test_laptop_safe.py tests\test_accuracy.py -v

# 6. Run
run.bat
```

Then open <http://127.0.0.1:8000>.

Linux / WSL2 equivalents use `.venv/bin/python` and `run.sh`.

### Laptop protection guardrails

- `LAPTOP_CPU` mode sets `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`,
  `torch.set_num_threads(4)` and FFmpeg `-threads 2`.
- No local LLM is downloaded or loaded on the laptop unless `ALLOW_CPU_HF_LLM=true`.
- The ~3.9 GB Chatterbox-Turbo weights are not auto-downloaded on the laptop: the worker calls
  `ChatterboxTurboTTS.from_pretrained(device="cpu", nano=True)` as specified; the installed
  `chatterbox-tts 0.1.7` has no Nano variant, so the worker returns a structured `tts_unavailable`
  result instead of loading/downloading the large Turbo model on CPU. See `MANUAL_NEXT_STEPS.md`
  for options (Nano-capable package, cached model, or `CHATTERBOX_ALLOW_TURBO_CPU=true`).
- Every stage is a subprocess; only one job runs at a time.

## GPU PC setup (auto full acceleration, zero code changes)

The hardware profile is auto-detected (`torch.cuda.is_available()`) or can be forced with
`VALLR_HW_MODE` / the top-bar toggle. GPU_FULL mode:
- VALLR / Whisper workers run on CUDA; Auto-AVSR ONNX uses CUDAExecutionProvider when
  `onnxruntime-gpu` is installed (otherwise CPU, still fast)
- faster-whisper uses `small.en` + `float16` (falls back to CPU/int8)
- Chatterbox uses `ChatterboxTurboTTS.from_pretrained(device="cuda")` (350M Turbo)

One-command setup:

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_gpu_pc.ps1
```

```bash
# Linux / WSL2
bash scripts/bootstrap_gpu_pc.sh
```

The bootstrap installs CUDA PyTorch 2.4.1 (`cu121`, fallback `cu124`), both venvs, clones VALLR,
downloads Auto-AVSR + VALLR weights, verifies CUDA, and runs `scripts/gpu_smoke_test.py` (full
pipeline on a sample clip). Start the app afterwards with `run.bat` / `./run.sh`.

## Auto-AVSR visual engine (primary)

- **Model:** Auto-AVSR `LRS3_V_WER19.1` visual-only encoder + CTC head, int8 ONNX export
  (`eschmechel/auto-avsr-lrs3-vsr-int8-onnx`, 194 MB). License: LRS3/TED research-only,
  non-commercial. CPU inference on the 16 GB laptop is ~3–6 s for a 3–8 s clip.
- **Input pipeline** (matches `mpc001/auto_avsr preparation/detectors/mediapipe`): 25 fps frames →
  MediaPipe BlazeFace 4 keypoints (right eye, left eye, nose tip, mouth centre) → linear
  interpolation for missed frames → ±6-frame smoothing → `cv2.estimateAffinePartial2D` similarity
  transform onto the `20words_mean_face.npy` reference (256×256) → 96×96 mouth patch centred on
  the mouth keypoint → grayscale → centre-crop 88×88 → normalize `(x/255 − 0.421)/0.165`.
- **Tensor:** float32 `[1, 1, T, 88, 88]`, T ≤ 500 frames (clips >20 s are chunked with overlap).
- **Output:** `log_probs [T, 5049]` → greedy CTC collapse (blank 0, `<eos>` last) → SentencePiece
  text. Block 1 phonemes are derived from the recognised words via CMUdict (`pronouncing`).
- **Engine selection:** `VALLR_VISUAL_ENGINE=auto` (default) uses Auto-AVSR when
  `weights/autoavsr/{lipread_ctc.int8.onnx, tokens.json, 20words_mean_face.npy}` exist, otherwise
  falls back to the VALLR checkpoint. `VALLR_VISUAL_ENGINE=vallr` forces the legacy path.

### Measured accuracy (bundled frontal clips, full pipeline, CPU laptop)

| Sample | WER | Match status |
|---|---|---|
| `sample_families_challenges.mp4` | 0.0% | PERFECT MATCH |
| `sample_good_news.mp4` | 3.7% | HIGH ACCURACY |
| `sample_thanksgiving.mp4` | 0.0% | PERFECT MATCH |

Accuracy depends heavily on frontal framing and steady 25 fps (the model was trained on LRS3-style
frontal crops). Side-facing speakers and extreme head motion degrade results.

## VALLR Stage 1 / Stage 2 wiring details (legacy fallback)

**Stage 1 (official checkpoint, verified against the downloaded `vallr_pretrained.pth`, 696 MB):**
- Architecture: `Models/VALLR.py` — `VideoMAEModel` (default config) → temporal Conv1d
  downsampling (adapter_dim=256) → adapter → `Wav2Vec2ForCTC` lm_head (`vocab_size=40`).
- Input: 16 frames sampled uniformly with `np.linspace`, RGB **face-crop frames** resized to
  224×224, float32 with raw 0–255 pixel values, tensor layout `(1, 16, 3, 224, 224)` — the exact
  layout VALLR's `load_videos` produces. (transformers `VideoMAE` expects `(B, T, C, H, W)`.)
  The V2 `ML_VALLR` head is also supported and permutes internally.
- Checkpoint: `weights/vallr/vallr_pretrained.pth` (state dict, 427 keys, strict load succeeds with
  0 missing / 0 unexpected keys; version auto-detected from key prefixes: `videomae.*` → V1,
  `backbone.*` → V2).
- Decoding: logits → softmax → greedy CTC collapse (blank index 0, collapse repeats) → phoneme
  sequence + confidence (mean max-probability over emitted phoneme frames).
- Note: the pretrained VALLR checkpoint contains **only Stage 1** weights.

**Stage 2 (phoneme-to-sentence):**
- Official path: fine-tuned causal LM using the exact prompt format from `Models/Llama.py`:
  `<S2S>\n<PHONEMES>\n{phoneme_string}\n</PHONEMES>\n<TEXT>\n` (base model used in the repo:
  `meta-llama/Llama-3.2-3B-Instruct` + LoRA).
  Place a merged HF model or LoRA adapter (with `config.json`) in `weights/vallr/stage2_llm/`
  (or set `VALLR_STAGE2_DIR`). LoRA loading uses `peft` (`AutoPeftModelForCausalLM`).
  On `LAPTOP_CPU`, a Stage 2 model larger than 1.5 GB is skipped unless
  `ALLOW_CPU_STAGE2_LLM=true` to protect RAM.
- Fallback (only when no Stage 2 checkpoint is present): deterministic CMUdict Viterbi decoder in
  `vallr_worker.py` that segments the phoneme stream into dictionary words with mismatch
  tolerance. Telemetry tags this as `dictionary_fallback`.
- The Stage 2 checkpoint is not distributed in the public VALLR repo; see `MANUAL_NEXT_STEPS.md`.

## Features

- **Strict visual-only guarantee:** every clip is normalized (`fps=25`, `yuv420p`, H.264, `-an`)
  and re-muxed with `-c:v copy -an`; `ffprobe -v error -select_streams a -show_entries
  stream=codec_type -of csv=p=0 silent.mp4` must print an empty string (`0` audio streams). Only
  `silent.mp4` is passed to `crop_worker.py` / `lipread_worker.py` / `vallr_worker.py`. The proof
  is returned in the API and shown as the live `AUDIO STRIPPED FOR VALLR INFERENCE (0 Audio
  Streams)` badge and footer.
- **Mouth ROI & telemetry:** MediaPipe FaceMesh crops both `face_crop.mp4` (VALLR fallback input)
  and `mouth_roi.mp4` (preview), with graceful center-crop fallback and no-face frame counting.
  Auto-AVSR performs its own BlazeFace mouth-crop alignment inside `lipread_worker.py`.
- **3-stage decode cards:** Block 1 phonemes (chips + confidence bar + frame count), Block 2 raw
  sentence, Block 3 refined sentence + change chips. Block 3 is evidence-aware: the clip worker
  supplies CTC beam n-best alternatives, raw tokens and low-confidence words to the LLM prompt,
  which is tuned for context-based homophone/viseme fixes (e.g. `I AM EATING HOST` → `I am eating
  oats.`) with a minimal-edit guard. A Groq/OpenAI-compatible key in `.env` enables it; otherwise
  the rule cleaner runs.
- **Measured end-to-end:** all three bundled Obama speech clips score **0.0% WER / PERFECT
  MATCH** with the LLM enabled (good-news clip was 3.7% before the LLM recovered a dropped "and").
- **Ground-truth evaluation:** Whisper transcript of `audio.wav` vs Block 3 output with word-level
  diff highlighting, WER %, CER % and match status badge. Silent inputs report `SILENT INPUT`.
- **Voice recreation A/B panel:** custom canvas/Web Audio waveform players for original reference
  and Chatterbox output, voice-source selector (`Clone Target Speaker` / `Upload Ref` /
  `Default Voice`), reference-clip padding guardrail (1.0–5.5s → 6.5s, <1s/silent → default voice),
  and WAV download.
- **Live telemetry stepper:** 5 stages with spinners/checkmarks and per-stage latency, total
  latency, device and RAM readout, hardware profile toggle with actual CUDA availability.
- **Sample clips + history:** 3 real frontal speech clips + 1 silent clip in `samples/` (see
  `samples/README.md`; drop more `.mp4/.mov/.webm` clips there and they appear automatically) and
  a history drawer persisted to `temp/history.json`.

## API summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | hardware profile, CUDA, `assets.visual_engine`, assets (Auto-AVSR, VALLR weights, Stage 2, `.venv_tts`, FFmpeg, faster-whisper, LLM backends) |
| GET | `/api/samples` | list sample clips in `./samples` |
| POST | `/api/process` | multipart (`video` or `sample_id`, optional `ref_voice`, `voice_source`, `hw_mode`) → job_id |
| GET | `/api/jobs/{job_id}` | job state, stages, blocks, evaluation, media URLs |
| GET | `/api/history` | lightweight session history |
| POST | `/api/test/fixture-job` | **isolated test fixture** for layout tests only (never used by `/api/process`) |

### Test fixture hook

For automated frontend checks, opening `/?fixture=1` (or POSTing `/api/test/fixture-job`) renders a
clearly labeled synthetic fixture job (banner: `TEST FIXTURE — synthetic layout preview only, not
model inference`). The real `/api/process` pipeline never uses fixture data.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest tests\test_laptop_safe.py tests\test_accuracy.py -v
```

`test_laptop_safe.py` covers FFmpeg normalization + strict `-an` proof, silent-input handling,
WER/CER/diff metrics, crop worker (MediaPipe), Auto-AVSR worker on a real clip, LLM fallback
worker, TTS worker safety, FastAPI health/frontend/fixture, and a real job submission that
verifies structured missing-weights responses and no absolute-path leaks.
`test_accuracy.py` runs the full pipeline on the 3 real speech samples and asserts WER ≤ 15% and
HIGH ACCURACY / PERFECT MATCH status (currently 0.0%, 3.7%, 0.0%).

Optional headless UI check (needs Playwright + Chrome/Edge):

```powershell
# start the server first
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# in another terminal (system Python with playwright)
python tests\ui_check.py
```

## Notes / tips

- The bundled sample clips are real frontal speech clips cut from public-domain White House
  Weekly Address videos on Wikimedia Commons (plus one silent copy); see `samples/README.md`. For
  a live presentation, record a webcam clip or drop more frontal speaker clips into `./samples/`
  (`.mp4/.mov/.webm`) — they are listed automatically and become one-click sample buttons.
- Ollama is optional: Block 3 auto-probes `http://localhost:11434/api/tags` (2s timeout) and uses
  `OLLAMA_MODEL` if reachable; otherwise it falls back to the tagged `fallback_rule_cleaner`.
- Set `LLM_API_KEY` + `LLM_API_BASE` in `.env` to use any OpenAI-compatible endpoint.
- Check `MANUAL_NEXT_STEPS.md` for items that require manual action and `HANDOFF_REPORT.md` for
  the latest verification summary.
