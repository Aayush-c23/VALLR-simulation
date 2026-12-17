# Handoff Report

## Latest update — accuracy fix (working visual engine + real sample clips)

**Problem found:** the released `MarshallT-99/VALLR` checkpoint is effectively unusable for
sentence-level lip-reading. Its architecture produces only **8 CTC steps per 16-frame input** (max
~8 phonemes), its training data loader is word-level (class folders), and the upstream repo has
open issues #2 (8-phoneme cap), #3 (word-level vs sentence-level) and #5 (independent reproduction
on real LRS3 clips reports ~97% phoneme error rate). We reproduced near-random phonemes on clear
frontal speech (full-face/mouth crops, RGB/BGR, raw/normalized pixels, word-aligned windows,
sliding windows — all failed).

**Fix:** added a working sentence-level visual-only engine, **Auto-AVSR LRS3 visual
(`LRS3_V_WER19.1`, int8 ONNX, 194 MB, CPU via onnxruntime)**, with auto_avsr's exact preprocessing
(MediaPipe BlazeFace 4 keypoints → interpolation → ±6-frame smoothing → similarity transform to
mean face → 96→88 mouth crop → grayscale). New worker: `backend/workers/lipread_worker.py`.
`pipeline.py` uses it when present (`config.resolve_visual_engine()`), and keeps the VALLR worker
wired as fallback (`VALLR_VISUAL_ENGINE=vallr` forces VALLR). Block 1 phonemes are derived from
the recognised words via CMUdict; Block 2 is the raw Auto-AVSR CTC sentence; Block 3 refines it.
Whisper ground truth now uses beam size 5; WER normalization strips apostrophes; the rule cleaner
sentence-cases uppercase CTC output and capitalises common proper nouns.

**Real sample clips** (replacing synthetic test patterns, see `samples/README.md`):
3 frontal speech clips from public-domain White House Weekly Address videos on Wikimedia Commons
(`sample_families_challenges.mp4`, `sample_good_news.mp4`, `sample_thanksgiving.mp4`) + one
silent copy (`sample_silent.mp4`).

**Measured accuracy through the full pipeline (16 GB CPU laptop):**

| Sample | Auto-AVSR sentence | Whisper ground truth | WER | Match |
|---|---|---|---|---|
| `sample_families_challenges.mp4` | FAMILIES THESE CHALLENGES WERE AROUND LONG BEFORE THE RECESSION | families, these challenges were around long before the recession. | **0.0%** | PERFECT MATCH |
| `sample_good_news.mp4` | THE GOOD NEWS IS DEMOCRATS AND REPUBLICANS AGREE ON THE NEED TO SOLVE THE PROBLEM AND OVER THE LAST FEW WEEKS THE VICE PRESIDENT I HAVE | The good news is, Democrats and Republicans agree on the need to solve the problem. And over the last few weeks, the Vice President and I have- | **3.7%** | HIGH ACCURACY |
| `sample_thanksgiving.mp4` | WITH ONE HEART AND ONE VOICE BY THE WHOLE AMERICAN PEOPLE TODAY WE CONTINUE TO GIVE THANKS FOR THOSE | with one heart and one voice by the whole American people. Today we continue to give thanks for those | **0.0%** | PERFECT MATCH |

**Verification after the fix:** `tests/test_laptop_safe.py` → 10 passed; `tests/test_accuracy.py`
→ 3 passed (all three clips ≤ 15% WER); Playwright `tests/ui_check.py` → UI_CHECK_PASSED including
a live speech sample job with **3.7% WER / HIGH ACCURACY**; zero console/page errors and 0 px
overflow at 390 px. Screenshot: `temp/ui_preview_live_speech.png`.

### Block 3 LLM upgrade (evidence-aware homophone correction)

- `lipread_worker.py` now also returns CTC beam-search `nbest` alternatives (prefix beam search,
  beam 5, top-12 tokens/frame — adds only ~0.4 s to stage 2), the raw CTC token stream, full
  per-word confidences and `low_confidence_words` (< 0.80).
- `pipeline.py` writes these to `llm_context.json` and passes `--context` to `llm_worker.py`, and
  exposes `block2.alternatives`, `block2.low_confidence_words`, and `llm_detail.attempt_notes`.
- `llm_worker.py` has a rewritten system prompt focused on context-based viseme/homophone repairs
  with minimal edits (e.g. `I AM EATING HOST` → `I am eating oats.`), sends a browser User-Agent so
  Groq/Cloudflare accepts the request, keeps the draft anchor in the prompt, and enforces a
  minimal-edit guard (rejects LLM output that changes too many words). LLM failures are now
  reported in the note/`attempt_notes` instead of silently falling back.
- Verified with Groq `openai/gpt-oss-120b`: the `I AM EATING HOST` test case returns
  `I am eating oats.` in ~1.1 s, and all three bundled Obama clips score **0.0% WER / PERFECT
  MATCH** (good-news clip improved from 3.7% because the LLM recovered the missing "and").
- Note: `.env` (holding the Groq key) is gitignored; `.env.example` documents the Groq settings.

**Notes:** Auto-AVSR inherits LRS3/TED research-only, non-commercial terms. Accuracy depends on
frontal framing, steady 25 fps and minimal head motion. The legacy VALLR weights remain on disk
and wired as fallback; its Stage 2 LLM remains optional/legacy.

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
  - `lipread_worker.py` — **primary** sentence-level visual CTC engine: Auto-AVSR LRS3 visual
    int8 ONNX with auto_avsr's BlazeFace → mean-face alignment → 88×88 mouth-crop pipeline, greedy
    CTC decode, CMUdict phoneme derivation, chunking for >20 s clips.
  - `vallr_worker.py` — MarshallT-99/VALLR Stage 1 (VideoMAE + Conv1d + adapter + Wav2Vec2 CTC
    head) + Stage 2 (official LLM path w/ `<S2S>/<PHONEMES>/<TEXT>` prompt, or deterministic
    CMUdict Viterbi fallback tagged `dictionary_fallback`) — **fallback engine** (upstream
    checkpoint is word-level/broken for sentences).
  - `llm_worker.py` — Block 3 cascade: OpenAI-compatible API → Ollama (2s probe) → local HF
    (GPU only unless `ALLOW_CPU_HF_LLM=true`) → `fallback_rule_cleaner`; structured change list.
  - `asr_worker.py` — faster-whisper on `audio.wav` only; silent/no-audio returns `has_audio:false`.
  - `tts_worker.py` — Chatterbox worker run via `.venv_tts`; `nano=True` attempted in `LAPTOP_CPU`,
    reference length guardrails (pad 1.0–5.5s → 6.5s, trim >15s, fallback for <1s/silent),
    `soundfile.write` output, laptop-safe guard against the 3.9 GB Turbo download.
- **Frontend** — `frontend/`: static **warm neo-brutalist editorial** SPA (cream #F7F3E8 canvas,
  ivory cards, white nav, 2px ink borders, hard offset shadows, gold accents; no build step, no
  external CDNs): top nav with hardware toggle/CUDA readout/audio-strip pill/history button;
  input feed with webcam recording (MediaRecorder, live timer, 30s cap, audio toggle), upload,
  reference voice upload, sample clip buttons; mouth ROI preview; telemetry card with 5-stage
  stepper + per-stage latency + device/RAM; 3 stage decode cards (AUTO-AVSR / VALLR badges,
  phoneme chips, confidence bar, sentence quotes, diff chips); ground-truth evaluation with
  color-coded word diffs, WER/CER/match badge; voice recreation A/B waveform players with custom
  Canvas/Web Audio players, voice-source selector, WAV download; footer (job id, silent path,
  audio-stream proof, RAM/cache-cleared); history drawer; fixture banner when using the isolated
  test hook.
- **Scripts** — `scripts/download_weights.py` (bounded Auto-AVSR + GDrive VALLR downloads,
  checksums, auto status blocks in `MANUAL_NEXT_STEPS.md`, optional whisper prefetch),
  `scripts/evaluate_clip.py` (single-clip accuracy report), `scripts/gpu_smoke_test.py`,
  `scripts/bootstrap_gpu_pc.ps1`, `scripts/bootstrap_gpu_pc.sh`, `run.bat`, `run.sh`.
- **Tests** — `tests/test_laptop_safe.py` (10 pytest tests), `tests/test_accuracy.py` (3 WER
  regression tests on the real speech clips) + optional `tests/ui_check.py`.

## Verification results (this laptop, 16 GB RAM, CPU-only)

| Check | Result |
|---|---|
| pytest `tests/test_laptop_safe.py` | **10 passed** (includes real Auto-AVSR worker test) |
| pytest `tests/test_accuracy.py` | **3 passed** — full pipeline WER 0.0%, 3.7%, 0.0% |
| FFmpeg strict audio strip | normalized `silent.mp4` → ffprobe `0` audio streams, stdout empty |
| MediaPipe crop worker | OK on real frontal clip; face detected > 0, 25 fps, audio_streams 0 |
| Auto-AVSR assets | 194 MB int8 ONNX + tokens + mean face; hashes verified |
| Auto-AVSR accuracy | 0.0% WER on 3 s and 8 s Obama clips; 3.7% on 8 s "good news" clip |
| VALLR weights (legacy fallback) | 696 MB; V1, 427 keys; strict load succeeds; very low phoneme accuracy confirmed (upstream issue #5) |
| FastAPI `/api/health` | visual_engine `auto_avsr`, auto_avsr present, VALLR present, `.venv_tts` + chatterbox, faster-whisper installed |
| Playwright headless UI check (`tests/ui_check.py`, Chrome) | **UI_CHECK_PASSED** — fixture layout, 5/5 stepper done, history drawer, both waveform players decoded, live silent job, live speech job **3.7% WER HIGH ACCURACY**, zero page/console errors, **0 px mobile overflow at 390 px** |
| Chatterbox import in `.venv_tts` | `CHATTERBOX_IMPORT_OK 0.1.7`, torch 2.6.0+cpu |

Screenshots (not committed): `temp/ui_preview_empty.png`, `temp/ui_preview_populated.png`,
`temp/ui_preview_empty_mobile.png`, `temp/ui_preview_populated_mobile.png`,
`temp/ui_preview_populated_history.png`, `temp/ui_preview_live_speech.png`,
`temp/desktop_live_job.png`.

## Environment installed

- `.venv` (Python 3.11.9): torch 2.4.1+cpu, torchvision 0.19.1+cpu, transformers 4.44.2,
  numpy 1.26.4, mediapipe 0.10.21, opencv-python 4.10.0.84, fastapi 0.115.6, uvicorn 0.34.0,
  faster-whisper 1.1.1, onnxruntime 1.32.0, jiwer 3.0.4, rapidfuzz 3.10.0, soundfile 0.12.1,
  pronouncing 0.2.0, gdown 5.2.0, pytest 8.3.4, httpx 0.28.1.
- `.venv_tts` (Python 3.11.9): chatterbox-tts 0.1.7, torch 2.6.0+cpu, torchaudio 2.6.0,
  transformers 5.2.0, soundfile 0.14.0, numpy 1.26.4.
- `external/VALLR`: cloned from https://github.com/MarshallT-99/VALLR.git (gitignored).
- `weights/autoavsr/`: Auto-AVSR LRS3 visual int8 ONNX + tokens + `20words_mean_face.npy` (gitignored).
- `weights/vallr/`: VALLR fallback checkpoint (696 MB, gitignored).
- faster-whisper `tiny.en` cached locally.
- FFmpeg/ffprobe 9.1 on PATH.

## Visual engine summary

- **Primary (Auto-AVSR):** `lipread_worker.py` implements auto_avsr's full preprocessing and runs
  the 194 MB int8 ONNX model via onnxruntime CPU (4 threads) on `silent.mp4`. It emits the raw CTC
  sentence for Block 2 and CMUdict phonemes for Block 1. `VALLR_VISUAL_ENGINE=auto` (default)
  picks it whenever `weights/autoavsr/` is present; otherwise the VALLR fallback runs.
- **Fallback (VALLR):** unchanged wiring below, kept for experiments and when Auto-AVSR assets
  are absent.

## VALLR wiring summary (legacy fallback)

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

1. **Auto-AVSR assets** — installed locally in `weights/autoavsr/` (gitignored); the GPU PC
   bootstrap re-downloads them via `scripts/download_weights.py`. License: LRS3/TED research-only,
   non-commercial.
2. **Stage 2 LLM checkpoint (legacy VALLR path only)** — not published by VALLR; train with
   `Models/Llama.py` or supply a merged/LoRA model in `weights/vallr/stage2_llm/`. Not needed for
   the default Auto-AVSR engine.
3. **Chatterbox on the laptop** — installed chatterbox-tts 0.1.7 has no Nano variant; the worker
   requests `nano=True` and the laptop-safe guard returns `tts_unavailable` rather than
   downloading the 3.9 GB Turbo model on CPU. Use a Nano-capable package, set
   `CHATTERBOX_ALLOW_TURBO_CPU=true` (not recommended on 16 GB CPU), or run GPU_FULL on the GPU PC
   where Chatterbox-Turbo loads on CUDA.
4. **faster-whisper model cache** — `tiny.en` is cached; on a fresh machine it downloads on the
   first non-silent ASR run (or `scripts/download_weights.py --prefetch-whisper`).
5. **Block 3 real LLM** — currently `fallback_rule_cleaner`; set OpenAI-compatible env vars or run
   Ollama `qwen2.5:3b`.
6. **GPU PC** — run `scripts/bootstrap_gpu_pc.ps1` (Windows) or `scripts/bootstrap_gpu_pc.sh`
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
