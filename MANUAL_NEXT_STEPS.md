# Manual next steps

This checklist lists only the items that require manual action or are optional. Everything else is
wired up and runs with zero code changes.

<!-- AUTO_WEIGHT_STATUS_START -->
### VALLR weights download status — 2026-12-17 11:29 UTC

- Status: **downloaded** to `weights/vallr/vallr_pretrained.pth`.
- Stage 2 LLM weights are still a separate manual item (see below).

<!-- AUTO_WEIGHT_STATUS_END -->

<!-- AUTO_AUTOAVSR_STATUS_START -->
### Auto-AVSR visual engine status — 2026-12-17 11:29 UTC

- Status: **installed** in `weights/autoavsr/` (lipread_ctc.int8.onnx, tokens.json, 20words_mean_face.npy).
- This is the active sentence-level lip-reading engine; the VALLR checkpoint remains wired as a fallback (`VALLR_VISUAL_ENGINE=vallr`).

<!-- AUTO_AUTOAVSR_STATUS_END -->

## 0. Working visual lip-reading engine — Auto-AVSR ONNX (DONE automatically)

The original MarshallT-99/VALLR checkpoint has documented upstream problems: it is word-level with
only 8 CTC steps per 16-frame input (GitHub issues #2 and #3 on `MarshallT-99/VALLR`), and an
independent reproduction on actual LRS3 clips reports ~97% phoneme error rate (issue #5). We
verified the same behaviour ourselves (greedy phonemes were near-random, whether fed full-face or
mouth crops, RGB or BGR, raw or normalized pixels).

The pipeline therefore defaults to a working sentence-level visual-only model and keeps the VALLR
checkpoint wired as a fallback:

- **Engine:** Auto-AVSR LRS3 visual-only model (`LRS3_V_WER19.1`, Ma et al., ICASSP 2023),
  int8 ONNX export by `eschmechel/auto-avsr-lrs3-vsr-int8-onnx` (~194 MB, runs on CPU with
  `onnxruntime`).
- **Preprocessing:** auto_avsr's MediaPipe BlazeFace 4-point pipeline → interpolation → ±6-frame
  smoothing → similarity transform to the mean face (256×256) → 96×96 mouth patch → grayscale →
  centre-crop 88×88 → normalize `(x/255 − 0.421)/0.165`.
- **Output:** SentencePiece CTC greedy decode → English sentence; ARPAbet phonemes are derived
  from the recognised words via CMUdict for Block 1. Block 3 then applies the LLM / rule cleaner.
- **Files (gitignored):**
  - `weights/autoavsr/lipread_ctc.int8.onnx` (sha256 `da02d72e...72f195b`)
  - `weights/autoavsr/tokens.json` (sha256 `97f0f20c...934d979c`)
  - `weights/autoavsr/20words_mean_face.npy` (from `mpc001/auto_avsr`)
- **Automatic download:** already run, or re-run anytime:
  ```bash
  .venv/Scripts/python.exe scripts/download_weights.py --timeout 600
  ```
- **If the files are ever missing:** the pipeline transparently falls back to the VALLR worker
  (`weights/vallr/vallr_pretrained.pth`). Manual URLs:
  - https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/lipread_ctc.int8.onnx
  - https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json
  - https://raw.githubusercontent.com/mpc001/auto_avsr/main/preparation/detectors/mediapipe/20words_mean_face.npy
- **Force the legacy VALLR path:** set `VALLR_VISUAL_ENGINE=vallr` in `.env`.
- **License:** the Auto-AVSR model inherits LRS3 / TED terms — research and non-commercial use
  only. Do not use it commercially.

### Measured accuracy on the bundled real clips (full pipeline, CPU laptop)

| Sample | Engine | WER | Match status |
|---|---|---|---|
| `samples/sample_families_challenges.mp4` | Auto-AVSR int8 ONNX | **0.0%** | PERFECT MATCH |
| `samples/sample_good_news.mp4` | Auto-AVSR int8 ONNX | **3.7%** | HIGH ACCURACY |
| `samples/sample_thanksgiving.mp4` | Auto-AVSR int8 ONNX | **0.0%** | PERFECT MATCH |

Whisper ground truth (`faster-whisper tiny.en`, beam 5) is cached locally now. Re-run with:
```bash
.venv/Scripts/python.exe -m pytest tests/test_accuracy.py -v
```

## 1. VALLR pretrained weights — DONE automatically (legacy fallback)

- Official link: https://drive.google.com/file/d/14u7MRTxXL1psHMnlssw_Drq-zRMGC7zD/view?usp=sharing
- Direct URL: `https://drive.google.com/uc?id=14u7MRTxXL1psHMnlssw_Drq-zRMGC7zD&export=download`
- Expected path: `weights/vallr/vallr_pretrained.pth` (696 MB; VALLR **V1**, state dict with 427 keys)
- Verified: strict `load_state_dict` succeeds (0 missing / 0 unexpected keys). It is now only used
  when `VALLR_VISUAL_ENGINE=vallr` or when the Auto-AVSR assets are missing.
- The file is gitignored. On the GPU PC, re-download with:
  ```bash
  .venv/Scripts/python.exe scripts/download_weights.py --timeout 900
  ```
- If Google Drive ever blocks or serves a confirmation page: download in a browser and save it as
  `weights/vallr/vallr_pretrained.pth` — no code changes needed.

## 2. VALLR Stage 2 phoneme-to-sentence LLM weights — MANUAL (optional, legacy path only)

The MarshallT-99/VALLR repo ships the Stage 2 training script (`Models/Llama.py`, LoRA on
`meta-llama/Llama-3.2-3B-Instruct` using the `<S2S> <PHONEMES> ... </PHONEMES> <TEXT>` prompt) but
**does not publish trained Stage 2 weights**. The VALLR loader path is still wired and looks for:

- `weights/vallr/stage2_llm/` (or `VALLR_STAGE2_DIR` in `.env`) containing either:
  - a merged Hugging Face causal LM (`config.json` + tokenizer + weights), or
  - a LoRA adapter (`adapter_config.json` + weights; requires `peft` in `.venv`: `pip install peft`).
- On `LAPTOP_CPU`, checkpoints larger than 1.5 GB are skipped unless `ALLOW_CPU_STAGE2_LLM=true`.

Without a Stage 2 checkpoint, the legacy VALLR path uses the deterministic CMUdict Viterbi decoder
(tagged `dictionary_fallback`). This does not affect the default Auto-AVSR engine.

## 3. Chatterbox voice recreation — package installed, model weights NOT downloaded on laptop (by design)

- `.venv_tts` is created with Python 3.11 and `chatterbox-tts 0.1.7` + `soundfile` installed;
  `from chatterbox.tts_turbo import ChatterboxTurboTTS` imports successfully.
- **Version limitation:** the installed `chatterbox-tts 0.1.7` (latest on PyPI) has **no
  Chatterbox-Nano** (110M) variant; its `from_pretrained(device)` only returns
  Chatterbox-Turbo, whose weights are ~3.9 GB (`ResembleAI/chatterbox-turbo` on Hugging Face).
  That is too heavy to auto-download/load on a 16 GB CPU laptop.
- The worker calls `ChatterboxTurboTTS.from_pretrained(device="cpu", nano=True)` in `LAPTOP_CPU`
  mode. Because 0.1.7 raises `TypeError` for `nano=True`, the laptop-safe guard returns a
  structured `tts_unavailable` status instead of loading Turbo on CPU.
- To enable voice recreation on the laptop, pick one:
  1. Install a chatterbox-tts build that exposes `nano=True` (Chatterbox-Nano) in `.venv_tts`:

     ```bash
     .venv_tts/Scripts/python.exe -m pip install --upgrade "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git"
     ```

  2. Force the 3.9 GB Turbo model on CPU (requires enough free RAM, slow): set
     `CHATTERBOX_ALLOW_TURBO_CPU=true` in `.env`, then run once to download the weights.
  3. Run on the GPU PC (`GPU_FULL` mode): `bootstrap_gpu_pc.ps1/.sh` installs everything and the
     first TTS job downloads `ResembleAI/chatterbox-turbo` and loads it on CUDA.
- Guardrails already implemented: WAV written with `soundfile.write()`; reference clips
  1.0–5.5 s are padded/looped with short silence fades to ~6.5 s; clips <1 s or silent fall back
  to the default voice; >15 s references trimmed.

## 4. faster-whisper ground-truth ASR — installed and cached

- `.venv` has `faster-whisper 1.1.1` installed; `tiny.en` is cached locally from testing.
- `LAPTOP_CPU`: `tiny.en`, CPU, `int8`, 4 threads, beam 5. `GPU_FULL`: `small.en`, CUDA, `float16`
  (falls back to CPU/int8).
- Re-cache on another machine:
  ```bash
  .venv/Scripts/python.exe scripts/download_weights.py --prefetch-whisper
  ```

## 5. Block 3 LLM post-processor — OpenAI-compatible API (e.g. Groq) with rule-based fallback

- Block 3 is evidence-aware: the clip worker now emits greedy CTC text plus `nbest` beam-search
  alternatives, the raw CTC token stream, and per-word confidences (`low_confidence_words`), and
  `llm_worker.py` passes that evidence to the LLM. The prompt targets viseme/homophone corrections
  (e.g. `I AM EATING HOST` → `I am eating oats.`) while requiring minimal edits; a guard rejects
  outputs that change too many words.
- To enable an OpenAI-compatible API (e.g. Groq), set in `.env` and restart:
  ```
  LLM_API_KEY=<your key>
  LLM_API_BASE=https://api.groq.com/openai/v1
  LLM_MODEL=openai/gpt-oss-120b
  ```
  (check `GET {LLM_API_BASE}/models` for models your key can access; `openai/gpt-oss-20b` is faster).
  The worker sends a browser User-Agent because Groq/Cloudflare rejects Python's default UA.
  Failed LLM attempts are reported in `llm_detail.attempt_notes` and the Block 3 note.
- Local Ollama: install Ollama and `ollama pull qwen2.5:3b` (or set `OLLAMA_MODEL`); the worker
  probes `http://localhost:11434/api/tags` with a 2 s timeout.
- Local Hugging Face transformers: available only in `GPU_FULL` mode unless
  `ALLOW_CPU_HF_LLM=true`; set `HF_LLM_MODEL` (default `Qwen/Qwen2.5-3B-Instruct`).
- Without any reachable LLM backend, `fallback_rule_cleaner` still does casing, contractions,
  articles, punctuation and proper-noun casing.
- Measured with Groq `openai/gpt-oss-120b` on the bundled Obama clips: all three now score
  **0.0% WER / PERFECT MATCH** (the LLM also recovered a missing "and" that the visual model
  dropped), ~2–3.3 s per call.

## 6. GPU PC handoff checklist

- [ ] Copy/clone the repo (weights, venvs, temp are gitignored).
- [ ] Run `scripts\bootstrap_gpu_pc.ps1` (Windows) or `bash scripts/bootstrap_gpu_pc.sh` (Linux/WSL2).
- [ ] Confirm output: `CUDA available: True`, `Device: <GPU name>`.
- [ ] Confirm `scripts/gpu_smoke_test.py` prints a summary with phonemes, Auto-AVSR sentence,
      Block 3 sentence and WER on a speech sample.
- [ ] Start with `run.bat` / `./run.sh`, check `/api/health` shows `GPU_FULL`, CUDA name and
      `assets.visual_engine == "auto_avsr"`.
- [ ] Optional: add more real speaker clips (frontal, clear speech, 25 fps, <20 s) to `./samples/`.
- [ ] Optional: (`GPU_FULL` first TTS run) allow Hugging Face download of `ResembleAI/chatterbox-turbo`.

## 7. Environment / tool checks already passing

- FFmpeg + ffprobe 9.1 on PATH.
- Python 3.11.9 venvs: `.venv` and `.venv_tts`.
- VALLR repo cloned in `external/VALLR` (gitignored).
- Auto-AVSR ONNX assets in `weights/autoavsr` (gitignored).
- `.env.example` present; copy to `.env` if missing (`run.bat` / `run.sh` do this automatically).
