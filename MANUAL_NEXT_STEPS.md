# Manual next steps

This checklist lists only the items that could not be completed automatically, plus the exact
commands/paths to finish them. Everything else is wired up and runs with zero code changes.

<!-- AUTO_WEIGHT_STATUS_START -->
### VALLR weights download status — 2026-12-16 17:32 UTC

- Status: **downloaded** to `weights/vallr/vallr_pretrained.pth`.
- Stage 2 LLM weights are still a separate manual item (see below).

<!-- AUTO_WEIGHT_STATUS_END -->

## 1. VALLR pretrained weights — DONE automatically

- Official link: https://drive.google.com/file/d/14u7MRTxXL1psHMnlssw_Drq-zRMGC7zD/view?usp=sharing
- Direct URL: `https://drive.google.com/uc?id=14u7MRTxXL1psHMnlssw_Drq-zRMGC7zD&export=download`
- Expected path: `weights/vallr/vallr_pretrained.pth` (696 MB; VALLR **V1**, state dict with 427 keys)
- Verified: strict `load_state_dict` succeeds (0 missing / 0 unexpected keys) and real Stage 1
  inference runs on CPU (~8.4 s for 16 frames of 224×224 with 4 threads).
- The file is gitignored. On the GPU PC, re-download with:
  ```bash
  .venv/Scripts/python.exe scripts/download_weights.py --timeout 900
  ```
- If Google Drive ever blocks or serves a confirmation page: download in a browser and save it as
  `weights/vallr/vallr_pretrained.pth` — no code changes needed.

## 2. VALLR Stage 2 phoneme-to-sentence LLM weights — MANUAL (optional)

The MarshallT-99/VALLR repo ships the Stage 2 training script (`Models/Llama.py`, LoRA on
`meta-llama/Llama-3.2-3B-Instruct` using the `<S2S> <PHONEMES> ... </PHONEMES> <TEXT>` prompt) but
**does not publish trained Stage 2 weights**. The primary loader path is wired and looks for:

- `weights/vallr/stage2_llm/` (or `VALLR_STAGE2_DIR` in `.env`) containing either:
  - a merged Hugging Face causal LM (`config.json` + tokenizer + weights), or
  - a LoRA adapter (`adapter_config.json` + weights; requires `peft` in `.venv`: `pip install peft`).
- On `LAPTOP_CPU`, checkpoints larger than 1.5 GB are skipped unless `ALLOW_CPU_STAGE2_LLM=true`.

Until a Stage 2 checkpoint is provided, `vallr_worker.py` uses a deterministic CMUdict
phoneme-to-word decoder (Viterbi segmentation), clearly tagged `dictionary_fallback` in telemetry.

To train Stage 2:
```bash
pip install datasets peft
# edit Models/Llama.py if needed (base model access / paths), then run inside external/VALLR:
python Models/Llama.py
# copy the merged/LoRA output into weights/vallr/stage2_llm/
```

## 3. Chatterbox voice recreation — package installed, model weights NOT downloaded on laptop (by design)

- `.venv_tts` is created with Python 3.11 and `chatterbox-tts 0.1.7` + `soundfile` installed;
  `from chatterbox.tts_turbo import ChatterboxTurboTTS` imports successfully.
- **Version limitation:** the installed `chatterbox-tts 0.1.7` (latest on PyPI) has **no
  Chatterbox-Nano** (110M) variant; its `from_pretrained(device)` only returns
  Chatterbox-Turbo, whose weights are ~3.9 GB (`ResembleAI/chatterbox-turbo` on Hugging Face).
  That is too heavy to auto-download/load on a 16 GB CPU laptop.
- The worker calls `ChatterboxTurboTTS.from_pretrained(device="cpu", nano=True)` in `LAPTOP_CPU`
  mode exactly as specified. Because 0.1.7 raises `TypeError` for `nano=True`, the laptop-safe
  guard returns a structured `tts_unavailable` status with this exact hint instead of loading
  Turbo on CPU.
- To enable voice recreation on the laptop, pick one:
  1. Install a chatterbox-tts build that exposes `nano=True` (Chatterbox-Nano) in `.venv_tts`:

     ```bash
     .venv_tts/Scripts/python.exe -m pip install --upgrade "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git"
     ```

     (check that its `chatterbox/tts_turbo.py` supports `nano`), then re-run a job — no code
     changes needed.
  2. Force the 3.9 GB Turbo model on CPU (requires enough free RAM, slow): set
     `CHATTERBOX_ALLOW_TURBO_CPU=true` in `.env`, then run once to download the weights.
  3. Run on the GPU PC (`GPU_FULL` mode): `bootstrap_gpu_pc.ps1/.sh` installs everything and the
     first TTS job downloads `ResembleAI/chatterbox-turbo` and loads it on CUDA.
- Optional prefetch on the GPU PC (inside `.venv_tts`):
  ```bash
  .venv_tts/Scripts/python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('ResembleAI/chatterbox-turbo', allow_patterns=['*.safetensors','*.json','*.txt','*.pt','*.model'])"
  ```
- Guardrails already implemented: WAV written with `soundfile.write()`; reference clips
  1.0–5.5 s are padded/looped with short silence fades to ~6.5 s (Chatterbox asserts >5 s refs);
  clips <1 s or silent fall back to the default voice; >15 s references trimmed.
- Default voice uses the model's built-in `conds.pt` (no `audio_prompt_path`).

## 4. faster-whisper ground-truth ASR — installed, models download on first non-silent run

- `.venv` has `faster-whisper 1.1.1` installed.
- `LAPTOP_CPU`: `tiny.en`, CPU, `int8`, 4 threads. `GPU_FULL`: `small.en`, CUDA, `float16`
  (falls back to CPU/int8).
- Models download from Hugging Face on first use. To pre-cache now:
  ```bash
  .venv/Scripts/python.exe scripts/download_weights.py --prefetch-whisper
  ```
- The bundled laptop tests cover the silent-video path (`has_audio: false`); the non-silent ASR
  path is verified by default on the GPU PC smoke test (`scripts/gpu_smoke_test.py`) or any real
  clip with speech.

## 5. Block 3 LLM post-processor — running on the rule-based fallback tonight

- No `LLM_API_KEY` / Ollama / GPU LLM was configured on the laptop, so Block 3 currently uses the
  tagged `fallback_rule_cleaner` (contractions, article a/an, casing, punctuation, real diff chips).
- To enable a real LLM backend (the worker auto-cascades and needs no code changes):
  1. OpenAI-compatible API: set `LLM_API_KEY`, `LLM_API_BASE`, `LLM_MODEL` in `.env`.
  2. Local Ollama: install Ollama and `ollama pull qwen2.5:3b` (or set `OLLAMA_MODEL`); the worker
     probes `http://localhost:11434/api/tags` with a 2 s timeout.
  3. Local Hugging Face transformers: available only in `GPU_FULL` mode unless
     `ALLOW_CPU_HF_LLM=true`; set `HF_LLM_MODEL` (default `Qwen/Qwen2.5-3B-Instruct`). The model
     must already be cached locally (`local_files_only=True`).

## 6. GPU PC handoff checklist

- [ ] Copy/clone the repo (weights, venvs, temp are gitignored).
- [ ] Run `scripts\bootstrap_gpu_pc.ps1` (Windows) or `bash scripts/bootstrap_gpu_pc.sh` (Linux/WSL2).
- [ ] Confirm output: `CUDA available: True`, `Device: <GPU name>`.
- [ ] Confirm `scripts/gpu_smoke_test.py` prints a `completed`/`partial` summary with real
      phonemes, Stage 2 sentence, Block 3 sentence and WER (if the clip has speech).
- [ ] Start with `run.bat` / `./run.sh`, check `/api/health` shows `GPU_FULL` and CUDA name.
- [ ] Optional: add real speaker clips to `./samples/` for presentation fallbacks.
- [ ] Optional: (`GPU_FULL` first TTS run) allow Hugging Face download of `ResembleAI/chatterbox-turbo`;
      after the first download, offline runs work from the HF cache.

## 7. Environment / tool checks already passing

- FFmpeg + ffprobe 9.1 on PATH.
- Python 3.11.9 venvs: `.venv` and `.venv_tts`.
- VALLR repo cloned in `external/VALLR` (gitignored).
- `.env.example` present; copy to `.env` if missing (`run.bat` / `run.sh` do this automatically).
