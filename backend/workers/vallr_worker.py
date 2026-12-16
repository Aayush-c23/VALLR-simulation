"""VALLR inference worker (Stage 1 phoneme CTC + Stage 2 phoneme-to-sentence).

Stage 1 (official): MarshallT-99/VALLR VideoMAE + temporal downsampling + adapter + CTC head.
Stage 2 (official path): fine-tuned causal-LM (Llama LoRA / merged) with the exact
  <S2S><PHONEMES>...</PHONEMES><TEXT> prompt format from Models/Llama.py.
  If no Stage 2 checkpoint exists on disk, a deterministic CMUdict beam decoder is used
  and clearly tagged `dictionary_fallback` in telemetry.

Run standalone:
  python backend/workers/vallr_worker.py --input face_crop.mp4 --output result.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402

NUM_FRAMES = 16
FRAME_SIZE = 224
NUM_CLASSES = 40  # 1 blank + 39 ARPAbet phonemes (config.get_vocab)

PHONEME_VOCAB = {
    "<pad>": 0, "AA": 1, "AE": 2, "AH": 3, "AO": 4, "AW": 5, "AY": 6, "B": 7,
    "CH": 8, "D": 9, "DH": 10, "EH": 11, "ER": 12, "EY": 13, "F": 14, "G": 15,
    "HH": 16, "IH": 17, "IY": 18, "JH": 19, "K": 20, "L": 21, "M": 22, "N": 23,
    "NG": 24, "OW": 25, "OY": 26, "P": 27, "R": 28, "S": 29, "SH": 30, "T": 31,
    "TH": 32, "UH": 33, "UW": 34, "V": 35, "W": 36, "Y": 37, "Z": 38, "ZH": 39,
}
ID_TO_PHONEME = {v: k for k, v in PHONEME_VOCAB.items()}

PHONEME_HINTS = {
    "AA": "a", "AE": "a", "AH": "u", "AO": "o", "AW": "ow", "AY": "i", "B": "b",
    "CH": "ch", "D": "d", "DH": "th", "EH": "e", "ER": "er", "EY": "ay", "F": "f",
    "G": "g", "HH": "h", "IH": "i", "IY": "ee", "JH": "j", "K": "k", "L": "l",
    "M": "m", "N": "n", "NG": "ng", "OW": "o", "OY": "oy", "P": "p", "R": "r",
    "S": "s", "SH": "sh", "T": "t", "TH": "th", "UH": "u", "UW": "oo", "V": "v",
    "W": "w", "Y": "y", "Z": "z", "ZH": "zh",
}


def emit(event: str, data: dict) -> None:
    print(f"{event} {json.dumps(data)}", flush=True)


def load_sampled_frames(video_path: Path, num_frames: int = NUM_FRAMES, size: int = FRAME_SIZE):
    """Uniformly sample 16 RGB frames, resized to size x size. Returns (tensor_np, total_frames)."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    all_frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        all_frames.append(frame)
    cap.release()
    total = len(all_frames)
    if total == 0:
        raise RuntimeError("no frames in video")

    if total >= num_frames:
        indices = np.linspace(0, total - 1, num_frames).astype(int)
    else:
        indices = list(range(total)) + [total - 1] * (num_frames - total)

    sampled = []
    for idx in indices:
        frame = all_frames[int(idx)]
        if frame.shape[0] != size or frame.shape[1] != size:
            frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        sampled.append(rgb.astype("float32"))
    arr = np.stack(sampled, axis=0)  # (T, H, W, C)
    arr = np.transpose(arr, (0, 3, 1, 2))  # (T, C, H, W)
    return arr, total


def ctc_greedy_decode(probs, blank: int = 0):
    """Greedy CTC collapse. probs: (T, C) numpy. Returns (phonemes, confidence)."""
    import numpy as np

    indices = np.argmax(probs, axis=-1).tolist()
    conf = probs.max(axis=-1).tolist()
    phonemes: List[str] = []
    confs: List[float] = []
    prev = None
    for idx, c in zip(indices, conf):
        if idx != prev:
            if idx != blank:
                phonemes.append(ID_TO_PHONEME.get(idx, f"<{idx}>"))
                confs.append(float(c))
            prev = idx
    confidence = float(sum(confs) / len(confs)) if confs else 0.0
    return phonemes, round(confidence, 4)


# ---------------------------------------------------------------------------
# Stage 2 — deterministic CMUdict phoneme-to-word decoder (fallback only)
# ---------------------------------------------------------------------------

_DECODER_CACHE = None


def _build_dict_decoder():
    global _DECODER_CACHE
    if _DECODER_CACHE is not None:
        return _DECODER_CACHE
    try:
        import pronouncing  # type: ignore

        cmu = pronouncing.cmudict.dict()
    except Exception:
        cmu = {}
    by_key = defaultdict(list)
    strip_re = re.compile(r"\d")
    for word, prons in cmu.items():
        if not word.isalpha() or len(word) < 1:
            continue
        for pr in prons:
            stripped = tuple(strip_re.sub("", p) for p in pr)
            if 1 <= len(stripped) <= 10:
                by_key[(stripped[0], len(stripped))].append((stripped, word))
    _DECODER_CACHE = by_key
    return by_key


def decode_phonemes_to_sentence(phonemes: List[str]) -> str:
    """Deterministic Viterbi decoder over CMUdict with mismatch tolerance."""
    if not phonemes:
        return ""
    by_key = _build_dict_decoder()
    n = len(phonemes)
    inf = float("inf")
    dp = [inf] * (n + 1)
    back: List[Optional[tuple]] = [None] * (n + 1)
    dp[0] = 0.0

    for i in range(n):
        if dp[i] == inf:
            continue
        base = dp[i]
        # Skip one phoneme as a rough grapheme hint
        skip_cost = base + 1.8
        if skip_cost < dp[i + 1]:
            dp[i + 1] = skip_cost
            back[i + 1] = (i, None, phonemes[i])

        first = phonemes[i]
        for k in range(1, min(10, n - i) + 1):
            entries = by_key.get((first, k))
            if not entries:
                continue
            seg = phonemes[i : i + k]
            for pron, word in entries:
                mism = 0
                for a, b in zip(seg, pron):
                    if a != b:
                        mism += 1
                if mism > max(1, k // 2):
                    continue
                score = base + mism * 2.5 + 0.10
                if score < dp[i + k]:
                    dp[i + k] = score
                    back[i + k] = (i, word, None)

    # Reconstruct tokens
    tokens: List[Tuple[str, bool]] = []  # (value, is_word)
    pos = n
    while pos > 0:
        entry = back[pos]
        if entry is None:
            break
        prev, word, hint = entry
        if word is not None:
            tokens.append((word, True))
        else:
            tokens.append((PHONEME_HINTS.get(hint, hint.lower()), False))
        pos = prev
    tokens.reverse()

    words: List[str] = []
    current = ""
    for value, is_word in tokens:
        if is_word:
            if current:
                words.append(current)
                current = ""
            words.append(value)
        else:
            current += value
    if current:
        words.append(current)

    sentence = " ".join(words).strip()
    if sentence:
        sentence = sentence[0].upper() + sentence[1:]
    return sentence


# ---------------------------------------------------------------------------
# Stage 2 — official fine-tuned LLM path
# ---------------------------------------------------------------------------


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    except Exception:
        pass
    return total


def run_stage2_official(stage2_dir: Path, phoneme_string: str, device: str) -> Tuple[str, str]:
    """Load the fine-tuned Stage 2 LLM. Raises on failure. Returns (sentence, mode)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mode = config.resolve_hw_mode(os.getenv("VALLR_JOB_HW_MODE"))
    if mode == "LAPTOP_CPU" and os.getenv("ALLOW_CPU_STAGE2_LLM", "false").lower() != "true":
        size = _dir_size_bytes(stage2_dir)
        if size > 1_500_000_000:
            raise RuntimeError(
                "Stage 2 checkpoint is larger than 1.5 GB and CPU-only mode is active; "
                "skipping to protect 16 GB RAM (set ALLOW_CPU_STAGE2_LLM=true to override)."
            )

    adapter_config = stage2_dir / "adapter_config.json"
    if adapter_config.is_file():
        from peft import AutoPeftModelForCausalLM  # type: ignore

        model = AutoPeftModelForCausalLM.from_pretrained(
            str(stage2_dir), local_files_only=True, torch_dtype=torch.float32
        )
        load_mode = "lora_adapter"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(stage2_dir), local_files_only=True, torch_dtype=torch.float32
        )
        load_mode = "merged_model"

    tokenizer = AutoTokenizer.from_pretrained(str(stage2_dir), local_files_only=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device)
    model.eval()

    prompt = (
        "<S2S>\n"
        "<PHONEMES>\n"
        f"{phoneme_string}\n"
        "</PHONEMES>\n"
        "<TEXT>\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, f"official_stage2_llm:{load_mode}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="face_crop.mp4")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--stage2-dir", default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    output_path = Path(args.output)
    mode = config.resolve_hw_mode(os.getenv("VALLR_JOB_HW_MODE"))
    apply_env = config.apply_thread_env(mode)
    for k, v in apply_env.items():
        os.environ.setdefault(k, v)

    weights_path: Optional[Path]
    if args.weights:
        weights_path = Path(args.weights)
        if not weights_path.is_absolute():
            weights_path = ROOT / weights_path
        if not weights_path.is_file():
            weights_path = None
    else:
        weights_path = config.find_vallr_weights()

    expected = config.VALLR_WEIGHTS_EXPECTED

    if weights_path is None:
        manual_hint = (
            f"Place the pretrained VALLR checkpoint at {config.VALLR_WEIGHTS_REL} (download link: "
            f"{config.VALLR_WEIGHTS_URL}). Then re-run the job — no code changes needed."
        )
        result = {
            "status": "weights_missing",
            "expected_path": config.VALLR_WEIGHTS_REL,
            "weights_dir": "weights/vallr",
            "download_url": config.VALLR_WEIGHTS_URL,
            "manual_hint": manual_hint,
            "stage1": {"status": "weights_missing", "phonemes": [], "phoneme_string": ""},
            "stage2": {"status": "weights_missing", "sentence": "", "mode": "none"},
            "device": "unavailable",
            "latency_ms": 0,
        }
        write_result(output_path, result)
        return 0

    started = time.perf_counter()
    timings: Dict[str, float] = {}

    try:
        import numpy as np
        import torch

        if mode == "LAPTOP_CPU":
            torch.set_num_threads(config.cpu_threads())

        hw_mode = mode
        use_cuda = hw_mode == "GPU_FULL" and torch.cuda.is_available()
        device = torch.device("cuda:0" if use_cuda else "cpu")

        emit("EVENT", {"stage": "vallr_stage1", "status": "running"})
        stage1_started = time.perf_counter()

        # ---- Stage 1: phoneme CTC ----
        frames, total_video_frames = load_sampled_frames(Path(args.input))
        # frames: (T, C, H, W) -> (B, T, C, H, W), the exact layout VALLR's load_videos feeds
        # to VideoMAE (V1). ML_VALLR (V2) permutes this to (B, C, T, H, W) internally.
        video_tensor = torch.from_numpy(frames).unsqueeze(0).float()  # (1, 16, 3, 224, 224)

        sys.path.insert(0, str(config.VALLR_REPO_DIR))

        state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict):
            for key in ("state_dict", "model_state_dict", "weights"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break

        version = "V2" if any(str(k).startswith("backbone.") for k in state.keys()) else "V1"
        if version == "V1":
            from transformers import VideoMAEConfig, Wav2Vec2Config
            from Models.VALLR import VALLR  # type: ignore

            videomae_config = VideoMAEConfig()
            wav2vec_config = Wav2Vec2Config()
            wav2vec_config.vocab_size = NUM_CLASSES
            model = VALLR(
                videomae_config=videomae_config,
                wav2vec_config=wav2vec_config,
                adapter_dim=256,
            )
        else:
            from Models.ML_VALLR import ML_VALLR  # type: ignore

            model = ML_VALLR(adapter_dim=256, num_classes=NUM_CLASSES)

        load_note = "strict"
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            load_note = f"strict_failed_partial_load: {str(exc)[:160]}"
            model.load_state_dict(state, strict=False)

        model.to(device)
        model.eval()

        with torch.no_grad():
            logits, _feats = model(video_tensor.to(device))
            # logits: (B, T, C)
            probs_t = torch.softmax(logits.float(), dim=-1)[0].detach().cpu().numpy()

        phonemes, confidence = ctc_greedy_decode(probs_t, blank=0)
        phoneme_string = " ".join(phonemes)
        stage1_latency = round((time.perf_counter() - stage1_started) * 1000, 1)
        timings["vallr_stage1_ms"] = stage1_latency

        stage1 = {
            "status": "done",
            "phonemes": phonemes,
            "phoneme_string": phoneme_string,
            "frame_count": total_video_frames,
            "processed_frames": NUM_FRAMES,
            "ctc_steps": int(probs_t.shape[0]),
            "confidence": confidence,
            "model_version": version,
            "weights_path": config.display_path(weights_path),
            "checkpoint_load": load_note,
            "latency_ms": stage1_latency,
        }
        emit("EVENT", {"stage": "vallr_stage1", "status": "done", "latency_ms": stage1_latency})

        # ---- Stage 2: phoneme-to-sentence ----
        emit("EVENT", {"stage": "vallr_stage2", "status": "running"})
        stage2_started = time.perf_counter()
        stage2: Dict[str, object]
        stage2_dir = Path(args.stage2_dir) if args.stage2_dir else config.find_stage2_dir()
        if stage2_dir is not None and not stage2_dir.is_dir():
            stage2_dir = None

        if stage2_dir is not None:
            try:
                sentence, s2_mode = run_stage2_official(stage2_dir, phoneme_string, str(device))
                stage2 = {
                    "status": "done",
                    "sentence": sentence,
                    "mode": s2_mode,
                    "note": "Official VALLR Stage 2 LLM.",
                }
            except Exception as exc:
                sentence = decode_phonemes_to_sentence(phonemes)
                stage2 = {
                    "status": "done",
                    "sentence": sentence,
                    "mode": "dictionary_fallback",
                    "note": (
                        "Stage 2 LLM checkpoint found but could not be loaded; deterministic "
                        f"CMUdict decoder used. Reason: {str(exc)[:220]}"
                    ),
                }
        else:
            sentence = decode_phonemes_to_sentence(phonemes)
            stage2 = {
                "status": "done",
                "sentence": sentence,
                "mode": "dictionary_fallback",
                "note": (
                    "Stage 2 fine-tuned LLM weights not present in weights/vallr/stage2_llm; "
                    "deterministic CMUdict phoneme-to-word decoder used as fallback."
                ),
                "expected_stage2_dir": config.STAGE2_DIR_REL,
            }
        stage2_latency = round((time.perf_counter() - stage2_started) * 1000, 1)
        timings["vallr_stage2_ms"] = stage2_latency
        stage2["latency_ms"] = stage2_latency
        emit("EVENT", {"stage": "vallr_stage2", "status": "done", "latency_ms": stage2_latency})

        result = {
            "status": "ok",
            "version": version,
            "device": str(device),
            "device_type": "cuda" if use_cuda else "cpu",
            "weights_path": config.display_path(weights_path),
            "stage1": stage1,
            "stage2": stage2,
            "timings_ms": timings,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        write_result(output_path, result)
        return 0

    except Exception as exc:  # pragma: no cover - defensive
        import traceback

        result = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
            "weights_path": config.display_path(weights_path),
            "stage1": {"status": "error", "phonemes": [], "phoneme_string": ""},
            "stage2": {"status": "error", "sentence": "", "mode": "none"},
        }
        write_result(output_path, result)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
