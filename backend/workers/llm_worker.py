"""Block 3 LLM post-processor: phoneme-guided viseme/homophone correction.

Backend cascade (first reachable wins):
  1. OpenAI-compatible API     (LLM_API_KEY + LLM_API_BASE)
  2. Local Ollama              (auto-probed, 2s timeout)
  3. Local HF transformers     (GPU_FULL only, or ALLOW_CPU_HF_LLM=true)
  4. Lightweight linguistic fallback (tagged `fallback_rule_cleaner`)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config, metrics  # noqa: E402

SYSTEM_PROMPT = (
    "You are a lip-reading post-processor. You receive a decoded ARPAbet phoneme "
    "sequence (Block 1) and an initial sentence (Block 2) produced by VALLR. "
    "Correct likely viseme/homophone confusions (p/b/m, t/d/n, f/v, k/g, s/z), "
    "fix grammar and spacing, and stay strictly faithful to the phoneme stream. "
    "Do NOT invent unrelated content. Return ONLY strict JSON with the shape: "
    '{"refined": "final sentence", "changes": [{"from": "old", "to": "new", "reason": "why"}]}'
)


def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except Exception:
            return None
    return None


def _normalize_llm_result(data: Optional[dict], sentence: str) -> Optional[Tuple[str, List[dict]]]:
    if not isinstance(data, dict):
        return None
    refined = data.get("refined") or data.get("sentence") or data.get("text")
    if not isinstance(refined, str) or not refined.strip():
        return None
    refined = refined.strip()
    changes = data.get("changes")
    if not isinstance(changes, list) or not changes:
        changes = metrics.diff_changes(sentence, refined)
    else:
        clean_changes = []
        for c in changes:
            if isinstance(c, dict):
                clean_changes.append(
                    {
                        "op": c.get("op", "replace"),
                        "from": c.get("from"),
                        "to": c.get("to"),
                        "reason": c.get("reason", ""),
                    }
                )
        changes = clean_changes or metrics.diff_changes(sentence, refined)
    return refined, changes


def _build_user_prompt(phonemes: str, sentence: str) -> str:
    return (
        "PHONEMES (ARPAbet, Block 1):\n"
        f"{phonemes or '(none)'}\n\n"
        "INITIAL SENTENCE (Block 2):\n"
        f"{sentence}\n\n"
        "Return the refined JSON now."
    )


def try_openai_api(phonemes: str, sentence: str) -> Optional[Dict[str, Any]]:
    cfg = config.llm_config_info()
    if not cfg["api_configured"]:
        return None
    base = str(cfg["api_base"]).rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    payload = {
        "model": cfg["api_model"],
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(phonemes, sentence)},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.getenv('LLM_API_KEY', '').strip()}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        content = data["choices"][0]["message"]["content"]
        parsed = _normalize_llm_result(_extract_json(content), sentence)
        if parsed is None:
            return None
        refined, changes = parsed
        return {
            "refined": refined,
            "changes": changes,
            "backend": "openai_compatible_api",
            "note": f"{cfg['api_model']} via {base}",
        }
    except Exception:
        return None


def try_ollama(phonemes: str, sentence: str) -> Optional[Dict[str, Any]]:
    cfg = config.llm_config_info()
    host = cfg["ollama_host"].rstrip("/")
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2.0) as resp:
            tags = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None

    names = [m.get("name") for m in tags.get("models", []) if isinstance(m, dict) and m.get("name")]
    if not names:
        return None
    preferred = cfg["ollama_model"]
    model = preferred if preferred in names else names[0]
    prompt = (
        SYSTEM_PROMPT
        + "\n\n"
        + _build_user_prompt(phonemes, sentence)
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2},
    }
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=35) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        parsed = _normalize_llm_result(_extract_json(data.get("response", "")), sentence)
        if parsed is None:
            return None
        refined, changes = parsed
        return {
            "refined": refined,
            "changes": changes,
            "backend": f"ollama:{model}",
            "note": f"Local Ollama model {model}",
        }
    except Exception:
        return None


def try_local_hf(phonemes: str, sentence: str, mode: str) -> Optional[Dict[str, Any]]:
    cfg = config.llm_config_info()
    allow = cfg["allow_cpu_hf_llm"] or (mode == "GPU_FULL" and config.cuda_available())
    if not allow:
        return None
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = cfg["hf_model"]
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            local_files_only=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(phonemes, sentence)},
        ]
        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = f"{SYSTEM_PROMPT}\n\n{_build_user_prompt(phonemes, sentence)}"
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        gen = out[0][inputs["input_ids"].shape[1]:]
        content = tokenizer.decode(gen, skip_special_tokens=True)
        parsed = _normalize_llm_result(_extract_json(content), sentence)
        if parsed is None:
            return None
        refined, changes = parsed
        return {
            "refined": refined,
            "changes": changes,
            "backend": f"hf_transformers:{model_id}",
            "note": "Local Hugging Face transformers model",
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Lightweight linguistic fallback
# ---------------------------------------------------------------------------

_CONTRACTIONS = {
    "im": "I'm",
    "ive": "I've",
    "id": "I'd",
    "ill": "I'll",
    "dont": "don't",
    "cant": "can't",
    "wont": "won't",
    "doesnt": "doesn't",
    "didnt": "didn't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hadnt": "hadn't",
    "wouldnt": "wouldn't",
    "couldnt": "couldn't",
    "shouldnt": "shouldn't",
    "thats": "that's",
    "theres": "there's",
    "whats": "what's",
    "lets": "let's",
    "hes": "he's",
    "shes": "she's",
    "theyre": "they're",
    "youre": "you're",
    "weve": "we've",
    "theyve": "they've",
    "youve": "you've",
    "whos": "who's",
    "couldve": "could've",
    "wouldve": "would've",
    "shouldve": "should've",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
    "kinda": "kind of",
    "sorta": "sort of",
    "lemme": "let me",
    "gimme": "give me",
    "dunno": "don't know",
    "alot": "a lot",
    "cuz": "because",
    "coz": "because",
}

_VOWEL_SOUND_EXCEPTIONS = {"university", "unicorn", "uniform", "union", "unit", "user", "useful", "one", "once", "european", "ukulele"}

_PROPER_CASE = {
    "american": "American",
    "americans": "Americans",
    "democrats": "Democrats",
    "republicans": "Republicans",
    "congress": "Congress",
    "thanksgiving": "Thanksgiving",
    "christmas": "Christmas",
    "washington": "Washington",
}


def fallback_cleaner(sentence: str, phonemes: str) -> Dict[str, Any]:
    original = (sentence or "").strip()
    if not original:
        return {"refined": "", "changes": [], "backend": "fallback_rule_cleaner", "note": "Empty input sentence."}

    text = re.sub(r"\s+", " ", original).strip()
    letters = [c for c in text if c.isalpha()]
    if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.85:
        text = text.lower()
        text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    tokens = text.split(" ")
    out_tokens: List[str] = []
    i = 0
    while i < len(tokens):
        raw = tokens[i]
        core = re.sub(r"^[^A-Za-z']+|[^A-Za-z']+$", "", raw)
        lower = core.lower()
        if lower in _CONTRACTIONS:
            replacement = _CONTRACTIONS[lower]
            new_token = raw.replace(core, replacement)
            out_tokens.append(new_token)
            i += 1
            continue
        if lower == "i":
            out_tokens.append(raw.replace(core, "I"))
            i += 1
            continue
        if lower in ("a", "an") and i + 1 < len(tokens):
            next_core = re.sub(r"[^A-Za-z]", "", tokens[i + 1]).lower()
            if next_core:
                starts_vowel = next_core[0] in "aeiou"
                if next_core in _VOWEL_SOUND_EXCEPTIONS or next_core.startswith(("uni", "use", "eu")):
                    starts_vowel = False
                if lower == "a" and starts_vowel:
                    out_tokens.append(raw.replace(core, "an"))
                    i += 1
                    continue
                if lower == "an" and not starts_vowel:
                    out_tokens.append(raw.replace(core, "a"))
                    i += 1
                    continue
        out_tokens.append(raw)
        i += 1

    refined = " ".join(out_tokens)
    refined = re.sub(r"\s+", " ", refined).strip()
    if refined:
        refined = refined[0].upper() + refined[1:]
    if refined and refined[-1] not in ".!?":
        refined += "."
    for lower_word, proper_word in _PROPER_CASE.items():
        refined = re.sub(rf"\b{lower_word}\b", proper_word, refined)

    changes = metrics.diff_changes(original, refined)
    return {
        "refined": refined,
        "changes": changes,
        "backend": "fallback_rule_cleaner",
        "note": "Rule-based linguistic cleanup (no LLM backend reachable).",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phonemes", default="")
    ap.add_argument("--sentence", default="")
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", default=None)
    args = ap.parse_args()

    started = time.perf_counter()
    phonemes = args.phonemes or ""
    sentence = (args.sentence or "").strip()
    mode = config.resolve_hw_mode(args.mode or os.getenv("VALLR_JOB_HW_MODE"))
    cfg = config.llm_config_info()
    manual_hint = (
        "Enable a real LLM backend: set LLM_API_KEY + LLM_API_BASE in .env, or run local Ollama "
        f"(ollama run {cfg['ollama_model']}), or use GPU_FULL mode with {cfg['hf_model']}."
    )

    if not sentence:
        result = {
            "status": "skipped",
            "refined": "",
            "changes": [],
            "backend": "none",
            "note": "No initial sentence to refine (VALLR Stage 2 did not produce text).",
            "manual_hint": manual_hint,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("RESULT " + json.dumps(result), flush=True)
        return 0

    tried: List[str] = []
    chosen: Optional[Dict[str, Any]] = None

    for name, fn in (
        ("openai_api", lambda: try_openai_api(phonemes, sentence)),
        ("ollama", lambda: try_ollama(phonemes, sentence)),
        ("hf_transformers", lambda: try_local_hf(phonemes, sentence, mode)),
    ):
        tried.append(name)
        try:
            res = fn()
        except Exception:
            res = None
        if res:
            chosen = res
            break

    if chosen is None:
        chosen = fallback_cleaner(sentence, phonemes)
        chosen["manual_hint"] = manual_hint

    result = {
        "status": "ok",
        "refined": chosen["refined"],
        "changes": chosen.get("changes", []),
        "backend": chosen["backend"],
        "note": chosen.get("note", ""),
        "backends_tried": tried,
        "is_fallback": chosen["backend"] == "fallback_rule_cleaner",
        "manual_hint": chosen.get("manual_hint", ""),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
