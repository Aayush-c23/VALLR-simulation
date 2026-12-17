"""Working sentence-level visual-only lip reader.

Engine: Auto-AVSR LRS3 visual model (LRS3_V_WER19.1), int8 ONNX export (203 MB),
which reads 88x88 grayscale mouth crops at 25 fps and emits SentencePiece CTC text.
Preprocessing follows mpc001/auto_avsr `preparation/detectors/mediapipe`:
BlazeFace keypoints (right eye, left eye, nose tip, mouth centre) -> linear
interpolation -> +/-6 frame smoothing -> similarity transform onto the mean face
(256x256) -> 96x96 mouth patch -> grayscale -> centre-crop 88x88.

The original VALLR checkpoint remains wired in vallr_worker.py as a fallback.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402

TARGET_FPS = 25.0
MAX_FRAMES = 500
CHUNK_OVERLAP = 50
PIXEL_MEAN = 0.421
PIXEL_STD = 0.165
SMOOTH_MARGIN = 6


def emit(event: str, data: dict) -> None:
    print(f"{event} {json.dumps(data)}", flush=True)


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)


def _read_video_25fps(video_path: Path):
    """Read frames and resample to 25 fps if the source has a different frame rate."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError("no frames in video")
    if fps > 0 and abs(fps - TARGET_FPS) > 0.5:
        target_n = max(1, int(round(len(frames) * TARGET_FPS / fps)))
        idx = np.linspace(0, len(frames) - 1, target_n).astype(int)
        frames = [frames[int(i)] for i in idx]
    return frames


def _detect_landmarks(frames_rgb):
    """MediaPipe BlazeFace: 4 keypoints (right eye, left eye, nose tip, mouth centre)."""
    import mediapipe as mp
    import numpy as np

    face_detection = mp.solutions.face_detection

    def _run(model_selection: int):
        detector = face_detection.FaceDetection(
            min_detection_confidence=0.5, model_selection=model_selection
        )
        out = []
        try:
            for frame in frames_rgb:
                res = detector.process(frame)
                if not res.detections:
                    out.append(None)
                    continue
                best, best_area = None, 0.0
                for det in res.detections:
                    box = det.location_data.relative_bounding_box
                    area = float(box.width) * float(box.height)
                    if area > best_area:
                        best_area = area
                        best = det
                ih, iw = frame.shape[:2]
                kps = best.location_data.relative_keypoints
                out.append(
                    np.array(
                        [[kps[k].x * iw, kps[k].y * ih] for k in range(4)],
                        dtype=np.float32,
                    )
                )
        finally:
            try:
                detector.close()
            except Exception:
                pass
        return out

    landmarks = _run(1)
    if all(item is None for item in landmarks):
        landmarks = _run(0)
    return landmarks


def _interpolate_landmarks(landmarks):
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    if not valid:
        return None
    for i in range(1, len(valid)):
        a, b = valid[i - 1], valid[i]
        if b - a > 1:
            start, stop = landmarks[a], landmarks[b]
            delta = stop - start
            for k in range(1, b - a):
                landmarks[a + k] = start + (k / float(b - a)) * delta
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    landmarks[: valid[0]] = [landmarks[valid[0]]] * valid[0]
    landmarks[valid[-1] :] = [landmarks[valid[-1]]] * (len(landmarks) - valid[-1])
    return landmarks


def _cut_patch(img, center, half: int = 48):
    import numpy as np

    cx, cy = float(center[0]), float(center[1])
    h, w = img.shape[:2]
    y0 = int(round(np.clip(cy - half, 0, h)))
    y1 = int(round(np.clip(cy + half, 0, h)))
    x0 = int(round(np.clip(cx - half, 0, w)))
    x1 = int(round(np.clip(cx + half, 0, w)))
    patch = img[y0:y1, x0:x1]
    if patch.shape[0] < 2 * half or patch.shape[1] < 2 * half:
        canvas = np.zeros((2 * half, 2 * half), dtype=img.dtype)
        ph, pw = patch.shape[:2]
        canvas[: min(2 * half, ph), : min(2 * half, pw)] = patch[: 2 * half, : 2 * half]
        patch = canvas
    return patch


def _crop_mouth_sequence(frames_bgr, landmarks, mean_face):
    """auto_avsr-style similarity alignment + 88x88 mouth crops."""
    import cv2
    import numpy as np

    reference = mean_face.astype(np.float32)
    stable_reference = np.vstack(
        [
            np.mean(reference[36:42], axis=0),
            np.mean(reference[42:48], axis=0),
            np.mean(reference[31:36], axis=0),
            np.mean(reference[48:68], axis=0),
        ]
    ).astype(np.float32)

    landmarks = _interpolate_landmarks(landmarks)
    crops = []
    n = len(frames_bgr)
    for idx, frame in enumerate(frames_bgr):
        margin = min(SMOOTH_MARGIN, idx, n - 1 - idx)
        smoothed = np.mean(
            [landmarks[x] for x in range(idx - margin, idx + margin + 1)], axis=0
        )
        smoothed = smoothed + landmarks[idx].mean(axis=0) - smoothed.mean(axis=0)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tform = cv2.estimateAffinePartial2D(smoothed, stable_reference, method=cv2.LMEDS)[0]
        if tform is None:
            tform = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        warped = cv2.warpAffine(
            gray,
            tform,
            dsize=(256, 256),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        transformed = smoothed @ tform[:, :2].T + tform[:, 2]
        patch96 = _cut_patch(warped, transformed[3], 48)
        crops.append(patch96[4:92, 4:92])
    return np.stack(crops).astype(np.uint8)


def _decode_log_probs(log_probs, tokens):
    import numpy as np

    blank = 0
    eos = len(tokens) - 1
    ids = []
    confs = []
    prev = None
    for row in log_probs:
        idx = int(np.argmax(row))
        if idx != prev and idx not in (blank, eos):
            tok = tokens[idx]
            if tok not in ("<unk>", "<blank>", "<eos>"):
                ids.append(idx)
                confs.append(float(np.exp(row[idx])))
        prev = idx
    text = "".join(tokens[i] for i in ids).replace("▁", " ")
    text = re.sub(r"'(\s)", r"\1", text)
    text = re.sub(r"(\s)'", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    confidence = float(np.mean(confs)) if confs else 0.0
    return text, confidence


def _merge_chunk_texts(texts):
    words = []
    for text in texts:
        chunk_words = text.split()
        if not chunk_words:
            continue
        if not words:
            words = chunk_words[:]
            continue
        overlap = 0
        max_k = min(len(words), len(chunk_words), 12)
        for k in range(max_k, 0, -1):
            if words[-k:] == chunk_words[:k]:
                overlap = k
                break
        words.extend(chunk_words[overlap:])
    return " ".join(words)


def _run_onnx_chunks(session, crops, tokens):
    import numpy as np

    chunks = []
    if len(crops) <= MAX_FRAMES:
        chunks = [crops]
    else:
        step = MAX_FRAMES - CHUNK_OVERLAP
        for start in range(0, len(crops), step):
            chunk = crops[start : start + MAX_FRAMES]
            if len(chunk) < 5:
                break
            chunks.append(chunk)
    texts = []
    confs = []
    for chunk in chunks:
        x = (chunk.astype(np.float32) / 255.0 - PIXEL_MEAN) / PIXEL_STD
        log_probs = session.run(["log_probs"], {"video": x[None, None]})[0]
        text, conf = _decode_log_probs(log_probs, tokens)
        texts.append(text)
        if conf > 0:
            confs.append(conf)
    merged = texts[0] if len(texts) == 1 else _merge_chunk_texts(texts)
    mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
    return merged, mean_conf


def text_to_phonemes(text: str):
    """ArpAbet phoneme stream for the recognised words (CMUdict via pronouncing)."""
    try:
        import pronouncing
    except Exception:
        return [], [w for w in re.findall(r"[A-Za-z']+", text)]

    phonemes = []
    oov = []
    for word in re.findall(r"[A-Za-z']+", text):
        phones = pronouncing.phones_for_word(word.lower())
        if phones:
            phonemes.extend(re.sub(r"\d", "", p) for p in phones[0].split())
        else:
            oov.append(word)
    return phonemes, oov


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="silent.mp4 (25 fps normalized video)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--mode", default=None)
    args = ap.parse_args()

    started = time.perf_counter()
    output_path = Path(args.output)
    mode = config.resolve_hw_mode(args.mode or os.getenv("VALLR_JOB_HW_MODE"))
    env_apply = config.apply_thread_env(mode)
    for k, v in env_apply.items():
        os.environ.setdefault(k, v)

    if args.assets_dir:
        base = Path(args.assets_dir)
        if not base.is_absolute():
            base = ROOT / base
        assets = {
            "present": (base / config.AUTOAVSR_MODEL_FILENAME).is_file()
            and (base / config.AUTOAVSR_TOKENS_FILENAME).is_file()
            and (base / config.AUTOAVSR_MEANFACE_FILENAME).is_file(),
            "model": base / config.AUTOAVSR_MODEL_FILENAME,
            "tokens": base / config.AUTOAVSR_TOKENS_FILENAME,
            "meanface": base / config.AUTOAVSR_MEANFACE_FILENAME,
        }
    else:
        assets = config.find_autoavsr_assets()

    engine_label = "AUTO-AVSR INT8"
    engine_id = "auto_avsr_lrs3_visual_int8_onnx"

    if not assets["present"]:
        result = {
            "status": "weights_missing",
            "engine": engine_id,
            "engine_label": engine_label,
            "expected_path": config.AUTOAVSR_MODEL_REL,
            "expected_paths": [
                config.AUTOAVSR_MODEL_REL,
                f"{config.AUTOAVSR_DIR_REL}/{config.AUTOAVSR_TOKENS_FILENAME}",
                f"{config.AUTOAVSR_DIR_REL}/{config.AUTOAVSR_MEANFACE_FILENAME}",
            ],
            "download_url": config.AUTOAVSR_REPO_URL,
            "manual_hint": (
                "Download lipread_ctc.int8.onnx + tokens.json from "
                f"{config.AUTOAVSR_REPO_URL} and 20words_mean_face.npy from the auto_avsr "
                f"repo into {config.AUTOAVSR_DIR_REL}/, or run scripts/download_weights.py"
            ),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        _write_result(output_path, result)
        return 0

    try:
        import cv2
        import numpy as np
        import onnxruntime as ort

        emit("EVENT", {"stage": "vallr_stage1", "status": "running"})
        stage1_started = time.perf_counter()

        tokens = json.loads(Path(assets["tokens"]).read_text(encoding="utf-8"))
        mean_face = np.load(str(assets["meanface"])).astype(np.float32)

        frames = _read_video_25fps(Path(args.input))
        frames_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
        landmarks = _detect_landmarks(frames_rgb)
        detected = sum(1 for lm in landmarks if lm is not None)
        total_frames = len(frames)

        if detected == 0:
            l1 = round((time.perf_counter() - stage1_started) * 1000, 1)
            emit("EVENT", {"stage": "vallr_stage1", "status": "done", "latency_ms": l1})
            emit("EVENT", {"stage": "vallr_stage2", "status": "done", "latency_ms": 0})
            result = {
                "status": "ok",
                "engine": engine_id,
                "engine_label": engine_label,
                "text": "",
                "confidence": 0.0,
                "frames": total_frames,
                "processed_frames": total_frames,
                "ctc_steps": 0,
                "face_detected_frames": 0,
                "phonemes": [],
                "phoneme_string": "",
                "oov_words": [],
                "model_path": config.display_path(assets["model"]),
                "device": "cpu",
                "note": "No face detected in the video frames.",
                "stage1_latency_ms": l1,
                "stage2_latency_ms": 0.0,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
            _write_result(output_path, result)
            return 0

        crops = _crop_mouth_sequence(frames, landmarks, mean_face)

        so = ort.SessionOptions()
        so.intra_op_num_threads = config.cpu_threads()
        so.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if mode == "GPU_FULL" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = ort.InferenceSession(str(assets["model"]), sess_options=so, providers=providers)
        device_used = "cuda" if providers[0] == "CUDAExecutionProvider" else "cpu"

        raw_text, confidence = _run_onnx_chunks(session, crops, tokens)
        stage1_latency = round((time.perf_counter() - stage1_started) * 1000, 1)
        emit("EVENT", {"stage": "vallr_stage1", "status": "done", "latency_ms": stage1_latency})

        emit("EVENT", {"stage": "vallr_stage2", "status": "running"})
        stage2_started = time.perf_counter()
        phonemes, oov = text_to_phonemes(raw_text)
        phoneme_string = " ".join(phonemes)
        stage2_latency = round((time.perf_counter() - stage2_started) * 1000, 1)
        emit("EVENT", {"stage": "vallr_stage2", "status": "done", "latency_ms": stage2_latency})

        note = ""
        if not raw_text:
            note = "Visual CTC produced an empty transcript for this clip."
        elif oov:
            note = f"{len(oov)} word(s) not in CMUdict were omitted from the phoneme stream."

        result = {
            "status": "ok",
            "engine": engine_id,
            "engine_label": engine_label,
            "text": raw_text,
            "confidence": round(confidence, 4),
            "frames": total_frames,
            "processed_frames": len(crops),
            "ctc_steps": len(crops),
            "face_detected_frames": detected,
            "phonemes": phonemes,
            "phoneme_string": phoneme_string,
            "oov_words": oov,
            "model_path": config.display_path(assets["model"]),
            "device": device_used,
            "note": note,
            "stage1_latency_ms": stage1_latency,
            "stage2_latency_ms": stage2_latency,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        _write_result(output_path, result)
        return 0

    except Exception as exc:
        result = {
            "status": "error",
            "engine": engine_id,
            "engine_label": engine_label,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        _write_result(output_path, result)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
