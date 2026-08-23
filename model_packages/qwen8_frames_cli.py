from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".mpeg", ".mpg"}


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("qwen8_frames_cli")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(str(log_path), maxBytes=50 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def safe_name(value: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "unknown"


def read_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        obj = json.loads(text)
        if isinstance(obj, dict):
            rows = obj.get("records", [obj])
        else:
            rows = obj
    return [row for row in rows if isinstance(row, dict)]


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def normalize_video_id(value: str) -> str:
    value = str(value or "").strip()
    if value.lower().endswith(tuple(VIDEO_EXTS)):
        value = Path(value).stem
    return value.split("?", 1)[0].split("#", 1)[0]


def candidate_video_keys(value: str) -> List[str]:
    base = normalize_video_id(value)
    candidates = [base]
    if "&" in base:
        candidates.append(base.split("&", 1)[0])
    out: List[str] = []
    seen = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            out.append(candidate)
            seen.add(candidate)
    return out


def loose_video_key(value: str) -> str:
    value = normalize_video_id(value).lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")


def build_video_index(video_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for path in video_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            for key in candidate_video_keys(path.stem):
                index.setdefault(key, path)
    return index


def resolve_video_path(row: Dict[str, Any], index: Dict[str, Path]) -> Optional[Path]:
    lookup_keys: List[str] = []
    raw_video_id = str(row.get("video_id", "")).strip()
    for key in candidate_video_keys(raw_video_id):
        lookup_keys.append(key)
        if key in index:
            return index[key]
    raw_path = str(row.get("video_path", "")).strip()
    if raw_path:
        for key in candidate_video_keys(Path(raw_path).stem):
            lookup_keys.append(key)
            if key in index:
                return index[key]
    loose_keys = [loose_video_key(key) for key in lookup_keys]
    loose_keys = [key for key in loose_keys if key]
    for indexed_key, video_path in index.items():
        loose_indexed = loose_video_key(indexed_key)
        if any(key == loose_indexed or key in loose_indexed for key in loose_keys):
            return video_path
    return None


def build_prompt(row: Dict[str, Any]) -> str:
    return str(row.get("normalized_instruction") or row.get("instruction") or "").strip()


def _resize_rgb(frame_rgb, max_side: int):
    h, w = frame_rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return frame_rgb
    scale = max_side / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def video_to_pil_frames_cv2(video_path: Path, fps: float, max_frames: int, max_side: int) -> List[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    if fps <= 0:
        cap.release()
        raise ValueError(f"fps must be > 0, got {fps}")

    step_ms = 1000.0 / fps
    next_target_ms = 0.0
    frames: List[Image.Image] = []

    ok, first_bgr = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Failed to read the first frame")
    first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    frames.append(Image.fromarray(_resize_rgb(first_rgb, max_side)).convert("RGB"))
    next_target_ms += step_ms

    while len(frames) < max_frames:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        cur_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if cur_ms + 1e-6 < next_target_ms:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(_resize_rgb(frame_rgb, max_side)).convert("RGB"))
        while next_target_ms <= cur_ms:
            next_target_ms += step_ms

    cap.release()
    if not frames:
        raise RuntimeError("Frame extraction returned empty frames=[]")
    return frames


def video_to_pil_frames_ffmpeg(video_path: Path, fps: float, max_frames: int, max_side: int) -> List[Image.Image]:
    vf = f"fps={fps},scale={max_side}:{max_side}:force_original_aspect_ratio=decrease"
    with tempfile.TemporaryDirectory(prefix="qwen8_frames_") as tmpdir:
        out_pat = str(Path(tmpdir) / "frame_%06d.jpg")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            "none",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-frames:v",
            str(max_frames),
            "-q:v",
            "3",
            out_pat,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"ffmpeg frame extraction failed: {err[:500]}")
        frames = [Image.open(path).convert("RGB") for path in sorted(Path(tmpdir).glob("frame_*.jpg"))]
        if not frames:
            raise RuntimeError("ffmpeg produced no frames")
        return frames


def video_to_pil_frames(video_path: Path, fps: float, max_frames: int, max_side: int, logger: logging.Logger) -> List[Image.Image]:
    try:
        frames = video_to_pil_frames_cv2(video_path, fps, max_frames, max_side)
        logger.info("[FRAMES_OK] backend=cv2 video=%s frames=%s", video_path.name, len(frames))
        return frames
    except Exception as first:
        logger.warning("[FRAMES_FAIL] backend=cv2 video=%s err=%s: %s", video_path.name, type(first).__name__, first)
        frames = video_to_pil_frames_ffmpeg(video_path, fps, max_frames, max_side)
        logger.info("[FRAMES_OK] backend=ffmpeg video=%s frames=%s", video_path.name, len(frames))
        return frames


def _frames_payload_chars(frames: List[Image.Image]) -> int:
    total = 0
    with tempfile.TemporaryDirectory(prefix="qwen8_payload_") as tmpdir:
        for idx, frame in enumerate(frames):
            path = Path(tmpdir) / f"{idx:06d}.jpg"
            frame.save(path, format="JPEG", quality=90)
            total += len(base64.b64encode(path.read_bytes()))
    return total


def load_model(model_path: Path, logger: logging.Logger, adapter_path: Optional[Path] = None):
    logger.info("[LOAD_MODEL] path=%s adapter=%s", model_path, adapter_path)
    start = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    model.eval()
    logger.info("[LOAD_MODEL_DONE] seconds=%.2f", time.time() - start)
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(idx) / (1024**3)
            total = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
            logger.info("[GPU] idx=%s allocated=%.2fGB total=%.2fGB", idx, allocated, total)
    return model, processor


@torch.inference_mode()
def call_qwen(
    *,
    model,
    processor,
    frames: List[Image.Image],
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    logger: logging.Logger,
) -> str:
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend({"type": "image", "image": frame} for frame in frames)
    messages = [{"role": "user", "content": content}]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat_text], images=frames, return_tensors="pt", padding=True)

    device = next(model.parameters()).device
    inputs = {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}
    logger.info("[TOKENS] input_tokens=%s frames=%s", int(inputs["input_ids"].shape[1]), len(frames))

    do_sample = temperature > 1e-6
    gen_kwargs: Dict[str, Any] = {"max_new_tokens": int(max_new_tokens), "do_sample": bool(do_sample)}
    if do_sample:
        gen_kwargs.update({"temperature": float(temperature), "top_p": float(top_p)})

    generated_ids = model.generate(**inputs, **gen_kwargs)
    prompt_len = int(inputs["input_ids"].shape[1])
    completion_ids = generated_ids[:, prompt_len:]
    return processor.batch_decode(
        completion_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-path", default=os.environ.get("QWEN3VL_8B_MODEL_PATH", "models/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--model-name", default="Qwen3-VL-8B-Instruct")
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--max-side", type=int, default=1080)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    input_json = Path(args.input_json)
    video_dir = Path(args.video_dir)
    out_dir = Path(args.out_dir)
    model_path = Path(args.model_path)
    adapter_path = Path(args.adapter_path) if args.adapter_path else None
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_tag = f"{str(args.fps).replace('.', 'p')}fps_{int(args.max_side)}max"
    logger = setup_logger(out_dir / f"infer={safe_name(args.model_name)}__frames_{frame_tag}__run.log")

    rows = read_json_or_jsonl(input_json)
    if args.limit > 0:
        rows = rows[: args.limit]
    video_index = build_video_index(video_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"infer={safe_name(args.model_name)}__frames_{frame_tag}__raw_outputs__{ts}.jsonl"
    err_path = out_dir / f"infer={safe_name(args.model_name)}__frames_{frame_tag}__errors__{ts}.jsonl"

    append_jsonl(
        out_path,
        {
            "_meta": {
                "input_json": str(input_json),
                "video_dir": str(video_dir),
                "infer_model": args.model_name,
                "model_path": str(model_path),
                "adapter_path": str(adapter_path) if adapter_path else "",
                "input_mode": "frames",
                "frame_fps": args.fps,
                "frame_max_side": args.max_side,
                "frame_max_frames": args.max_frames,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_new_tokens": args.max_new_tokens,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        },
    )

    logger.info(
        "[INIT] rows=%s indexed_videos=%s model=%s fps=%s max_side=%s max_frames=%s temp=%s top_p=%s",
        len(rows),
        len(video_index),
        args.model_name,
        args.fps,
        args.max_side,
        args.max_frames,
        args.temperature,
        args.top_p,
    )
    model, processor = load_model(model_path, logger, adapter_path=adapter_path)

    ok_count = 0
    err_count = 0
    for idx, row in enumerate(rows, 1):
        out = dict(row)
        video_id = str(row.get("video_id", "")).strip()
        video_path = resolve_video_path(row, video_index)
        prompt = build_prompt(row)
        logger.info("[ITEM] %s/%s video_id=%s", idx, len(rows), video_id)

        if video_path is None:
            out.update({"infer_model": args.model_name, "error": "video_not_found", "input_mode": "frames"})
            append_jsonl(out_path, out)
            append_jsonl(err_path, out)
            err_count += 1
            continue
        if not prompt:
            out.update({"infer_model": args.model_name, "error": "missing_instruction", "video_path": str(video_path)})
            append_jsonl(out_path, out)
            append_jsonl(err_path, out)
            err_count += 1
            continue

        try:
            frames = video_to_pil_frames(video_path, args.fps, args.max_frames, args.max_side, logger)
            payload_chars = _frames_payload_chars(frames)
            logger.info("[PAYLOAD_PROXY] frames=%s total_base64_chars=%s", len(frames), payload_chars)
            model_output = call_qwen(
                model=model,
                processor=processor,
                frames=frames,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                logger=logger,
            )
            out.update(
                {
                    "infer_model": args.model_name,
                    "instruction": prompt,
                    "model_output": model_output,
                    "video_path": str(video_path),
                    "input_mode": "frames",
                    "frame_fps": args.fps,
                    "frame_max_side": args.max_side,
                    "frame_count": len(frames),
                }
            )
            append_jsonl(out_path, out)
            ok_count += 1
            logger.info("[ITEM_OK] video_id=%s ok=%s err=%s", video_id, ok_count, err_count)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            logger.exception("[OOM] video_id=%s", video_id)
            out.update(
                {
                    "infer_model": args.model_name,
                    "error": "cuda_oom",
                    "err_type": type(exc).__name__,
                    "err_msg": str(exc),
                    "video_path": str(video_path),
                    "input_mode": "frames",
                }
            )
            append_jsonl(out_path, out)
            append_jsonl(err_path, out)
            err_count += 1
        except Exception as exc:
            logger.exception("[INFER_ERROR] video_id=%s", video_id)
            out.update(
                {
                    "infer_model": args.model_name,
                    "error": "infer_failed",
                    "err_type": type(exc).__name__,
                    "err_msg": str(exc),
                    "video_path": str(video_path),
                    "input_mode": "frames",
                }
            )
            append_jsonl(out_path, out)
            append_jsonl(err_path, out)
            err_count += 1
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    logger.info("[DONE] ok=%s err=%s raw=%s errors=%s", ok_count, err_count, out_path, err_path)
    print(out_path)


if __name__ == "__main__":
    main()
