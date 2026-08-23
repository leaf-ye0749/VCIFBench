from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import openai
from openai import APIConnectionError, APITimeoutError


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".mpeg", ".mpg"}
_WRITE_LOCK = threading.Lock()


def openai_client_kwargs(api_key: str, base_url: str, timeout: float) -> Dict[str, Any]:
    """Build client options while preserving the OpenAI SDK default endpoint."""
    kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": timeout}
    if base_url.strip():
        kwargs["base_url"] = base_url.strip()
    return kwargs


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("gpt_frames_cli")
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
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "unknown"


def format_number_label(value: float) -> str:
    text = ("%g" % value).replace(".", "p")
    return safe_name(text)


def normalize_video_id(value: str) -> str:
    value = str(value or "").strip()
    if value.lower().endswith(tuple(VIDEO_EXTS)):
        value = Path(value).stem
    return value.split("?", 1)[0].split("#", 1)[0]


def loose_video_key(value: str) -> str:
    value = normalize_video_id(value).lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")


def candidate_video_keys(value: str) -> List[str]:
    base = normalize_video_id(value)
    candidates = [base, loose_video_key(base)]
    if "&" in base:
        candidates.append(base.split("&", 1)[0])
        candidates.append(loose_video_key(base.split("&", 1)[0]))
    out: List[str] = []
    seen = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            out.append(candidate)
            seen.add(candidate)
    return out


def build_video_index(video_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for path in video_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            for key in candidate_video_keys(path.stem):
                index.setdefault(key, path)
    return index


def resolve_video_path(row: Dict[str, Any], index: Dict[str, Path]) -> Optional[Path]:
    candidates: List[str] = []
    raw_video_id = str(row.get("video_id", "")).strip()
    if raw_video_id:
        candidates.append(raw_video_id)
    raw_path = str(row.get("video_path", "")).strip()
    if raw_path:
        candidates.append(Path(raw_path).name)
        candidates.append(Path(raw_path).stem)

    for candidate in candidates:
        for key in candidate_video_keys(candidate):
            if key in index:
                return index[key]

    loose_candidates = [loose_video_key(candidate) for candidate in candidates]
    loose_candidates = [candidate for candidate in loose_candidates if candidate]
    for indexed_key, path in index.items():
        loose_indexed = loose_video_key(indexed_key)
        if any(candidate == loose_indexed or candidate in loose_indexed for candidate in loose_candidates):
            return path
    return None


def build_prompt(row: Dict[str, Any]) -> str:
    return str(row.get("normalized_instruction") or row.get("instruction") or "").strip()


def encode_frame(frame, max_side: int) -> Optional[str]:
    h, w = frame.shape[:2]
    long_side = max(h, w)
    if long_side > max_side:
        scale = max_side / float(long_side)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        return None
    return base64.b64encode(buf).decode("utf-8")


def video_to_frames_cv2(video_path: Path, fps: float, max_frames: int, max_side: int) -> List[str]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    if fps <= 0:
        cap.release()
        raise ValueError(f"fps must be > 0, got {fps}")

    step_ms = 1000.0 / fps
    next_target_ms = 0.0
    frames: List[str] = []

    ok, first = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Failed to read the first frame")
    first_b64 = encode_frame(first, max_side)
    if first_b64:
        frames.append(first_b64)
    next_target_ms += step_ms

    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        cur_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if cur_ms + 1e-6 < next_target_ms:
            continue
        b64 = encode_frame(frame, max_side)
        if b64:
            frames.append(b64)
        while next_target_ms <= cur_ms:
            next_target_ms += step_ms

    cap.release()
    if not frames:
        raise RuntimeError("Frame extraction returned empty frames=[]")
    return frames


def video_to_frames_ffmpeg(video_path: Path, fps: float, max_frames: int, max_side: int) -> List[str]:
    vf = f"fps={fps},scale={max_side}:{max_side}:force_original_aspect_ratio=decrease"
    with tempfile.TemporaryDirectory(prefix="gpt_frames_") as tmpdir:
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
        frames = [base64.b64encode(path.read_bytes()).decode("utf-8") for path in sorted(Path(tmpdir).glob("frame_*.jpg"))]
        if not frames:
            raise RuntimeError("ffmpeg produced no frames")
        return frames


def video_to_frames(video_path: Path, fps: float, max_frames: int, max_side: int, logger: logging.Logger) -> List[str]:
    try:
        frames = video_to_frames_cv2(video_path, fps, max_frames, max_side)
        logger.info("[FRAMES_OK] backend=cv2 video=%s frames=%s", video_path.name, len(frames))
        return frames
    except Exception as first:
        logger.warning("[FRAMES_FAIL] backend=cv2 video=%s err=%s: %s", video_path.name, type(first).__name__, first)
        frames = video_to_frames_ffmpeg(video_path, fps, max_frames, max_side)
        logger.info("[FRAMES_OK] backend=ffmpeg video=%s frames=%s", video_path.name, len(frames))
        return frames


def call_model(
    *,
    client: openai.OpenAI,
    model: str,
    prompt: str,
    frames_b64: List[str],
    max_tokens: int,
    temperature: float,
    logger: logging.Logger,
) -> str:
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}} for b64 in frames_b64)
    logger.info("[PAYLOAD] model=%s frames=%s total_base64_chars=%s", model, len(frames_b64), sum(len(x) for x in frames_b64))

    last_err: Optional[BaseException] = None
    for attempt in range(1, 6):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            text = (response.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError("empty model response")
            return text
        except (
            APITimeoutError,
            APIConnectionError,
            openai.APIStatusError,
            openai.RateLimitError,
            httpx.WriteTimeout,
            httpx.ReadTimeout,
            httpx.ConnectTimeout,
            httpx.RemoteProtocolError,
            RuntimeError,
        ) as exc:
            last_err = exc
            wait = min(60, 2**attempt)
            logger.warning("[API_RETRY] attempt=%s/5 wait=%ss err=%s: %s", attempt, wait, type(exc).__name__, exc)
            time.sleep(wait)
    raise RuntimeError(f"API failed after retries: {last_err}")


def process_video_group(
    *,
    video_path: Path,
    rows: List[Dict[str, Any]],
    out_path: Path,
    err_path: Path,
    api_key: str,
    base_url: str,
    model: str,
    fps: float,
    max_frames: int,
    max_side: int,
    max_tokens: int,
    temperature: float,
    logger: logging.Logger,
) -> Tuple[int, int]:
    ok_count = 0
    err_count = 0
    try:
        frames = video_to_frames(video_path, fps, max_frames, max_side, logger)
    except Exception as exc:
        logger.exception("[FRAME_GROUP_ERROR] video=%s rows=%s", video_path, len(rows))
        for row in rows:
            out = dict(row)
            out.update(
                {
                    "infer_model": model,
                    "error": "frame_extraction_failed",
                    "err_type": type(exc).__name__,
                    "err_msg": str(exc),
                    "video_path": str(video_path),
                    "input_mode": "frames",
                    "frame_fps": fps,
                    "frame_max_side": max_side,
                }
            )
            append_jsonl(out_path, out)
            append_jsonl(err_path, out)
            err_count += 1
        return ok_count, err_count

    client = openai.OpenAI(**openai_client_kwargs(api_key, base_url, 600))
    for row in rows:
        out = dict(row)
        prompt = build_prompt(row)
        if not prompt:
            out.update({"infer_model": model, "error": "missing_instruction", "video_path": str(video_path)})
            append_jsonl(out_path, out)
            append_jsonl(err_path, out)
            err_count += 1
            continue
        try:
            out["instruction"] = prompt
            out["model_output"] = call_model(
                client=client,
                model=model,
                prompt=prompt,
                frames_b64=frames,
                max_tokens=max_tokens,
                temperature=temperature,
                logger=logger,
            )
            out["infer_model"] = model
            out["video_path"] = str(video_path)
            out["input_mode"] = "frames"
            out["frame_fps"] = fps
            out["frame_max_side"] = max_side
            out["frame_count"] = len(frames)
            append_jsonl(out_path, out)
            ok_count += 1
            logger.info("[ITEM_OK] video_id=%s ok=%s/%s", row.get("video_id"), ok_count, len(rows))
        except Exception as exc:
            logger.exception("[INFER_ERROR] video_id=%s", row.get("video_id"))
            out.update(
                {
                    "infer_model": model,
                    "error": "infer_failed",
                    "err_type": type(exc).__name__,
                    "err_msg": str(exc),
                    "video_path": str(video_path),
                    "input_mode": "frames",
                    "frame_fps": fps,
                    "frame_max_side": max_side,
                    "frame_count": len(frames),
                }
            )
            append_jsonl(out_path, out)
            append_jsonl(err_path, out)
            err_count += 1
    return ok_count, err_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="gpt-5-chat-latest")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--max-side", type=int, default=1080)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable: {args.api_key_env}")

    input_json = Path(args.input_json)
    video_dir = Path(args.video_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_label = f"frames_{format_number_label(args.fps)}fps_{int(args.max_side)}max"
    logger = setup_logger(out_dir / f"infer={safe_name(args.model)}__{frame_label}__run.log")

    rows = read_json_or_jsonl(input_json)
    video_index = build_video_index(video_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"infer={safe_name(args.model)}__{frame_label}__raw_outputs__{ts}.jsonl"
    err_path = out_dir / f"infer={safe_name(args.model)}__{frame_label}__errors__{ts}.jsonl"

    meta = {
        "_meta": {
            "input_json": str(input_json),
            "video_dir": str(video_dir),
            "infer_model": args.model,
            "input_mode": "frames",
            "frame_fps": args.fps,
            "frame_max_side": args.max_side,
            "frame_max_frames": args.max_frames,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "workers_by_video": args.workers,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    }
    append_jsonl(out_path, meta)

    groups: Dict[str, Tuple[Optional[Path], List[Dict[str, Any]]]] = {}
    for row in rows:
        video_path = resolve_video_path(row, video_index)
        key = str(video_path) if video_path else f"missing::{row.get('video_id')}"
        if key not in groups:
            groups[key] = (video_path, [])
        groups[key][1].append(row)

    logger.info(
        "[INIT] rows=%s groups=%s indexed_videos=%s model=%s fps=%s max_side=%s temp=%s workers=%s",
        len(rows),
        len(groups),
        len(video_index),
        args.model,
        args.fps,
        args.max_side,
        args.temperature,
        args.workers,
    )

    total_ok = 0
    total_err = 0
    futures = []
    with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for _, (video_path, group_rows) in groups.items():
            if video_path is None:
                for row in group_rows:
                    out = dict(row)
                    out.update({"infer_model": args.model, "error": "video_not_found", "input_mode": "frames"})
                    append_jsonl(out_path, out)
                    append_jsonl(err_path, out)
                    total_err += 1
                continue
            futures.append(
                executor.submit(
                    process_video_group,
                    video_path=video_path,
                    rows=group_rows,
                    out_path=out_path,
                    err_path=err_path,
                    api_key=api_key,
                    base_url=args.base_url,
                    model=args.model,
                    fps=args.fps,
                    max_frames=args.max_frames,
                    max_side=args.max_side,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    logger=logger,
                )
            )

        completed = 0
        for future in cf.as_completed(futures):
            ok, err = future.result()
            completed += 1
            total_ok += ok
            total_err += err
            logger.info("[PROGRESS] completed_video_groups=%s/%s ok=%s err=%s", completed, len(futures), total_ok, total_err)

    logger.info("[DONE] ok=%s err=%s raw=%s errors=%s", total_ok, total_err, out_path, err_path)
    print(out_path)


if __name__ == "__main__":
    main()
