import os
import argparse
import json
import base64
import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional
import subprocess
import tempfile
import shutil

import cv2
import torch
from PIL import Image
from io import BytesIO

from transformers import AutoModel  


# ============================================================
# Logging (same style as yours)
# ============================================================
def setup_logger(log_path: Path, name: str = "runner") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = RotatingFileHandler(str(log_path), maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ============================================================
# IO helpers (json / jsonl)
# ============================================================
def read_json_or_jsonl(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        items = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
        return items
    return json.loads(text)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ============================================================
# Video lookup
# ============================================================
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv"}


def normalize_video_id(s: str) -> str:
    s = (s or "").strip()
    if s.lower().endswith(tuple(VIDEO_EXTS)):
        s = Path(s).stem
    s = s.split("?", 1)[0].split("#", 1)[0]
    return s


def loose_video_key(s: str) -> str:
    s = normalize_video_id(s).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def candidate_video_keys(s: str) -> List[str]:
    s = normalize_video_id(s)
    keys = [s, loose_video_key(s)]
    if "&" in s:
        keys.append(s.split("&", 1)[0])
        keys.append(loose_video_key(s.split("&", 1)[0]))
    out = []
    seen = set()
    for k in keys:
        if k and k not in seen:
            out.append(k)
            seen.add(k)
    return out


def build_video_index(video_dir: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for p in video_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            for key in candidate_video_keys(p.stem):
                idx.setdefault(key, p)
    return idx


def resolve_video_path(video_id: str, vid_index: Dict[str, Path]) -> Optional[Path]:
    for key in candidate_video_keys(video_id):
        video_path = vid_index.get(key)
        if video_path is not None:
            return video_path

    loose_candidates = [loose_video_key(k) for k in candidate_video_keys(video_id)]
    loose_candidates = [k for k in loose_candidates if k]
    for indexed_key, video_path in vid_index.items():
        loose_indexed = loose_video_key(indexed_key)
        if any(k == loose_indexed or k in loose_indexed for k in loose_candidates):
            return video_path
    return None


# ============================================================
# Frame extraction (keep your behavior: cv2 fast path, ffmpeg fallback)
# ============================================================
def video_to_frames_base64_fast(
    video_path: Path,
    logger: logging.Logger,
    fps: float = 0.5,
    max_frames: int = 120,
    max_side: int = 1080,
) -> List[str]:
    """
    先 OpenCV 抽帧（快），失败则 ffmpeg 抽帧（稳）。
    返回：JPEG base64（无 data:image 前缀）。
    """
    video_path = Path(video_path)
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if not video_path.exists():
        raise ValueError(f"Video file not found: {video_path}")

    def _opencv_path() -> List[str]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Cannot open video via cv2: {video_path}")

        step_ms = 1000.0 / fps
        next_target_ms = 0.0
        frames_b64: List[str] = []

        ok, first = cap.read()
        if not ok or first is None:
            cap.release()
            raise RuntimeError("Failed to read the first frame (cv2)")

        h0, w0 = first.shape[:2]
        logger.info(f"[FRAME] first_frame_size={w0}x{h0}")

        def encode_frame(frame):
            h, w = frame.shape[:2]
            long_side = max(h, w)
            if long_side > max_side:
                scale = max_side / float(long_side)
                new_w = int(round(w * scale))
                new_h = int(round(h * scale))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            ok2, buf = cv2.imencode(".jpg", frame)
            if not ok2:
                return None
            return base64.b64encode(buf).decode("utf-8")

        b0 = encode_frame(first)
        if b0 is not None:
            frames_b64.append(b0)
        next_target_ms += step_ms

        while len(frames_b64) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            cur_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if cur_ms + 1e-6 < next_target_ms:
                continue

            b = encode_frame(frame)
            if b is not None:
                frames_b64.append(b)

            if len(frames_b64) % 10 == 0:
                logger.info(f"[FRAME_STEP] extracted={len(frames_b64)} last_t_ms={cur_ms:.0f}")

            while next_target_ms <= cur_ms:
                next_target_ms += step_ms

        cap.release()
        if not frames_b64:
            raise RuntimeError("Frame extraction returned empty frames=[] (cv2)")
        return frames_b64

    def _ffmpeg_fallback() -> List[str]:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg not found in PATH, cannot fallback")

        tmpdir = Path(tempfile.mkdtemp(prefix="ff_frames_"))
        try:
            out_pat = str(tmpdir / "frame_%06d.jpg")
            vf = (
                f"fps={fps},"
                f"scale='if(gt(iw,ih),{max_side},-1)':'if(gt(iw,ih),-1,{max_side})'"
            )
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel", "error",
                "-i", str(video_path),
                "-vf", vf,
                "-q:v", "2",
                "-frames:v", str(max_frames),
                out_pat,
            ]
            logger.info(f"[FFMPEG] fallback_extract cmd={' '.join(cmd[:6])} ...")
            subprocess.run(cmd, check=True)

            frames = sorted(tmpdir.glob("frame_*.jpg"))
            if not frames:
                raise RuntimeError("ffmpeg extracted 0 frames")

            frames_b64: List[str] = []
            for f in frames:
                frames_b64.append(base64.b64encode(f.read_bytes()).decode("utf-8"))

            logger.info(f"[FFMPEG] fallback extracted={len(frames_b64)}")
            return frames_b64
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    try:
        return _opencv_path()
    except Exception as e:
        logger.warning(f"[FRAME_WARN] cv2 failed, fallback to ffmpeg. err={type(e).__name__}: {e}")
        try:
            return _ffmpeg_fallback()
        except Exception as e2:
            raise RuntimeError(
                f"Failed to extract frames. cv2_err={type(e).__name__}: {e} | "
                f"ffmpeg_err={type(e2).__name__}: {e2}"
            )


def b64_frames_to_pil(frames_b64: List[str]) -> List[Image.Image]:
    images: List[Image.Image] = []
    for b64 in frames_b64:
        img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
        images.append(img)
    return images


def downsample_images(images: List[Image.Image], max_images: int) -> List[Image.Image]:
    if max_images <= 0 or len(images) <= max_images:
        return images
    stride = max(1, len(images) // max_images)
    return images[::stride][:max_images]


# ============================================================
# MiniCPM-o 4.5 inference (official: model.chat with msgs)
# ============================================================
@torch.inference_mode()
def call_minicpm_o45_with_frames(
    logger: logging.Logger,
    model,
    images: List[Image.Image],
    prompt_text: str,
    max_new_tokens: int = 1024,
    temperature: float = 0.1,
    max_images: int = 50,
) -> str:
    """Run MiniCPM video chat with decoded frames followed by the prompt."""
    images = downsample_images(images, max_images=max_images)
    logger.info(f"[MINICPM] n_images={len(images)} max_new_tokens={max_new_tokens} temp={temperature}")

    # MiniCPM-o accepts PIL images and text in the native message format.
    msgs = [{"role": "user", "content": images + [prompt_text]}]

    do_sample = temperature > 1e-6
    # Keep the model's video-chat generation controls explicit.
    out = model.chat(
        msgs=msgs,
        max_new_tokens=int(max_new_tokens),
        do_sample=bool(do_sample),
        temperature=float(temperature) if do_sample else None,
        use_image_id=False,
        max_slice_nums=1,
        use_tts_template=False,
        enable_thinking=False,
    )
    # 有的实现直接返回 str；有的可能返回 dict（更复杂模式）。这里做个兼容。
    if isinstance(out, str):
        return out.strip()
    if isinstance(out, dict) and "text" in out:
        return str(out["text"]).strip()
    return str(out).strip()


# ============================================================
# Prompt
# ============================================================
def build_prompt_from_record(record: Dict[str, Any]) -> str:
    return record.get("normalized_instruction", record.get("instruction", "")) or ""


# ============================================================
# Model loader (align with official init args)
# ============================================================
def load_minicpm_o45_local(model_path_or_id: str, logger: logging.Logger):
    """Load MiniCPM-o-4.5 in vision-only mode."""
    logger.info(f"[LOAD_MODEL] MiniCPM-o-4.5 from={model_path_or_id}")
    logger.info(f"[LOAD_MODEL] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','(not set)')}")

    kwargs = dict(
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        init_vision=True,
        init_audio=False,
        init_tts=False,
    )

    try:
        model = AutoModel.from_pretrained(
            model_path_or_id,
            device_map="auto",
            low_cpu_mem_usage=True,
            **kwargs,
        )
        model.eval()
        logger.info("[LOAD_MODEL] loaded with device_map=auto")
        return model
    except Exception as e:
        logger.warning(f"[LOAD_MODEL_WARN] device_map=auto failed, fallback to cuda: {type(e).__name__}: {e}")

    model = AutoModel.from_pretrained(model_path_or_id, **kwargs)
    model.eval().cuda()
    logger.info("[LOAD_MODEL] loaded with .cuda()")
    return model


# ============================================================
# Main run: model -> evaluate -> write outputs (interface kept the same)
# ============================================================
def run_inference_and_evaluate(
    input_path: Path,
    video_dir: Path,
    out_dir: Path,
    model_name: str,
    api_key: str,     # kept, unused
    base_url: str,    # kept, unused
    api_model: str,   # local path or model id
    fps: float = 0.5,
    max_frames: int = 120,
    max_side: int = 1080,
    max_new_tokens: int = 1024,
    temperature: float = 0.1,
    max_images: Optional[int] = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "run.log", name="runner")
    RUN_EVAL = os.environ.get("RUN_EVAL", "0").strip() not in ("0", "false", "False", "no", "NO")
    logger.info(f"[MODE] RUN_EVAL={RUN_EVAL}")
    logger.info(f"[INIT] input={input_path} video_dir={video_dir} out_dir={out_dir}")
    resolved_max_images = int(max_images) if max_images is not None else int(max_frames)
    logger.info(
        f"[INIT] model_name={model_name} api_model(local_or_id)={api_model} "
        f"fps={fps} max_frames={max_frames} max_side={max_side} "
        f"max_new_tokens={max_new_tokens} temperature={temperature} max_images={resolved_max_images}"
    )

    logger.info("[INDEX] building video index...")
    vid_index = build_video_index(video_dir)
    logger.info(f"[INDEX] indexed_videos={len(vid_index)}")

    # Load MiniCPM-o 4.5
    model = load_minicpm_o45_local(api_model, logger=logger)

    # Judge config (unchanged)
    session = None
    if RUN_EVAL:
        from evaluation.evaluate import EvaluationSession, EvalConfig
        cfg = EvalConfig(
            base_url=os.environ.get("OPENAI_BASE_URL", "") or base_url,
            api_key=os.environ.get("OPENAI_API_KEY", "") or api_key,
            llm_model=os.environ.get("VCIF_JUDGE_MODEL", "gpt-5"),
        )
        session = EvaluationSession(
            model_name=model_name,
            out_dir=out_dir,
            cfg=cfg,
            infer_model=model_name,
            judge_model=os.environ.get("VCIF_JUDGE_MODEL", "gpt-5"),
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_out_path = out_dir / f"{model_name}_raw_outputs_{ts}.jsonl"

    data = read_json_or_jsonl(input_path)
    if isinstance(data, dict):
        records = data["records"] if "records" in data and isinstance(data["records"], list) else [data]
    else:
        records = data if isinstance(data, list) else []

    logger.info(f"[LOAD] records={len(records)} from {input_path}")

    for i, record in enumerate(records, 1):
        if not isinstance(record, dict):
            logger.warning(f"[SKIP] idx={i} not_a_dict")
            continue

        video_id = str(record.get("video_id", "")).strip()
        if not video_id:
            logger.warning(f"[SKIP] idx={i} missing_video_id")
            continue

        logger.info(f"[ITEM] {i}/{len(records)} video_id={video_id}")

        video_path = resolve_video_path(video_id, vid_index)
        if video_path is None:
            logger.error(f"[MISS_VIDEO] video_id={video_id} not_found_in={video_dir}")
            append_jsonl(raw_out_path, {"video_id": video_id, "error": "video_not_found", "video_dir": str(video_dir)})
            continue

        prompt_text = build_prompt_from_record(record)
        if not prompt_text:
            logger.error(f"[MISS_PROMPT] video_id={video_id} missing_instruction")
            append_jsonl(raw_out_path, {"video_id": video_id, "error": "missing_instruction", "video_path": str(video_path)})
            continue

        try:
            frames_b64 = video_to_frames_base64_fast(
                video_path=video_path,
                logger=logger,
                fps=fps,
                max_frames=max_frames,
                max_side=max_side,
            )
            images = b64_frames_to_pil(frames_b64)

            model_output = call_minicpm_o45_with_frames(
                logger=logger,
                model=model,
                images=images,
                prompt_text=prompt_text,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                max_images=resolved_max_images,
            )
        except Exception as e:
            logger.exception(f"[INFER_FATAL] video_id={video_id} err={type(e).__name__}: {e}")
            append_jsonl(raw_out_path, {
                "video_id": video_id,
                "error": "infer_failed",
                "video_path": str(video_path),
                "err_type": type(e).__name__,
                "err_msg": str(e),
            })
            continue

        append_jsonl(raw_out_path, {
            "video_id": video_id,
            "instruction": prompt_text,
            "model_output": model_output,
            "video_path": str(video_path),
            "infer_model": model_name,
            "input_mode": "frames",
            "frame_fps": fps,
            "frame_max_frames": max_frames,
            "frame_max_side": max_side,
            "frame_count": len(frames_b64),
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
        })

        if session is not None:
            try:
                session.evaluate_one(record, model_output)
            except Exception as e:
                logger.exception(f"[EVAL_FATAL] video_id={video_id} err={type(e).__name__}: {e}")

    if session is not None:
        logger.info(f"[DONE] raw_outputs={raw_out_path} eval_outputs={session.output_path} logs=run.log + evaluate.log")
    else:
        logger.info(f"[DONE] raw_outputs={raw_out_path} (RUN_EVAL=0 so no eval_outputs) logs=run.log")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MiniCPM-o frame inference on VCIF annotations.")
    parser.add_argument("--input-json", type=Path, default=Path("data/annotations/vcif_eval_base_306.json"))
    parser.add_argument("--video-dir", type=Path, default=Path("videos/eval"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/inference/minicpm_o"))
    parser.add_argument("--model-path", default=os.environ.get("MINICPM_O_MODEL_PATH", "models/MiniCPM-o-4_5"))
    parser.add_argument("--model-name", default="MiniCPM-o-4.5")
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--max-side", type=int, default=1080)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--run-eval", action="store_true", help="Also run the LLM judge through evaluation.evaluate.")
    args = parser.parse_args()
    os.environ["RUN_EVAL"] = "1" if args.run_eval else "0"
    run_inference_and_evaluate(
        input_path=args.input_json,
        video_dir=args.video_dir,
        out_dir=args.out_dir,
        model_name=args.model_name,
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        base_url=os.environ.get("OPENAI_BASE_URL", ""),
        api_model=args.model_path,
        fps=args.fps,
        max_frames=args.max_frames,
        max_side=args.max_side,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        max_images=args.max_images or None,
    )
