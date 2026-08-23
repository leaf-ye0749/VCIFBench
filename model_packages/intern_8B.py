import os
import argparse
import json
import base64
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List
import shutil
import subprocess
import tempfile

import cv2
import torch
from PIL import Image
from io import BytesIO
from transformers import AutoModel, AutoTokenizer, AutoProcessor

try:
    from transformers import AutoModelForImageTextToText
except Exception:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForVision2Seq
except Exception:
    AutoModelForVision2Seq = None


# =========================
# Logging
# =========================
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


# =========================
# IO helpers
# =========================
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


# =========================
# Video index
# =========================
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv"}

def build_video_index(video_dir: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for p in video_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            idx[p.stem] = p
    return idx


# =========================
# Frame extraction: cv2 + ffmpeg fallback
# =========================
def video_to_frames_base64_fast(
    video_path: Path,
    logger: logging.Logger,
    fps: float = 0.5,
    max_frames: int = 60,     # 8B 建议默认少一点
    max_side: int = 1080,
) -> List[str]:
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
            logger.info("[FFMPEG] fallback_extract ...")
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
        logger.warning(f"[FRAME_WARN] cv2 failed -> ffmpeg fallback. err={type(e).__name__}: {e}")
        return _ffmpeg_fallback()


# =========================
# Prompt
# =========================
def build_prompt_from_record(record: Dict[str, Any]) -> str:
    return record.get("normalized_instruction", record.get("instruction", "")) or ""


# =========================
# Load InternVL2.5/3.5-8B
# =========================
def patch_internvl_tokenizer_attrs() -> None:
    """Patch tokenizer attrs expected by transformers' InternVLProcessor.

    The local InternVL3.5-8B tokenizer files contain the relevant special
    tokens, but transformers 4.57.3 does not expose the convenience attributes
    that InternVLProcessor accesses during construction.
    """
    try:
        from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
    except Exception:
        Qwen2Tokenizer = None
    try:
        from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast
    except Exception:
        Qwen2TokenizerFast = None

    def add_attrs(cls):
        if cls is None:
            return
        cls.start_image_token = property(lambda self: "<img>")
        cls.end_image_token = property(lambda self: "</img>")
        cls.context_image_token = property(lambda self: "<IMG_CONTEXT>")
        cls.video_token = property(lambda self: "<|video_pad|>")
        cls.start_image_token_id = property(lambda self: self.convert_tokens_to_ids("<img>"))
        cls.end_image_token_id = property(lambda self: self.convert_tokens_to_ids("</img>"))
        cls.context_image_token_id = property(lambda self: self.convert_tokens_to_ids("<IMG_CONTEXT>"))
        cls.video_token_id = property(lambda self: self.convert_tokens_to_ids("<|video_pad|>"))

    add_attrs(Qwen2Tokenizer)
    add_attrs(Qwen2TokenizerFast)


def load_internvl25_8b(model_path: str, logger: logging.Logger):
    logger.info(f"[LOAD_MODEL] InternVL2.5/3.5-8B path={model_path}")
    logger.info(f"[LOAD_MODEL] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','(not set)')}")

    patch_internvl_tokenizer_attrs()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)

    logger.info("[LOAD_MODEL] using AutoModel with trust_remote_code")
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="auto",  # 8B 单卡基本就够；auto 也能在多卡时自动切
    )
    model.eval()
    if hasattr(model, "img_context_token_id"):
        model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        logger.info(f"[LOAD_MODEL] img_context_token_id={model.img_context_token_id}")
    device_map = getattr(model, "hf_device_map", None)
    if device_map:
        counts: Dict[str, int] = {}
        for dev in device_map.values():
            counts[str(dev)] = counts.get(str(dev), 0) + 1
        logger.info(f"[LOAD_MODEL] hf_device_map_counts={counts}")
    return model, tokenizer, processor


# =========================
# InternVL inference
# =========================
@torch.inference_mode()
def call_internvl25_with_frames(
    logger: logging.Logger,
    model,
    tokenizer,
    processor,
    frames_b64: List[str],
    prompt_text: str,
    max_new_tokens: int = 4096,
    temperature: float = 0.1,
    max_images: int = 60,
) -> str:
    # b64 -> PIL
    images: List[Image.Image] = []
    for b64 in frames_b64:
        img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
        images.append(img)

    # 下采样到 max_images
    if len(images) > max_images:
        stride = max(1, len(images) // max_images)
        images = images[::stride][:max_images]

    # 找 image placeholder token（不同版本可能不同）
    def _find_image_token():
        for cand in [
            getattr(processor, "image_token", None),
            getattr(processor, "image_placeholder", None),
            getattr(processor, "image_tag", None),
            getattr(getattr(processor, "tokenizer", None), "image_token", None),
            getattr(getattr(processor, "tokenizer", None), "image_placeholder", None),
            getattr(getattr(processor, "tokenizer", None), "image_tag", None),
            getattr(tokenizer, "image_token", None),
            getattr(tokenizer, "image_placeholder", None),
            getattr(tokenizer, "image_tag", None),
        ]:
            if isinstance(cand, str) and cand.strip():
                return cand.strip()

        tok = getattr(processor, "tokenizer", None) or tokenizer
        for attr in ["additional_special_tokens", "all_special_tokens"]:
            lst = getattr(tok, attr, None)
            if isinstance(lst, (list, tuple)):
                for t in lst:
                    if isinstance(t, str) and ("image" in t.lower() or "img" in t.lower()):
                        return t
        return None

    img_tok = _find_image_token()
    if img_tok is None:
        raise RuntimeError("找不到 image placeholder token。请打印 tokenizer.all_special_tokens 查看。")

    # 纯占位符 + prompt（保持原始输入路线）
    prefix = (img_tok + "\n") * len(images)
    question = prefix + prompt_text

    logger.info(f"[DEBUG] n_images={len(images)} placeholders={question.count(img_tok)} img_tok={repr(img_tok)}")

    do_sample = temperature > 1e-6
    gen_kwargs = {"max_new_tokens": int(max_new_tokens), "do_sample": bool(do_sample)}
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)

    dev0 = next(model.parameters()).device
    inputs = processor(text=question, images=images, return_tensors="pt", padding=True)
    pv = inputs.get("pixel_values", None)
    if isinstance(pv, torch.Tensor):
        logger.info(f"[PIXEL_VALUES] shape={tuple(pv.shape)}")

    for k, v in list(inputs.items()):
        if isinstance(v, torch.Tensor):
            if k == "pixel_values":
                inputs[k] = v.to(dev0, dtype=torch.bfloat16, non_blocking=True)
            else:
                inputs[k] = v.to(dev0, non_blocking=True)

    logger.info(f"[INFER] images={len(images)} dev0={dev0} gen={gen_kwargs}")
    out_ids = model.generate(**inputs, **gen_kwargs)

    try:
        text = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
    except Exception:
        text = tokenizer.decode(out_ids[0], skip_special_tokens=True)

    return text.strip()


# =========================
# Main loop
# =========================
def run_inference(
    input_path: Path,
    video_dir: Path,
    out_dir: Path,
    local_model_path: str,
    fps: float = 0.5,
    max_frames: int = 60,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "run.log", name="runner")

    logger.info(f"[INIT] input={input_path} video_dir={video_dir} out_dir={out_dir}")
    logger.info(f"[INIT] model=InternVL2.5-8B local_model_path={local_model_path} fps={fps} max_frames={max_frames}")

    logger.info("[INDEX] building video index...")
    vid_index = build_video_index(video_dir)
    logger.info(f"[INDEX] indexed_videos={len(vid_index)}")

    model, tokenizer, processor = load_internvl25_8b(local_model_path, logger)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_out_path = out_dir / f"InternVL2_5-8B_raw_outputs_{ts}.jsonl"

    data = read_json_or_jsonl(input_path)
    if isinstance(data, dict):
        records = data.get("records", [data]) if isinstance(data.get("records", None), list) else [data]
    else:
        records = data if isinstance(data, list) else []

    logger.info(f"[LOAD] records={len(records)}")

    for i, record in enumerate(records, 1):
        if not isinstance(record, dict):
            logger.warning(f"[SKIP] idx={i} not_a_dict")
            continue

        video_id_raw = str(record.get("video_id", "")).strip()
        if not video_id_raw:
            logger.warning(f"[SKIP] idx={i} missing_video_id")
            continue

        # ✅ 关键修复：去掉 &list=...，否则索引不到文件名
        video_id = video_id_raw.strip()


        logger.info(f"[ITEM] {i}/{len(records)} video_id={video_id_raw} -> {video_id}")

        video_path = vid_index.get(video_id)
        if video_path is None:
            logger.error(f"[MISS_VIDEO] video_id={video_id} not_found_in={video_dir}")
            append_jsonl(raw_out_path, {"video_id": video_id_raw, "error": "video_not_found"})
            continue

        prompt_text = build_prompt_from_record(record)
        if not prompt_text:
            logger.error(f"[MISS_PROMPT] video_id={video_id} missing_instruction")
            append_jsonl(raw_out_path, {"video_id": video_id_raw, "error": "missing_instruction"})
            continue

        try:
            frames_b64 = video_to_frames_base64_fast(
                video_path=video_path,
                logger=logger,
                fps=fps,
                max_frames=max_frames,
                max_side=1080,
            )

            model_output = call_internvl25_with_frames(
                logger=logger,
                model=model,
                tokenizer=tokenizer,
                processor=processor,
                frames_b64=frames_b64,
                prompt_text=prompt_text,
                max_new_tokens=4096,
                temperature=0.1,
                max_images=60,
            )

        except Exception as e:
            logger.exception(f"[INFER_FATAL] video_id={video_id_raw} err={type(e).__name__}: {e}")
            append_jsonl(raw_out_path, {
                "video_id": video_id_raw,
                "error": "infer_failed",
                "video_path": str(video_path),
                "err_type": type(e).__name__,
                "err_msg": str(e),
            })
            continue

        append_jsonl(raw_out_path, {
            "video_id": video_id_raw,
            "instruction": prompt_text,
            "model_output": model_output,
            "video_path": str(video_path),
        })

    logger.info(f"[DONE] raw_outputs={raw_out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run InternVL 8B-style frame inference on VCIF annotations.")
    parser.add_argument("--input-json", type=Path, default=Path("data/annotations/vcif_eval_base_306.json"))
    parser.add_argument("--video-dir", type=Path, default=Path("videos/eval"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/inference/intern8b"))
    parser.add_argument("--model-path", default=os.environ.get("INTERNVL_8B_MODEL_PATH", "models/InternVL3_5-8B"))
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=60)
    args = parser.parse_args()
    run_inference(
        input_path=args.input_json,
        video_dir=args.video_dir,
        out_dir=args.out_dir,
        local_model_path=args.model_path,
        fps=args.fps,
        max_frames=args.max_frames,
    )
