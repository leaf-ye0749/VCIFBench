import re 
import os
import argparse
import json
import base64
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List
import subprocess
import tempfile
import cv2
import torch
from PIL import Image
from io import BytesIO
import shutil

from transformers import AutoProcessor, AutoTokenizer
import numpy as np

def frames_b64_to_video_object(frames_b64: List[str]) -> "np.ndarray":
    """
    把 base64(JPEG) 帧列表 -> numpy video object: (T, H, W, 3) uint8 RGB
    供 {"type":"video","video": ...} 使用
    """
    if not frames_b64:
        raise RuntimeError("frames_b64 is empty, cannot build video object")

    pil_frames: List[Image.Image] = []
    for b64 in frames_b64:
        img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
        pil_frames.append(img)

    # 确保所有帧同尺寸（通常同一个视频抽帧本来就一致，这里做个保险）
    w0, h0 = pil_frames[0].size
    fixed = []
    for im in pil_frames:
        if im.size != (w0, h0):
            im = im.resize((w0, h0))
        fixed.append(np.array(im, dtype=np.uint8))  # (H,W,3) RGB uint8

    video = np.stack(fixed, axis=0)  # (T,H,W,3)
    return video

# GLM-4V 官方类（Transformers 文档里就是这个）
try:
    from transformers import Glm4vForConditionalGeneration
except Exception:
    Glm4vForConditionalGeneration = None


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

def build_video_index(video_dir: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for p in video_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            idx[p.stem] = p
    return idx


# ============================================================
# (保留) 你的抽帧工具：后续你要 fallback / debug 还用得上
# ============================================================
def video_to_frames_base64_fast(
    video_path: Path,
    logger: logging.Logger,
    fps: float = 0.5,
    max_frames: int = 120,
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
        return _ffmpeg_fallback()


def build_prompt_from_record(record: Dict[str, Any]) -> str:
    return record.get("normalized_instruction", record.get("instruction", "")) or ""


# ============================================================
# GLM-4.1V loader (multi-GPU via device_map="auto")
# ============================================================
def load_glm4v_local(model_path: str, logger: logging.Logger):
    n = torch.cuda.device_count()
    max_memory = {i: "44GiB" for i in range(n)}

    logger.info(f"[LOAD_MODEL] path={model_path}")
    logger.info(f"[LOAD_MODEL] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','(not set)')}")
    logger.info(f"[LOAD_MODEL] max_memory={max_memory}")

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)

    if Glm4vForConditionalGeneration is None:
        raise RuntimeError(
            "当前 transformers 版本里找不到 Glm4vForConditionalGeneration。"
            "请升级 transformers 到支持 GLM4V 的版本后再试。"
        )

    model = Glm4vForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="auto",
        max_memory=max_memory,
    )
    model.eval()
    return model, tokenizer, processor


# ============================================================
# GLM-4.1V inference with VIDEO input
# - fps=0.5：通过设置 processor.video_processor.fps (如果存在)
# - max_frames：尽量同步到 processor.video_processor 的相关属性（若存在）
# ============================================================
@torch.inference_mode()
def call_glm4v_with_video(
    logger: logging.Logger,
    model,
    processor,
    video_path: Path,
    prompt_text: str,
    fps: float = 0.5,
    max_frames: int = 120,
    max_new_tokens: int = 8000,
    temperature: float = 0.1,
    top_p: float = 0.9,
) -> str:
    video_path = Path(video_path)
    logger.info(f"[GLM_VIDEO] path={video_path} fps={fps} max_frames={max_frames}")
    force_manual_frames = os.environ.get("GLM_FORCE_MANUAL_FRAMES", "1").strip() not in ("0", "false", "False", "no", "NO")

    def _generate_from_messages(messages):
        # 走 tokenize=True 的路径：直接得到可喂给 model.generate 的张量字典
        # 重要：如果你已经自己抽帧了，就不要再让 processor 二次采样
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            do_sample_frames=False,   # <- 关键：避免内部再采样导致 0 帧
        )

        for k, v in list(inputs.items()):
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(model.device, non_blocking=True)

        do_sample = temperature > 1e-6
        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        logger.info(f"[INFER] dev={model.device} gen={gen_kwargs}")
        generated_ids = model.generate(**inputs, **gen_kwargs)

        in_len = inputs["input_ids"].shape[1]
        out = processor.batch_decode(generated_ids[:, in_len:], skip_special_tokens=True)[0]
        return out.strip()

    # ----------------------------
    # A) 先尝试：让 HF 自己解码本地视频（最快）
    # ----------------------------
    if not force_manual_frames:
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        # 对“本地路径”，HF 文档推荐用 "path"（而不是 url）
                        # url 多用于 http(s) 链接
                        {"type": "video", "path": str(video_path)},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            return _generate_from_messages(messages)

        except IndexError as e:
            # 这就是你现在遇到的：内部解码/采样返回空帧，convert_pil_frames_to_video 访问 videos[0] 直接炸
            logger.warning(f"[GLM_VIDEO_WARN] HF decode produced empty frames (IndexError). fallback to manual frames. err={e}")

        except Exception as e:
            # 其他解码错误也统一 fallback
            logger.warning(f"[GLM_VIDEO_WARN] HF decode failed, fallback to manual frames. err={type(e).__name__}: {e}")
    else:
        logger.info("[GLM_VIDEO] force_manual_frames=1; using explicit 0.5fps/1080px frame extraction")

    # ----------------------------
    # B) fallback：用你自己的 OpenCV/ffmpeg 抽帧（fps=0.5），再传“已解码 video object”
    # ----------------------------
    frames_b64 = video_to_frames_base64_fast(
        video_path=video_path,
        logger=logger,
        fps=fps,
        max_frames=max_frames,
        max_side=1080,
    )
    if not frames_b64:
        raise RuntimeError(f"manual frame extraction returned empty for {video_path}")

    video_object = frames_b64_to_video_object(frames_b64)  # (T,H,W,3) uint8 RGB
    logger.info(f"[GLM_VIDEO_FALLBACK] built video_object shape={tuple(video_object.shape)} dtype={video_object.dtype}")

    # The processor accepts predecoded video data directly.
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_object},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    return _generate_from_messages(messages)



# ============================================================
# Main run: model -> evaluate -> write outputs
# Interface kept the same.
# - api_key/base_url are ignored (kept for signature compatibility)
# - api_model is used as local model path
# ============================================================
def run_inference_and_evaluate(
    input_path: Path,
    video_dir: Path,
    out_dir: Path,
    model_name: str,
    api_key: str,     # kept, unused
    base_url: str,    # kept, unused
    api_model: str,   # local model path
    fps: float = 0.5,
    max_frames: int = 120,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "run.log", name="runner")
    RUN_EVAL = os.environ.get("RUN_EVAL", "0").strip() not in ("0", "false", "False", "no", "NO")
    logger.info(f"[MODE] RUN_EVAL={RUN_EVAL}")
    logger.info(f"[INIT] input={input_path} video_dir={video_dir} out_dir={out_dir}")
    logger.info(f"[INIT] model_name={model_name} local_model_path(api_model)={api_model} fps={fps} max_frames={max_frames}")

    logger.info("[INDEX] building video index...")
    vid_index = build_video_index(video_dir)
    logger.info(f"[INDEX] indexed_videos={len(vid_index)}")

    # Load local GLM4V model (multi-GPU)
    model, tokenizer, processor = load_glm4v_local(api_model, logger=logger)

    # Judge config (unchanged usage)
    session = None
    if RUN_EVAL:
        from evaluation.evaluate import EvaluationSession, EvalConfig
        JUDGE_MODEL = os.environ.get("VCIF_JUDGE_MODEL", "gpt-5")
        cfg = EvalConfig(
            base_url=os.environ.get("OPENAI_BASE_URL", "") or base_url,
            api_key=os.environ.get("OPENAI_API_KEY", "") or api_key,
            llm_model=JUDGE_MODEL,
        )
        session = EvaluationSession(
            model_name=model_name,
            out_dir=out_dir,
            cfg=cfg,
            infer_model=model_name,
            judge_model=JUDGE_MODEL,
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_out_path = out_dir / f"{model_name}_raw_outputs_{ts}.jsonl"

    data = read_json_or_jsonl(input_path)
    if isinstance(data, dict):
        records = data["records"] if "records" in data and isinstance(data["records"], list) else [data]
    else:
        records = data if isinstance(data, list) else []

    logger.info(f"[LOAD] records={len(records)} from {input_path}")
    THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", flags=re.DOTALL | re.IGNORECASE)

    def strip_think(text: str) -> str:
        if not text:
            return ""
        return THINK_RE.sub("", text).strip()

    for i, record in enumerate(records, 1):
        if not isinstance(record, dict):
            logger.warning(f"[SKIP] idx={i} not_a_dict")
            continue

        video_id = str(record.get("video_id", "")).strip()
        if not video_id:
            logger.warning(f"[SKIP] idx={i} missing_video_id")
            continue

        logger.info(f"[ITEM] {i}/{len(records)} video_id={video_id}")

        video_path = vid_index.get(video_id)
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
            model_output = call_glm4v_with_video(
                logger=logger,
                model=model,
                processor=processor,
                video_path=video_path,
                prompt_text=prompt_text,
                fps=fps,
                max_frames=max_frames,
                max_new_tokens=8000,
                temperature=0.1,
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

        clean_output = strip_think(model_output) 
        append_jsonl(raw_out_path, {
            "video_id": video_id,
            "instruction": prompt_text,
            "model_output": clean_output,          
            "video_path": str(video_path),
        })


        if session is not None:
            try:
                session.evaluate_one(record, clean_output)
            except Exception as e:
                logger.exception(f"[EVAL_FATAL] video_id={video_id} err={type(e).__name__}: {e}")

    if session is not None:
        logger.info(f"[DONE] raw_outputs={raw_out_path} eval_outputs={session.output_path} logs=run.log + evaluate.log")
    else:
        logger.info(f"[DONE] raw_outputs={raw_out_path} (RUN_EVAL=0 so no eval_outputs) logs=run.log")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run GLM-4.1V frame/video inference on VCIF annotations.")
    parser.add_argument("--input-json", type=Path, default=Path("data/annotations/vcif_eval_base_306.json"))
    parser.add_argument("--video-dir", type=Path, default=Path("videos/eval"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/inference/glm4v"))
    parser.add_argument("--model-path", default=os.environ.get("GLM4V_MODEL_PATH", "models/GLM-4.1V-9B-Thinking"))
    parser.add_argument("--model-name", default="GLM-4.1V-9B-Thinking")
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=120)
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
    )
