# qwen3vl_local_video_runner.py
# -*- coding: utf-8 -*-
"""
cd <vcif_repo>
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=8
python -u model_packages/qwen_30B.py
"""
import argparse
import os
import json
import logging
import shutil
import subprocess
import tempfile
from logging.handlers import RotatingFileHandler
from pathlib import Path
from pathlib import PureWindowsPath
from datetime import datetime
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoProcessor


# ============================================================
# 0) Public defaults. Override paths through environment variables or wrappers.
# ============================================================


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _env_float_optional(name: str, default: Optional[float]) -> Optional[float]:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    if value == "" or value.lower() in {"none", "null"}:
        return None
    return float(value)


def _env_int_optional(name: str, default: Optional[int]) -> Optional[int]:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    if value == "" or value.lower() in {"none", "null"}:
        return None
    return int(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


# Repository root or working directory.
DATA_ROOT = _env_str("DATA_ROOT", ".")

# Video directory, searched recursively.
VIDEO_DIR = _env_str("VIDEO_DIR", "videos/eval")

# Annotation input, JSON or JSONL.
INPUT_JSON = _env_str("INPUT_JSON", "data/annotations/vcif_eval_base_306.json")

# Output directory.
OUT_DIR = _env_str("OUT_DIR", "outputs/inference/qwen30b")

# Local Qwen3-VL model directory or model id resolvable by transformers.
MODEL_PATH = _env_str("MODEL_PATH", os.environ.get("QWEN3VL_30B_MODEL_PATH", "models/Qwen3-VL-30B-A3B-Instruct"))

MODEL_NAME = _env_str("MODEL_NAME", "Qwen3-VL-30B-A3B-Instruct")
# Convert string paths once so downstream code can use Path methods.
DATA_ROOT = Path(DATA_ROOT)
VIDEO_DIR = Path(VIDEO_DIR)
INPUT_JSON = Path(INPUT_JSON)
OUT_DIR = Path(OUT_DIR)

# Video input parameters.
FPS: Optional[float] = _env_float_optional("FPS", 0.5)
NUM_FRAMES: Optional[int] = _env_int_optional("NUM_FRAMES", None)
MAX_FRAMES: Optional[int] = _env_int_optional("MAX_FRAMES", 120)
MAX_SIDE = int(_env_str("MAX_SIDE", "1080"))
PREPROCESS_VIDEO = _env_bool("PREPROCESS_VIDEO", True)
FFMPEG_BIN = _env_str("FFMPEG_BIN", "ffmpeg")
QWEN_TMP_DIR = _env_str("QWEN_TMP_DIR", "outputs/tmp/qwen_video_tmp")

# Generation parameters.
MAX_NEW_TOKENS = int(_env_str("MAX_NEW_TOKENS", "4096"))
TEMPERATURE = float(_env_str("TEMPERATURE", "0.1"))
TOP_P = float(_env_str("TOP_P", "0.9"))

# Attention backend: use "auto" unless your environment supports flash_attention_2.
ATTN_IMPL = _env_str("ATTN_IMPL", "auto")

# ============================================================
# 1) Logging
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
    fh = RotatingFileHandler(str(log_path), maxBytes=50 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ============================================================
# 2) IO helpers
# ============================================================

def read_json_or_jsonl(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        items = []
        for i, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Invalid JSONL at line {i}: {e}")
        return items
    return json.loads(text)

def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ============================================================
# 3) video_id normalization and indexing, including URL query suffix cleanup.
# ============================================================

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv"}

def normalize_video_id(s: str) -> str:
    s = (s or "").strip()
    # 去掉可能的扩展名
    if s.lower().endswith(tuple(VIDEO_EXTS)):
        s = Path(s).stem
    # 去掉 URL 参数
    s = s.split("?", 1)[0].split("#", 1)[0]
    return s

def candidate_video_keys(s: str) -> List[str]:
    s = normalize_video_id(s)
    keys = [s]
    # 兼容 &list=... / &feature=...
    if "&" in s:
        keys.append(s.split("&", 1)[0])
    # 去重保序
    out = []
    seen = set()
    for k in keys:
        if k and k not in seen:
            out.append(k)
            seen.add(k)
    return out


def candidate_video_keys_from_record(record: Dict[str, Any]) -> List[str]:
    keys: List[str] = []
    for field in ("video_id", "video_path"):
        value = str(record.get(field, "") or "").strip()
        if not value:
            continue
        if field == "video_path":
            value = PureWindowsPath(value).name
        keys.extend(candidate_video_keys(value))
    out: List[str] = []
    seen = set()
    for k in keys:
        if k and k not in seen:
            out.append(k)
            seen.add(k)
    return out


def resolve_video_path(record: Dict[str, Any], vid_index: Dict[str, Path]) -> Optional[Path]:
    keys = candidate_video_keys_from_record(record)
    for k in keys:
        p = vid_index.get(k)
        if p is not None:
            return p
    video_id = normalize_video_id(str(record.get("video_id", "")).strip())
    if not video_id:
        return None
    suffix_matches = [
        p for key, p in vid_index.items()
        if key == video_id or key.endswith("_" + video_id) or key.endswith("-" + video_id)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return None

def build_video_index(video_dir: Path, logger: logging.Logger) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    n_files = 0
    for p in video_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            n_files += 1
            for k in candidate_video_keys(p.stem):
                # 若 key 冲突，保留第一个（通常说明数据里有重复 id）
                if k in idx and idx[k] != p:
                    logger.warning(f"[VID_INDEX_DUP] key={k} keep={idx[k].name} drop={p.name}")
                    continue
                idx[k] = p
    logger.info(f"[INDEX] scanned_video_files={n_files} indexed_keys={len(idx)}")
    return idx


# ============================================================
# 4) prompt
# ============================================================

def build_prompt_from_record(record: Dict[str, Any]) -> str:
    return record.get("normalized_instruction", record.get("instruction", "")) or ""


# ============================================================
# 5) load Qwen3-VL local
# ============================================================

def load_qwen3vl_local(model_path: str, logger: logging.Logger, attn_impl: str = "auto"):
    logger.info(f"[LOAD_MODEL] path={model_path}")
    logger.info(f"[LOAD_MODEL] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','(not set)')}")
    logger.info(f"[LOAD_MODEL] torch={torch.__version__} cuda={torch.version.cuda}")

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # 这里用 Qwen3VLMoeForConditionalGeneration（新 transformers 才有）
    try:
        from transformers import Qwen3VLMoeForConditionalGeneration
    except Exception as e:
        raise RuntimeError(
            "找不到 Qwen3VLMoeForConditionalGeneration。\n"
            "这通常是 transformers 版本过旧导致的。\n"
            f"原始错误: {type(e).__name__}: {e}"
        )

    kwargs = dict(
        device_map="auto",
        trust_remote_code=True,
        dtype="auto",
    )
    if attn_impl == "flash_attention_2":
        kwargs.update(dict(attn_implementation="flash_attention_2", dtype=torch.bfloat16))

    model = Qwen3VLMoeForConditionalGeneration.from_pretrained(model_path, **kwargs)
    model.eval()
    logger.info("[LOAD_MODEL] done")
    return model, processor


# ============================================================
# 6) video preprocessing: enforce fps / spatial cap before Qwen
# ============================================================

def _resolve_ffmpeg_bin() -> str:
    found = shutil.which(FFMPEG_BIN)
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise FileNotFoundError(
            f"Cannot find ffmpeg binary '{FFMPEG_BIN}' and imageio_ffmpeg is unavailable: {e}"
        )


def preprocess_video_for_qwen(
    video_path: Path,
    tmp_dir: Path,
    logger: logging.Logger,
    fps: Optional[float],
    max_frames: Optional[int],
    max_side: int,
) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / f"{video_path.stem}_qwen_input.mp4"
    ffmpeg_bin = _resolve_ffmpeg_bin()

    vf_parts: List[str] = []
    if fps is not None:
        vf_parts.append(f"fps={float(fps)}")
    vf_parts.append(f"scale={int(max_side)}:{int(max_side)}:force_original_aspect_ratio=decrease:force_divisible_by=2")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-hwaccel",
        "none",
        "-i",
        str(video_path),
        "-vf",
        ",".join(vf_parts),
    ]
    if max_frames is not None and max_frames > 0:
        cmd += ["-frames:v", str(int(max_frames))]
    cmd += [
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]

    logger.info(
        f"[PREPROCESS] video={video_path.name} fps={fps} max_frames={max_frames} "
        f"max_side={max_side} ffmpeg={ffmpeg_bin} out={out_path.name}"
    )
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size <= 0:
        raise RuntimeError(f"ffmpeg preprocess failed rc={proc.returncode} stderr={proc.stderr[-2000:]}")
    return out_path


# ============================================================
# 7) inference: 直接喂 video file://
# ============================================================

@torch.inference_mode()
def call_qwen3vl_with_video(
    logger: logging.Logger,
    model,
    processor,
    video_path: Path,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    fps: Optional[float],
    num_frames: Optional[int],
    max_frames: Optional[int],
    max_side: int,
    preprocess_video: bool,
) -> str:
    tmp_root = Path(QWEN_TMP_DIR)
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen_video_", dir=str(tmp_root)) as tmp:
        input_video_path = video_path
        if preprocess_video:
            input_video_path = preprocess_video_for_qwen(
                video_path=video_path,
                tmp_dir=Path(tmp),
                logger=logger,
                fps=fps,
                max_frames=max_frames,
                max_side=max_side,
            )

        # 1) 强制把 Path 转成“普通字符串路径”
        video_str = str(input_video_path)

        # 2) 强校验：路径必须存在 + 必须是文件
        vp = Path(video_str)
        if not vp.exists() or not vp.is_file():
            raise FileNotFoundError(f"Video not found or not a file: {video_str}")

        # 3) 关键：messages 的视频字段必须是 *字符串*，不是 list/Path/其他对象
        #    注意：这里用 "video": video_str（不要 file://）
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_str},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        # 4) 再加一道“类型核验”，防止又被意外改坏
        v = messages[0]["content"][0]["video"]
        if not isinstance(v, str):
            raise TypeError(f"messages video must be str, got {type(v)}: {v!r}")
        if v.startswith("file://"):
            raise TypeError(f"Do NOT use file:// here. Use local path string. got: {v}")

        apply_kwargs = dict(
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        # ✅ fps / num_frames 二选一（别同时给）
        if num_frames is not None:
            apply_kwargs["num_frames"] = int(num_frames)
            apply_kwargs["fps"] = None
        elif fps is not None:
            apply_kwargs["fps"] = float(fps)

        # 5) 关键：先打印一行，确认传给 processor 的到底是什么
        logger.info(f"[VIDEO_INPUT] type={type(v).__name__} value={v}")

        inputs = processor.apply_chat_template(messages, **apply_kwargs)

        # 6) 把 tensor 放到模型起始设备
        dev0 = next(model.parameters()).device
        for k, vv in list(inputs.items()):
            if isinstance(vv, torch.Tensor):
                inputs[k] = vv.to(dev0, non_blocking=True)

        do_sample = temperature > 1e-6
        gen_kwargs = dict(max_new_tokens=int(max_new_tokens), do_sample=bool(do_sample))
        if do_sample:
            gen_kwargs.update(dict(temperature=float(temperature), top_p=float(top_p)))

        logger.info(
            f"[INFER] video={video_path.name} dev0={dev0} fps={fps} num_frames={num_frames} "
            f"max_frames={max_frames} max_side={max_side} preprocess={preprocess_video} gen={gen_kwargs}"
        )

        generated_ids = model.generate(**inputs, **gen_kwargs)

        in_ids = inputs["input_ids"]
        trimmed = [out_ids[len(in_id):] for in_id, out_ids in zip(in_ids, generated_ids)]
        text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return text.strip()


# ============================================================
# 7) main
# ============================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen3-VL-30B video inference for VCIFBench.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--video-dir", type=Path, default=VIDEO_DIR)
    parser.add_argument("--input-json", type=Path, default=INPUT_JSON)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--fps", type=float, default=FPS)
    parser.add_argument("--num-frames", type=int, default=NUM_FRAMES)
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    parser.add_argument("--max-side", type=int, default=MAX_SIDE)
    parser.add_argument("--preprocess-video", action=argparse.BooleanOptionalAction, default=PREPROCESS_VIDEO)
    parser.add_argument("--ffmpeg-bin", default=FFMPEG_BIN)
    parser.add_argument("--tmp-dir", default=QWEN_TMP_DIR)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=TOP_P)
    parser.add_argument("--attn-implementation", default=ATTN_IMPL)
    return parser.parse_args(argv)


def apply_cli_args(args: argparse.Namespace) -> None:
    global DATA_ROOT, VIDEO_DIR, INPUT_JSON, OUT_DIR, MODEL_PATH, MODEL_NAME
    global FPS, NUM_FRAMES, MAX_FRAMES, MAX_SIDE, PREPROCESS_VIDEO, FFMPEG_BIN
    global QWEN_TMP_DIR, MAX_NEW_TOKENS, TEMPERATURE, TOP_P, ATTN_IMPL
    DATA_ROOT = args.data_root
    VIDEO_DIR = args.video_dir
    INPUT_JSON = args.input_json
    OUT_DIR = args.out_dir
    MODEL_PATH = args.model_path
    MODEL_NAME = args.model_name
    FPS = args.fps
    NUM_FRAMES = args.num_frames
    MAX_FRAMES = args.max_frames
    MAX_SIDE = args.max_side
    PREPROCESS_VIDEO = args.preprocess_video
    FFMPEG_BIN = args.ffmpeg_bin
    QWEN_TMP_DIR = args.tmp_dir
    MAX_NEW_TOKENS = args.max_new_tokens
    TEMPERATURE = args.temperature
    TOP_P = args.top_p
    ATTN_IMPL = args.attn_implementation


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "run.log", name="runner")

    logger.info(f"[INIT] input={INPUT_JSON}")
    logger.info(f"[INIT] video_dir={VIDEO_DIR}")
    logger.info(f"[INIT] out_dir={OUT_DIR}")
    logger.info(f"[INIT] model_name={MODEL_NAME}")
    logger.info(f"[INIT] model_path={MODEL_PATH}")
    logger.info(
        f"[INIT] fps={FPS} num_frames={NUM_FRAMES} max_frames={MAX_FRAMES} max_side={MAX_SIDE} "
        f"preprocess_video={PREPROCESS_VIDEO} max_new_tokens={MAX_NEW_TOKENS} "
        f"temp={TEMPERATURE} top_p={TOP_P} attn={ATTN_IMPL}"
    )

    # 基础检查
    if not INPUT_JSON.exists():
        raise FileNotFoundError(f"INPUT_JSON not found: {INPUT_JSON}")
    if not VIDEO_DIR.exists():
        raise FileNotFoundError(f"VIDEO_DIR not found: {VIDEO_DIR}")
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"MODEL_PATH not found: {MODEL_PATH}")

    # 建视频索引（关键：多 key）
    logger.info("[INDEX] building video index...")
    vid_index = build_video_index(VIDEO_DIR, logger=logger)

    # 加载模型
    model, processor = load_qwen3vl_local(MODEL_PATH, logger=logger, attn_impl=ATTN_IMPL)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_out_path = OUT_DIR / f"{MODEL_NAME}_raw_outputs_{ts}.jsonl"

    data = read_json_or_jsonl(INPUT_JSON)
    if isinstance(data, dict):
        records = data.get("records", [])
        if not isinstance(records, list):
            records = [data]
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

        # ✅ 允许各种 video_id / video_path 写法
        video_path = resolve_video_path(record, vid_index)

        if video_path is None:
            logger.error(f"[MISS_VIDEO] idx={i} video_id={video_id_raw} not_found_in={VIDEO_DIR}")
            append_jsonl(raw_out_path, {"video_id": video_id_raw, "error": "video_not_found", "video_dir": str(VIDEO_DIR)})
            continue

        prompt_text = build_prompt_from_record(record)
        if not prompt_text:
            logger.error(f"[MISS_PROMPT] idx={i} video_id={video_id_raw} missing_instruction")
            append_jsonl(raw_out_path, {"video_id": video_id_raw, "error": "missing_instruction", "video_path": str(video_path)})
            continue

        logger.info(f"[ITEM] {i}/{len(records)} video_id={video_id_raw} video={video_path.name}")

        try:
            model_output = call_qwen3vl_with_video(
                logger=logger,
                model=model,
                processor=processor,
                video_path=video_path,
                prompt_text=prompt_text,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                fps=FPS,
                num_frames=NUM_FRAMES,
                max_frames=MAX_FRAMES,
                max_side=MAX_SIDE,
                preprocess_video=PREPROCESS_VIDEO,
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
    apply_cli_args(parse_args())
    main()
