# -*- coding: utf-8 -*-
"""
python -m evaluation.unified_reeval_jsonl

统一职责：
1) 遍历一个文件夹下所有 .jsonl
2) 若第一行是 {"_meta": ...}，原样保留
3) 为每条记录匹配 annotation：
   - 优先按 video_id + instruction 精确/规范化/模糊匹配
   - 匹配不上时可按全局顺序兜底
4) 若需要视频评测，则抽帧并传给 EvaluationSession.evaluate_one(...)
5) 不再在本脚本里做额外特殊覆盖逻辑
6) 输出到新 jsonl

"""

import os
import re
import json
import base64
import difflib
import hashlib
import logging
import shutil
import subprocess
import tempfile
import concurrent.futures as cf
import threading
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, List, Optional, Tuple, Set

from evaluation.evaluate import EvaluationSession, EvalConfig


# ============================================================
# 你只需要改这里
# ============================================================
INPUT_DIR = Path("outputs/inference")
ANNOTATION_JSON = Path("data/annotations/vcif_eval_base_306.json")
OUTPUT_DIR = Path("outputs/evaluation")

VIDEO_DIR = Path("videos/eval")
GLOB_PAT = "*.jsonl"

BASE_URL = os.environ.get("OPENAI_BASE_URL", "")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
JUDGE_MODEL = os.environ.get("VCIF_JUDGE_MODEL", "gpt-5")
JUDGE_TEMPERATURE = 0.0

USE_FFMPEG_FALLBACK = True
FFMPEG_BIN = "ffmpeg"
AV1_SOFT_DECODER = "libdav1d"

FRAME_FPS = 0.5
MAX_FRAMES = 120
MAX_SIDE = 1080

FUZZY_MATCH_THRESHOLD = 0.8
ALLOW_FALLBACK_TO_ORDER = False


def best_item_instruction_field(item: Dict[str, Any]) -> str:
    for k in ("instruction", "instruction_with_suffix"):
        v = item.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


# ============================================================
# Logger
# ============================================================
_LOGGER_SETUP_LOCK = threading.Lock()


def setup_logger(log_path: str, name: str = "unified_reeval") -> logging.Logger:
    resolved_log_path = str(Path(log_path).resolve())
    path_tag = hashlib.sha256(resolved_log_path.encode("utf-8")).hexdigest()[:12]
    with _LOGGER_SETUP_LOCK:
        logger = logging.getLogger(f"{name}.{path_tag}")
        if logger.handlers:
            return logger

        logger.setLevel(logging.INFO)
        logger.propagate = False

        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        fh = RotatingFileHandler(
            resolved_log_path, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        fh.setLevel(logging.INFO)

        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        ch.setLevel(logging.INFO)

        logger.addHandler(fh)
        logger.addHandler(ch)
        return logger


# ============================================================
# 可选：视频抽帧（需要 cv2）
# ============================================================
try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv"}


def _encode_image_bytes_to_b64(img_bytes: bytes) -> Optional[str]:
    if not img_bytes:
        return None
    return base64.b64encode(img_bytes).decode("utf-8")


# ============================================================
# IO
# ============================================================
def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl_lines(path: Path) -> List[Any]:
    items: List[Any] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                items.append(json.loads(s))
            except Exception as e:
                raise ValueError(f"Invalid JSONL: {path} line={i} err={e}")
    return items


def append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_annotation_records(annotation_path: Path) -> List[Dict[str, Any]]:
    data = read_json(annotation_path)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        if isinstance(data.get("records"), list):
            return [x for x in data["records"] if isinstance(x, dict)]
        return [data]
    return []


# ============================================================
# 基础工具
# ============================================================
def safe_lower(s: Any) -> str:
    return str(s or "").strip().lower()


def get_model_output(item: Dict[str, Any]) -> str:
    v = item.get("model_output")
    if isinstance(v, str):
        return v
    for k in ("output", "text", "response"):
        if isinstance(item.get(k), str):
            return item[k]
    return ""


THINK_BLOCK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", flags=re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    if not text:
        return ""
    return THINK_BLOCK_RE.sub("", str(text)).strip()


def truncate_keep_head_tail(
    s: str,
    max_chars: int = 12000,
    head_chars: int = 9000,
    tail_chars: int = 3000,
) -> Tuple[str, bool]:
    if s is None:
        return "", False
    s = s.strip()
    if len(s) <= max_chars:
        return s, False

    head_chars = max(0, min(head_chars, max_chars))
    tail_chars = max(0, min(tail_chars, max_chars - head_chars))

    head = s[:head_chars]
    tail = s[-tail_chars:] if tail_chars > 0 else ""
    clipped = head + "\n\n[...TRUNCATED...]\n\n" + tail
    return clipped, True


def infer_model_from_filename(stem: str) -> str:
    m = re.search(r"(?:^|__)infer=([^_]+?)(?:__|$)", stem)
    if m:
        return m.group(1).strip() or stem

    m = re.search(r"^(.+?)_raw_outputs(?:_|$)", stem)
    if m:
        return m.group(1).strip() or stem

    return stem


def normalize_text(s: str) -> str:
    s = str(s or "").strip().lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_sentences(s: str) -> List[str]:
    s = str(s or "").strip()
    if not s:
        return []
    parts = re.split(r"[。！？!?;\n]+|(?<=[.])\s+", s)
    out = []
    for p in parts:
        n = normalize_text(p)
        if n:
            out.append(n)
    return out


def sequence_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def jaccard_tokens(a: str, b: str) -> float:
    sa = set(normalize_text(a).split())
    sb = set(normalize_text(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def sentence_overlap_score(a: str, b: str) -> float:
    sents_a = split_sentences(a)
    sents_b = split_sentences(b)
    if not sents_a or not sents_b:
        return 0.0

    matched = 0
    for sa in sents_a:
        best = 0.0
        for sb in sents_b:
            best = max(best, sequence_ratio(sa, sb))
        if best >= 0.82:
            matched += 1

    return matched / max(1, max(len(sents_a), len(sents_b)))


def best_instruction_field(rec: Dict[str, Any]) -> str:
    for k in ("normalized_instruction", "instruction"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


# ============================================================
# Annotation 索引与匹配
# ============================================================
def build_annotation_index(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    by_vid: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        vid = str(r.get("video_id", "")).strip()
        if not vid:
            continue
        by_vid.setdefault(vid, []).append(r)
    return by_vid


def _match_score(item_instruction: str, rec_instruction: str) -> Tuple[float, str]:
    raw_a = (item_instruction or "").strip()
    raw_b = (rec_instruction or "").strip()
    if not raw_a or not raw_b:
        return 0.0, "empty"

    if raw_a == raw_b:
        return 1.0, "exact_raw"

    na = normalize_text(raw_a)
    nb = normalize_text(raw_b)

    if na and nb and na == nb:
        return 0.98, "exact_normalized"

    if na and nb:
        if na in nb or nb in na:
            short_len = max(1, min(len(na), len(nb)))
            ratio = short_len / max(len(na), len(nb))
            return 0.85 + 0.10 * ratio, "containment"

    sent_score = sentence_overlap_score(raw_a, raw_b)
    seq_score = sequence_ratio(na, nb)
    jac_score = jaccard_tokens(raw_a, raw_b)

    score = 0.50 * sent_score + 0.35 * seq_score + 0.15 * jac_score
    return score, "fuzzy"


def match_record_for_item(
    item: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    threshold: float = FUZZY_MATCH_THRESHOLD,
) -> Tuple[Optional[Dict[str, Any]], str, float]:
    if not candidates:
        return None, "no_candidate_by_video_id", 0.0

    item_instruction = best_item_instruction_field(item)
    if not item_instruction:
        if len(candidates) == 1:
            return candidates[0], "only_candidate_no_instruction", 0.51
        return None, "missing_instruction_and_suffix", 0.0

    for rec in candidates:
        rec_inst = best_instruction_field(rec)
        score, reason = _match_score(item_instruction, rec_inst)
        if reason in {"exact_raw", "exact_normalized"}:
            return rec, reason, score

    best_rec = None
    best_reason = "fuzzy"
    best_score = -1.0

    for rec in candidates:
        rec_inst = best_instruction_field(rec)
        score, reason = _match_score(item_instruction, rec_inst)
        if score > best_score:
            best_score = score
            best_rec = rec
            best_reason = reason

    if best_rec is not None and best_score >= threshold:
        return best_rec, best_reason, best_score

    return None, "below_threshold", best_score


class RecordResolver:
    def __init__(self, records: List[Dict[str, Any]], threshold: float = FUZZY_MATCH_THRESHOLD):
        self.records = records
        self.by_vid = build_annotation_index(records)
        self.threshold = threshold
        self.used: Set[int] = set()
        self.order_ptr = 0
        self._lock = threading.Lock()

    def _unused_candidates_by_vid(self, video_id: str) -> List[Dict[str, Any]]:
        all_cands = self.by_vid.get(video_id, [])
        return [r for r in all_cands if id(r) not in self.used]

    def _next_unused_by_order(self) -> Optional[Dict[str, Any]]:
        while self.order_ptr < len(self.records):
            r = self.records[self.order_ptr]
            self.order_ptr += 1
            if id(r) not in self.used:
                return r
        return None

    def reserve(self, rec: Dict[str, Any]) -> None:
        self.used.add(id(rec))

    def choose(
        self,
        item: Dict[str, Any],
        logger: logging.Logger,
    ) -> Tuple[Optional[Dict[str, Any]], str, float]:
        # Candidate selection and reservation must be atomic because choose()
        # is called concurrently by the worker pool.
        with self._lock:
            vid = str(item.get("video_id", "")).strip()
            last_fail_score = 0.0
            last_fail_reason = "no_record_resolved"

            if vid:
                cands = self._unused_candidates_by_vid(vid)
                rec, reason, score = match_record_for_item(item, cands, self.threshold)
                if rec is not None:
                    self.reserve(rec)
                    return rec, reason, score

                last_fail_score = score
                last_fail_reason = reason

                if cands:
                    logger.warning(
                        f"[MATCH_FAIL_BY_VID] video_id={vid} reason={reason} score={score:.4f}"
                    )

            if ALLOW_FALLBACK_TO_ORDER:
                rec = self._next_unused_by_order()
                if rec is not None:
                    self.reserve(rec)
                    return rec, f"fallback_order_from_{last_fail_reason}", last_fail_score

            return None, "no_record_resolved", last_fail_score


# ============================================================
# Video lookup + frame extraction
# ============================================================
def _normalize_video_id(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    low = s.lower()
    for ext in VIDEO_EXTS:
        if low.endswith(ext):
            s = s[: -len(ext)]
            break
    s = s.split("?", 1)[0].split("#", 1)[0]
    return s.strip()


def _video_lookup_keys_from_stem(stem: str) -> List[str]:
    s = str(stem or "").strip()
    if not s:
        return []

    keys = [s]
    s2 = re.sub(r"_(?:\d{3,4}p)$", "", s, flags=re.IGNORECASE)
    if s2 and s2 != s:
        keys.append(s2)

    out = []
    seen = set()
    for k in keys:
        if k not in seen:
            out.append(k)
            seen.add(k)
    return out


def build_video_index(video_dir: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for p in video_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            for k in _video_lookup_keys_from_stem(p.stem):
                idx.setdefault(k, p)
    return idx


def _build_ffmpeg_scale_filter(max_side: int) -> str:
    return f"scale={max_side}:{max_side}:force_original_aspect_ratio=decrease"


def _resolve_ffmpeg_bin(ffmpeg_bin: str) -> str:
    found = shutil.which(ffmpeg_bin)
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise FileNotFoundError(
            f"Cannot find ffmpeg binary '{ffmpeg_bin}' and imageio_ffmpeg is unavailable: {e}"
        )


def video_to_frames_base64_ffmpeg(
    video_path: Path,
    fps: float = 0.5,
    max_frames: int = 120,
    max_side: int = 1080,
    ffmpeg_bin: str = "ffmpeg",
    av1_soft_decoder: Optional[str] = "libdav1d",
) -> List[str]:
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if max_frames <= 0:
        raise ValueError(f"max_frames must be > 0, got {max_frames}")

    suffix = video_path.suffix.lower()
    is_probably_av1 = suffix in {".mp4", ".mkv", ".webm"}

    vf = f"fps={fps},{_build_ffmpeg_scale_filter(max_side)}"
    ffmpeg_bin = _resolve_ffmpeg_bin(ffmpeg_bin)

    with tempfile.TemporaryDirectory(prefix="ffmpeg_frames_") as tmpdir:
        out_pat = str(Path(tmpdir) / "frame_%06d.jpg")

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel", "error",
            "-hwaccel", "none",
        ]

        if is_probably_av1 and av1_soft_decoder:
            cmd += ["-c:v", av1_soft_decoder]

        cmd += [
            "-i", str(video_path),
            "-vf", vf,
            "-frames:v", str(max_frames),
            "-q:v", "3",
            out_pat,
        ]

        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"ffmpeg frame extraction failed: {err[:500]}")

        frame_files = sorted(Path(tmpdir).glob("frame_*.jpg"))
        if not frame_files:
            raise RuntimeError("ffmpeg produced no frames")

        frames_b64: List[str] = []
        for fp in frame_files:
            try:
                img_bytes = fp.read_bytes()
                b64 = _encode_image_bytes_to_b64(img_bytes)
                if b64:
                    frames_b64.append(b64)
            except Exception:
                continue

        if not frames_b64:
            raise RuntimeError("ffmpeg frames exist but encoding returned empty")

        return frames_b64


def video_to_frames_base64_fast(
    video_path: Path,
    fps: float = 0.5,
    max_frames: int = 120,
    max_side: int = 1080,
) -> List[str]:
    if not _HAS_CV2:
        raise RuntimeError("cv2 is not installed. Install opencv-python to enable frame extraction.")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    step_ms = 1000.0 / fps
    next_target_ms = 0.0
    frames_b64: List[str] = []

    ok, first = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Failed to read the first frame")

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
        if not ok:
            break

        cur_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if cur_ms + 1e-6 < next_target_ms:
            continue

        b = encode_frame(frame)
        if b is not None:
            frames_b64.append(b)

        while next_target_ms <= cur_ms:
            next_target_ms += step_ms

    cap.release()

    if not frames_b64:
        raise RuntimeError("Frame extraction returned empty frames=[]")
    return frames_b64


def video_to_frames_base64_with_fallback(
    video_path: Path,
    fps: float = 0.5,
    max_frames: int = 120,
    max_side: int = 1080,
    logger: Optional[logging.Logger] = None,
) -> List[str]:
    first_err: Optional[Exception] = None

    try:
        frames = video_to_frames_base64_fast(
            video_path=video_path,
            fps=fps,
            max_frames=max_frames,
            max_side=max_side,
        )
        if logger:
            logger.info(
                f"[FRAME_EXTRACT_OK] backend=cv2 video={video_path.name} frames={len(frames)}"
            )
        return frames
    except Exception as e:
        first_err = e
        if logger:
            logger.warning(
                f"[FRAME_EXTRACT_FAIL] backend=cv2 video={video_path.name} "
                f"err={type(e).__name__}: {e}"
            )

    if USE_FFMPEG_FALLBACK:
        try:
            frames = video_to_frames_base64_ffmpeg(
                video_path=video_path,
                fps=fps,
                max_frames=max_frames,
                max_side=max_side,
                ffmpeg_bin=FFMPEG_BIN,
                av1_soft_decoder=AV1_SOFT_DECODER,
            )
            if logger:
                logger.info(
                    f"[FRAME_EXTRACT_OK] backend=ffmpeg video={video_path.name} frames={len(frames)}"
                )
            return frames
        except Exception as e2:
            if logger:
                logger.warning(
                    f"[FRAME_EXTRACT_FAIL] backend=ffmpeg video={video_path.name} "
                    f"err={type(e2).__name__}: {e2}"
                )
            raise RuntimeError(
                f"all frame extraction backends failed | "
                f"cv2={type(first_err).__name__ if first_err else 'None'}: {first_err} | "
                f"ffmpeg={type(e2).__name__}: {e2}"
            )

    raise RuntimeError(
        f"cv2 frame extraction failed and ffmpeg fallback disabled: "
        f"{type(first_err).__name__ if first_err else 'None'}: {first_err}"
    )


# ============================================================
# 主流程：评测单个 jsonl
# ============================================================
def eval_one_jsonl(
    *,
    input_jsonl: Path,
    resolver: RecordResolver,
    out_dir: Path,
    judge_base_url: str,
    judge_api_key: str,
    judge_model: str,
    judge_temperature: float,
    video_dir: Optional[Path],
    fps: float,
    max_frames: int,
    max_side: int,
    workers: int,
    overwrite: bool,
    logger: logging.Logger,
) -> Path:
    lines = read_jsonl_lines(input_jsonl)

    meta_line: Optional[Dict[str, Any]] = None
    start_idx = 0
    if lines and isinstance(lines[0], dict) and "_meta" in lines[0]:
        meta_line = lines[0]
        start_idx = 1

    infer_model = infer_model_from_filename(input_jsonl.stem)

    out_path = out_dir / f"{input_jsonl.stem}__reeval.jsonl"
    if out_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {out_path}. Pass --overwrite to replace it."
            )
        out_path.unlink()

    if meta_line is not None:
        append_jsonl(out_path, meta_line)

    session_dir = out_dir / "_session_logs" / input_jsonl.stem
    session_dir.mkdir(parents=True, exist_ok=True)

    cfg = EvalConfig(
        base_url=judge_base_url,
        api_key=judge_api_key,
        llm_model=judge_model,
        temperature=judge_temperature,
    )
    session = EvaluationSession(
        model_name=infer_model,
        out_dir=session_dir,
        cfg=cfg,
        infer_model=infer_model,
        judge_model=judge_model,
    )

    vid_index: Optional[Dict[str, Path]] = None
    if video_dir is not None and video_dir.exists():
        vid_index = build_video_index(video_dir)
        logger.info(f"[VIDEO_INDEX] file={input_jsonl.name} dir={video_dir} indexed={len(vid_index)} has_cv2={_HAS_CV2}")
    else:
        if video_dir is not None:
            logger.warning(f"[VIDEO_DIR_MISS] video_dir={video_dir} not_found_or_not_exists")
        logger.info("[VIDEO_INDEX] disabled (no valid video_dir)")

    def process_one(i: int, item: Any) -> Any:
        if not isinstance(item, dict):
            return item

        model_output_raw = strip_think_blocks(get_model_output(item))
        model_output, was_truncated = truncate_keep_head_tail(
            model_output_raw,
            max_chars=12000,
            head_chars=9000,
            tail_chars=3000,
        )

        if not model_output:
            return {
                "error": "empty_model_output",
                "src_file": str(input_jsonl),
                "src_index": i,
                "infer_model": infer_model,
                "judge_model": judge_model,
                "video_id": str(item.get("video_id", "")).strip(),
            }

        ann_record, match_reason, match_score = resolver.choose(item, logger)

        if ann_record is None:
            return {
                "error": "no_matching_record",
                "src_file": str(input_jsonl),
                "src_index": i,
                "infer_model": infer_model,
                "judge_model": judge_model,
                "video_id": str(item.get("video_id", "")).strip(),
            }

        line_vid = str(item.get("video_id", "")).strip()
        rec_vid = str(ann_record.get("video_id", "")).strip()
        if line_vid and rec_vid and line_vid != rec_vid:
            logger.warning(
                f"[ALIGN_MISMATCH] file={input_jsonl.name} src_index={i} line_vid={line_vid} rec_vid={rec_vid}"
            )

        video_path: Optional[Path] = None
        frames_b64: Optional[List[str]] = None
        frame_err: Optional[str] = None

        try:
            if vid_index is not None:
                vid_norm = _normalize_video_id(line_vid or rec_vid)
                if vid_norm and vid_norm in vid_index:
                    video_path = vid_index[vid_norm]

                if video_path is not None:
                    frames_b64 = video_to_frames_base64_with_fallback(
                        video_path=video_path,
                        fps=fps,
                        max_frames=max_frames,
                        max_side=max_side,
                        logger=logger,
                    )
        except Exception as e:
            frame_err = f"{type(e).__name__}: {e}"
            frames_b64 = None

        try:
            final_out = session.evaluate_one(
                ann_record,
                model_output,
                video_path=video_path,
                frames_b64=frames_b64,
            )
        except Exception as e:
            return {
                "error": "evaluate_one_failed",
                "src_file": str(input_jsonl),
                "src_index": i,
                "infer_model": infer_model,
                "judge_model": judge_model,
                "video_id": rec_vid or line_vid,
                "err_type": type(e).__name__,
                "err_msg": str(e),
                "video_path": str(video_path) if video_path else None,
                "frame_error": frame_err,
                "_match_meta": {
                    "matched_by": match_reason,
                    "match_score": round(match_score, 6),
                    "annotation_video_id": rec_vid,
                },
            }

        if was_truncated:
            final_out["warn_model_output_truncated"] = True
            final_out["model_output_truncated_chars"] = len(model_output_raw)
        if frame_err:
            final_out["warn_frame_error"] = frame_err
        if video_path is None and vid_index is not None:
            final_out["warn_video_missing"] = True

        final_out["video_id"] = line_vid or rec_vid
        final_out["instruction"] = (
            str(item.get("instruction", "")).strip()
            or best_instruction_field(ann_record)
        )
        final_out["instruction_with_suffix"] = str(item.get("instruction_with_suffix", "")).strip()
        final_out["model_output"] = model_output_raw
        final_out["video_path"] = str(video_path) if video_path else item.get("video_path")

        final_out["src_index"] = i
        final_out["_match_meta"] = {
            "matched_by": match_reason,
            "match_score": round(match_score, 6),
            "annotation_video_id": rec_vid,
        }

        return final_out

    work_items = list(enumerate(lines[start_idx:], start=start_idx))
    wrote = 0

    if workers <= 1:
        for i, item in work_items:
            append_jsonl(out_path, process_one(i, item))
            wrote += 1
    else:
        logger.info(f"[PARALLEL] file={input_jsonl.name} workers={workers} items={len(work_items)}")
        with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = [executor.submit(process_one, i, item) for i, item in work_items]
            for future in cf.as_completed(futures):
                append_jsonl(out_path, future.result())
                wrote += 1
                if wrote % 10 == 0:
                    logger.info(
                        f"[PARALLEL_PROGRESS] file={input_jsonl.name} wrote={wrote}/{len(work_items)}"
                    )

    logger.info(f"[FILE_DONE] file={input_jsonl.name} wrote={wrote} -> {out_path}")
    return out_path


# ============================================================
# 批量处理
# ============================================================
def eval_folder(
    *,
    input_dir: Path,
    annotation_json: Path,
    out_dir: Path,
    judge_base_url: str,
    judge_api_key: str,
    judge_model: str,
    judge_temperature: float,
    glob_pat: str,
    video_dir: Optional[Path],
    fps: float,
    max_frames: int,
    max_side: int,
    workers: int = 1,
    overwrite: bool = False,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "unified_reeval.log"
    logger = setup_logger(str(log_path), name="unified_reeval")

    if not judge_api_key or judge_api_key == "REPLACE_ME":
        raise RuntimeError("API_KEY 没填。别让脚本拿着空气去敲 API 的门。")

    ann_records = load_annotation_records(annotation_json)
    if not ann_records:
        raise RuntimeError(f"No valid annotation records found in: {annotation_json}")

    logger.info(f"[ANNOTATION] loaded={len(ann_records)}")

    files = sorted(input_dir.glob(glob_pat))
    if not files:
        raise RuntimeError(f"No jsonl found in: {input_dir}")

    out_paths: List[Path] = []

    for p in files:
        logger.info(f"[PROCESS_FILE] {p}")
        resolver = RecordResolver(ann_records, threshold=FUZZY_MATCH_THRESHOLD)

        out_path = eval_one_jsonl(
            input_jsonl=p,
            resolver=resolver,
            out_dir=out_dir,
            judge_base_url=judge_base_url,
            judge_api_key=judge_api_key,
            judge_model=judge_model,
            judge_temperature=judge_temperature,
            video_dir=video_dir,
            fps=fps,
            max_frames=max_frames,
            max_side=max_side,
            workers=workers,
            overwrite=overwrite,
            logger=logger,
        )
        out_paths.append(out_path)

    logger.info(f"[ALL_DONE] files={len(out_paths)}")
    return out_paths


# ============================================================
# Command-line entry point
# ============================================================
if __name__ == "__main__":
    # Keep this module importable as the implementation library and route
    # direct execution through the documented argument parser.
    from evaluation.unified_reeval_cli import main

    raise SystemExit(main())
