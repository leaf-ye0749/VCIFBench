# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from peft import LoraConfig, PeftModel, get_peft_model


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".mpeg", ".mpg"}


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "-1"))


def log_main(message: str) -> None:
    if is_main_process():
        print(message, flush=True)


def release_memory(tag: str = "") -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    if tag:
        log_main(f"[MEM] released {tag}")


def read_json_or_jsonl(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def load_records(path: Path) -> List[Dict[str, Any]]:
    data = read_json_or_jsonl(path)
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = data.get("records") or data.get("data") or data.get("items") or []
    else:
        rows = []
    return [row for row in rows if isinstance(row, dict)]


def split_train_eval_records(
    records: List[Dict[str, Any]],
    validation_split: float,
    seed: int,
    group_by_video_id: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if validation_split <= 0:
        return records, []
    if validation_split >= 0.5:
        raise ValueError(f"validation_split should be in [0, 0.5), got {validation_split}")
    if group_by_video_id:
        groups: Dict[str, List[int]] = {}
        for idx, row in enumerate(records):
            key = normalize_video_id(row.get("video_id") or row.get("video_path") or f"idx_{idx}")
            groups.setdefault(key or f"idx_{idx}", []).append(idx)
        group_keys = list(groups)
        rng = random.Random(seed)
        rng.shuffle(group_keys)
        target_count = max(1, int(round(len(records) * validation_split)))
        eval_indices: set[int] = set()
        for key in group_keys:
            if len(eval_indices) >= target_count:
                break
            eval_indices.update(groups[key])
        train_records = [row for idx, row in enumerate(records) if idx not in eval_indices]
        eval_records = [row for idx, row in enumerate(records) if idx in eval_indices]
        return train_records, eval_records
    indices = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    eval_count = max(1, int(round(len(indices) * validation_split)))
    eval_indices = set(indices[:eval_count])
    train_records = [row for idx, row in enumerate(records) if idx not in eval_indices]
    eval_records = [row for idx, row in enumerate(records) if idx in eval_indices]
    return train_records, eval_records


def normalize_video_id(value: str) -> str:
    value = str(value or "").strip()
    value = value.split("?", 1)[0].split("#", 1)[0]
    if value.lower().endswith(tuple(VIDEO_EXTS)):
        value = Path(value).stem
    return value


def candidate_video_keys(value: str) -> List[str]:
    base = normalize_video_id(value)
    keys = [base]
    if "&" in base:
        keys.append(base.split("&", 1)[0])
    out: List[str] = []
    seen = set()
    for key in keys:
        if key and key not in seen:
            out.append(key)
            seen.add(key)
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
    for source in (row.get("video_id", ""), row.get("video_path", "")):
        source = str(source or "").strip()
        if not source:
            continue
        stem_or_id = Path(source).stem if any(source.lower().endswith(ext) for ext in VIDEO_EXTS) else source
        for key in candidate_video_keys(stem_or_id):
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


def get_prompt(record: Dict[str, Any]) -> str:
    return (
        record.get("normalized_instruction")
        or record.get("instruction")
        or record.get("prompt")
        or ""
    ).strip()


def get_answer(record: Dict[str, Any]) -> str:
    return (
        record.get("model_output")
        or record.get("answer")
        or record.get("response")
        or record.get("output")
        or record.get("chosen")
        or ""
    ).strip()


def answer_word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def answer_sentence_count(text: str) -> int:
    text = (text or "").strip()
    if not text:
        return 0
    return len([part for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()])


def filter_records_by_answer_shape(
    records: List[Dict[str, Any]],
    *,
    min_answer_words: int,
    max_answer_words: int,
    max_answer_sentences: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for idx, row in enumerate(records):
        answer = get_answer(row)
        words = answer_word_count(answer)
        sentences = answer_sentence_count(answer)
        reason = None
        if min_answer_words > 0 and words < min_answer_words:
            reason = "too_few_answer_words"
        elif max_answer_words > 0 and words > max_answer_words:
            reason = "too_many_answer_words"
        elif max_answer_sentences > 0 and sentences > max_answer_sentences:
            reason = "too_many_answer_sentences"
        if reason:
            skipped.append({
                "idx": idx,
                "video_id": row.get("video_id", ""),
                "reason": reason,
                "answer_words": words,
                "answer_sentences": sentences,
            })
        else:
            kept.append(row)
    return kept, skipped


def resize_pil_max_side(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return image.convert("RGB")
    w, h = image.size
    largest = max(w, h)
    if largest <= max_side:
        return image.convert("RGB")
    scale = max_side / float(largest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return image.convert("RGB").resize(new_size, Image.Resampling.BICUBIC)


def uniform_frame_indices(frame_count: int, max_frames: int) -> List[int]:
    if frame_count <= 0:
        return []
    n = min(max(1, max_frames), frame_count)
    if n == 1:
        return [0]
    indices = [int(round(i * (frame_count - 1) / float(n - 1))) for i in range(n)]
    out: List[int] = []
    seen = set()
    for idx in indices:
        idx = max(0, min(frame_count - 1, idx))
        if idx not in seen:
            out.append(idx)
            seen.add(idx)
    return out


def video_to_pil_frames_cv2(
    video_path: Path,
    fps: float,
    max_frames: int,
    max_side: int,
    sample_strategy: str,
) -> List[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    if sample_strategy == "uniform":
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = uniform_frame_indices(frame_count, max_frames)
        frames: List[Image.Image] = []
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame_bgr = cap.read()
            if not ok:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(resize_pil_max_side(Image.fromarray(frame_rgb), max_side))
        cap.release()
        if not frames:
            raise RuntimeError(f"No uniformly sampled frames from {video_path}")
        return frames

    if fps <= 0:
        cap.release()
        raise ValueError(f"fps must be > 0, got {fps}")

    step_ms = 1000.0 / fps
    next_target_ms = 0.0
    frame_limit = max_frames if max_frames > 0 else 1_000_000
    frames: List[Image.Image] = []
    ok_first, first_bgr = cap.read()
    if ok_first:
        first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
        frames.append(resize_pil_max_side(Image.fromarray(first_rgb), max_side))
        next_target_ms += step_ms
    else:
        cap.release()
        raise RuntimeError("Failed to read the first frame")

    while len(frames) < frame_limit:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if pos_ms + 1e-6 < next_target_ms:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(resize_pil_max_side(Image.fromarray(frame_rgb), max_side))
        next_target_ms += step_ms
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames extracted from {video_path}")
    return frames


def ffprobe_duration_seconds(video_path: Path) -> Optional[float]:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        duration = float((result.stdout or "").strip())
        if duration > 0:
            return duration
    except Exception:
        return None
    return None


def uniform_timestamps(duration: float, max_frames: int) -> List[float]:
    n = max(1, max_frames)
    if n == 1:
        return [0.0]
    last = max(0.0, duration - 1e-3)
    return [i * last / float(n - 1) for i in range(n)]


def video_to_pil_frames_ffmpeg(
    video_path: Path,
    fps: float,
    max_frames: int,
    max_side: int,
    sample_strategy: str,
) -> List[Image.Image]:
    vf = f"fps={fps},scale={max_side}:{max_side}:force_original_aspect_ratio=decrease"
    with tempfile.TemporaryDirectory(prefix="qwen8_train_frames_") as tmpdir:
        if sample_strategy == "uniform":
            duration = ffprobe_duration_seconds(video_path)
            if duration:
                vf_uniform = f"scale={max_side}:{max_side}:force_original_aspect_ratio=decrease"
                for out_idx, ts in enumerate(uniform_timestamps(duration, max_frames)):
                    out_path = str(Path(tmpdir) / f"frame_{out_idx:06d}.jpg")
                    cmd = [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "none",
                        "-ss", f"{ts:.3f}", "-i", str(video_path), "-vf", vf_uniform,
                        "-frames:v", "1", "-q:v", "3", out_path,
                    ]
                    subprocess.run(cmd, check=True)
            else:
                out_pat = str(Path(tmpdir) / "frame_%06d.jpg")
                cmd = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "none",
                    "-i", str(video_path), "-vf", vf, "-frames:v", str(max_frames), "-q:v", "3", out_pat,
                ]
                subprocess.run(cmd, check=True)
        else:
            out_pat = str(Path(tmpdir) / "frame_%06d.jpg")
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "none",
                "-i", str(video_path), "-vf", vf,
            ]
            if max_frames > 0:
                cmd.extend(["-frames:v", str(max_frames)])
            cmd.extend(["-q:v", "3", out_pat])
            subprocess.run(cmd, check=True)
        frame_paths = sorted(Path(tmpdir).glob("frame_*.jpg"))
        frames = [Image.open(path).convert("RGB").copy() for path in frame_paths]
    if not frames:
        raise RuntimeError(f"ffmpeg extracted no frames from {video_path}")
    return frames


def video_to_pil_frames(
    video_path: Path,
    fps: float,
    max_frames: int,
    max_side: int,
    sample_strategy: str,
) -> List[Image.Image]:
    try:
        return video_to_pil_frames_cv2(video_path, fps, max_frames, max_side, sample_strategy)
    except Exception:
        return video_to_pil_frames_ffmpeg(video_path, fps, max_frames, max_side, sample_strategy)


class FrameAlignedSFTDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        video_index: Dict[str, Path],
        processor: AutoProcessor,
        *,
        fps: float,
        max_frames: int,
        max_side: int,
        sample_strategy: str,
        cutoff_len: Optional[int],
        skipped_manifest: Optional[Path],
    ):
        self.processor = processor
        self.fps = float(fps)
        self.max_frames = int(max_frames)
        self.max_side = int(max_side)
        self.sample_strategy = sample_strategy
        self.cutoff_len = cutoff_len
        self.video_index = video_index
        self.records: List[Tuple[Dict[str, Any], Path]] = []
        skipped: List[Dict[str, Any]] = []
        for idx, row in enumerate(records):
            prompt = get_prompt(row)
            answer = get_answer(row)
            video_path = resolve_video_path(row, video_index)
            if not prompt or not answer or video_path is None:
                skipped.append({
                    "idx": idx,
                    "video_id": row.get("video_id", ""),
                    "has_prompt": bool(prompt),
                    "has_answer": bool(answer),
                    "video_found": video_path is not None,
                })
                continue
            self.records.append((row, video_path))

        if skipped_manifest and is_main_process():
            skipped_manifest.parent.mkdir(parents=True, exist_ok=True)
            skipped_manifest.write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")
        log_main(f"[DATA] usable records={len(self.records)} skipped={len(skipped)}")

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, video_path: Path, prompt: str, answer: str) -> Dict[str, Any]:
        frames = video_to_pil_frames(video_path, self.fps, self.max_frames, self.max_side, self.sample_strategy)
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend({"type": "image", "image": frame} for frame in frames)
        messages_prompt = [{"role": "user", "content": content}]
        messages_full = [
            *messages_prompt,
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]

        text_prompt = self.processor.apply_chat_template(messages_prompt, tokenize=False, add_generation_prompt=True)
        text_full = self.processor.apply_chat_template(messages_full, tokenize=False, add_generation_prompt=False)

        prompt_inputs = self.processor(text=[text_prompt], images=frames, return_tensors="pt", padding=True)
        full_inputs = self.processor(text=[text_full], images=frames, return_tensors="pt", padding=True)

        input_ids = full_inputs["input_ids"][0]
        attention_mask = full_inputs.get("attention_mask", None)
        if isinstance(attention_mask, torch.Tensor):
            attention_mask = attention_mask[0]

        if self.cutoff_len is not None and input_ids.shape[0] > self.cutoff_len:
            input_ids = input_ids[: self.cutoff_len]
            if isinstance(attention_mask, torch.Tensor):
                attention_mask = attention_mask[: self.cutoff_len]

        labels = input_ids.clone()
        prompt_len = min(int(prompt_inputs["input_ids"].shape[-1]), labels.shape[0])
        labels[:prompt_len] = -100

        out: Dict[str, Any] = {
            "input_ids": input_ids,
            "labels": labels,
            "_frame_count": torch.tensor([len(frames)], dtype=torch.long),
        }
        if isinstance(attention_mask, torch.Tensor):
            out["attention_mask"] = attention_mask
        for key, value in full_inputs.items():
            if key in {"input_ids", "attention_mask"}:
                continue
            if isinstance(value, torch.Tensor):
                out[key] = value
        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row, video_path = self.records[idx]
        return self._encode(video_path, get_prompt(row), get_answer(row))


@dataclass
class FrameCollator:
    processor: AutoProcessor

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        tokenizer = self.processor.tokenizer
        tokenizer.padding_side = "right"
        input_ids = [feature["input_ids"] for feature in features]
        labels = [feature["labels"] for feature in features]
        attention = [feature.get("attention_mask") for feature in features]

        pad_payload: Dict[str, Any] = {"input_ids": input_ids}
        if all(isinstance(item, torch.Tensor) for item in attention):
            pad_payload["attention_mask"] = attention
        batch = tokenizer.pad(pad_payload, padding=True, return_tensors="pt")

        max_len = batch["input_ids"].shape[1]
        padded_labels = torch.full((len(labels), max_len), -100, dtype=torch.long)
        for idx, label in enumerate(labels):
            padded_labels[idx, : label.shape[0]] = label
        batch["labels"] = padded_labels

        vision_keys = {
            key
            for feature in features
            for key, value in feature.items()
            if key not in {"input_ids", "attention_mask", "labels"}
            and isinstance(value, torch.Tensor)
            and not key.startswith("_")
        }
        for key in vision_keys:
            values = [feature[key] for feature in features]
            try:
                batch[key] = torch.cat(values, dim=0)
            except Exception:
                batch[key] = values
        return batch


class ChunkedLossTrainer(Trainer):
    """Avoid Qwen's full-logits fp32 loss copy on long visual sequences."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        if labels is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        model_inputs = dict(inputs)
        labels = model_inputs.pop("labels")
        outputs = model(**model_inputs)
        logits = outputs.logits
        vocab_size = logits.shape[-1]
        shift_labels = labels[..., 1:]
        total_loss = logits.new_tensor(0.0, dtype=torch.float32)
        total_tokens = shift_labels.ne(-100).sum().clamp_min(1).to(torch.float32)
        chunk_tokens = 256
        for start in range(0, shift_labels.shape[-1], chunk_tokens):
            end = min(start + chunk_tokens, shift_labels.shape[-1])
            label_chunk = shift_labels[..., start:end]
            if not label_chunk.ne(-100).any():
                continue
            logit_chunk = logits[..., start : end, :]
            total_loss = total_loss + F.cross_entropy(
                logit_chunk.float().reshape(-1, vocab_size),
                label_chunk.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        loss = total_loss / total_tokens
        return (loss, outputs) if return_outputs else loss


class SaveAdapterCallback(TrainerCallback):
    def __init__(self, processor: AutoProcessor, output_dir: Path, step_interval: Optional[int] = None):
        self.processor = processor
        self.output_dir = output_dir
        self.step_interval = step_interval
        self.saved_steps: set[int] = set()

    def _save(self, model, save_dir: Path, label: str) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        self.processor.save_pretrained(save_dir)
        log_main(f"[SAVE] {label} adapter -> {save_dir}")

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not is_main_process() or model is None or not self.step_interval:
            return control
        step = int(state.global_step or 0)
        if step <= 0 or step in self.saved_steps:
            return control
        should_save = (step % self.step_interval == 0) or (state.max_steps and step >= state.max_steps)
        if not should_save:
            return control
        self.saved_steps.add(step)
        self._save(model, self.output_dir / f"adapter_step_{step}", f"step {step}")
        return control

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if not is_main_process() or model is None:
            return control
        epoch = int(round(float(state.epoch or 0)))
        if epoch <= 0:
            return control
        self._save(model, self.output_dir / f"adapter_epoch_{epoch}", f"epoch {epoch}")
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not is_main_process() or metrics is None:
            return control
        metrics_path = self.output_dir / "eval_metrics.jsonl"
        row = {"step": int(state.global_step or 0), "epoch": state.epoch, **metrics}
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return control


def choose_attention_impl(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def default_lora_targets(include_deepstack_merger: bool = True) -> str:
    merger_targets = [
        "model.visual.merger.linear_fc1",
        "model.visual.merger.linear_fc2",
    ]
    if include_deepstack_merger:
        merger_targets.extend([
        "model.visual.deepstack_merger_list.0.linear_fc1",
        "model.visual.deepstack_merger_list.0.linear_fc2",
        "model.visual.deepstack_merger_list.1.linear_fc1",
        "model.visual.deepstack_merger_list.1.linear_fc2",
        "model.visual.deepstack_merger_list.2.linear_fc1",
        "model.visual.deepstack_merger_list.2.linear_fc2",
        ])
    llm_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    return ",".join(llm_targets + merger_targets)


def build_model(args: argparse.Namespace) -> Qwen3VLForConditionalGeneration:
    attn_impl = choose_attention_impl(args.attn_implementation)
    if local_rank() >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank())
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if args.bf16 else "auto",
        "attn_implementation": attn_impl,
    }
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.base_model, **load_kwargs)
    except Exception as exc:
        if attn_impl == "flash_attention_2":
            log_main(f"[WARN] flash_attention_2 failed, retrying with sdpa: {exc}")
            load_kwargs["attn_implementation"] = "sdpa"
            model = Qwen3VLForConditionalGeneration.from_pretrained(args.base_model, **load_kwargs)
        else:
            raise

    model.config.use_cache = False
    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    try:
        model.enable_input_require_grads()
    except Exception:
        pass

    lora_targets = args.lora_targets or default_lora_targets(args.include_deepstack_merger)
    targets = [target.strip() for target in lora_targets.split(",") if target.strip()]
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, config)
    if is_main_process():
        model.print_trainable_parameters()
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        (Path(args.output_dir) / "trainable_parameters.txt").write_text(
            "\n".join(trainable) + "\n",
            encoding="utf-8",
        )
        log_main(f"[LORA] trainable parameter tensors={len(trainable)}")
    return model


def merge_adapter_cpu(base_model: Path, adapter_dir: Path, output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(str(base_model), trust_remote_code=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base_model),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": "cpu"},
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(output_dir, safe_serialization=True)
    processor.save_pretrained(output_dir)
    del merged, peft_model, base, processor
    release_memory(f"after merge {adapter_dir.name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", default="data/training/vcif_train540_dpo_pairs.jsonl")
    parser.add_argument("--video_dir", default="videos/train")
    parser.add_argument("--base_model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--output_dir", default="outputs/qwen8b_sft_lora")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--logging_steps", type=int, default=2)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--attn_implementation", default="auto", choices=["auto", "sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max_frames", type=int, default=60)
    parser.add_argument("--max_side", type=int, default=1080)
    parser.add_argument("--sample_strategy", default="fps", choices=["fps", "uniform"])
    parser.add_argument("--cutoff_len", type=int, default=None)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_targets", default=None)
    parser.add_argument("--include_deepstack_merger", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validation_split", type=float, default=0.0)
    parser.add_argument("--split_by_video_id", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--min_answer_words", type=int, default=0)
    parser.add_argument("--max_answer_words", type=int, default=0)
    parser.add_argument("--max_answer_sentences", type=int, default=0)
    parser.add_argument("--enable_trainer_eval", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--checkpoint_quarters", type=int, default=1)
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--merge_final", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if is_main_process():
        (output_dir / "run_args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "run_notes.md").write_text(
            "\n".join([
                "# Qwen8B frame-aligned LoRA training",
                "",
                "- Input layout: prompt text first, then extracted image frames.",
                "- Frame policy mirrors qwen8_frames_cli.py.",
                f"- Frame sampling strategy: {args.sample_strategy}, fps={args.fps}, max_frames={args.max_frames}, max_side={args.max_side}.",
                "- LoRA targets include LLM attention/MLP plus selected visual merger linear modules.",
                f"- Include deepstack merger LoRA: {args.include_deepstack_merger}.",
                f"- Validation split: {args.validation_split}.",
                f"- Split validation by video id: {args.split_by_video_id}.",
                f"- Answer filter: min_words={args.min_answer_words}, max_words={args.max_answer_words}, max_sentences={args.max_answer_sentences}.",
                "- Vision backbone blocks are not directly targeted.",
                f"- Created at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "",
            ]),
            encoding="utf-8",
        )

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    processor.tokenizer.padding_side = "right"
    records = load_records(Path(args.train_json))
    if not records:
        raise RuntimeError(f"no training records loaded from {args.train_json}")
    filtered_records, answer_filter_skipped = filter_records_by_answer_shape(
        records,
        min_answer_words=args.min_answer_words,
        max_answer_words=args.max_answer_words,
        max_answer_sentences=args.max_answer_sentences,
    )
    if is_main_process():
        (output_dir / "answer_filter_manifest.json").write_text(
            json.dumps(
                {
                    "raw_records": len(records),
                    "kept_records": len(filtered_records),
                    "skipped_records": len(answer_filter_skipped),
                    "skipped": answer_filter_skipped,
                    "min_answer_words": args.min_answer_words,
                    "max_answer_words": args.max_answer_words,
                    "max_answer_sentences": args.max_answer_sentences,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    records = filtered_records
    if not records:
        raise RuntimeError("all training records were filtered by answer shape")
    video_index = build_video_index(Path(args.video_dir))
    if not video_index:
        raise RuntimeError(f"no videos found under {args.video_dir}")
    train_records, eval_records = split_train_eval_records(records, args.validation_split, args.seed, args.split_by_video_id)
    if is_main_process():
        (output_dir / "train_records.json").write_text(json.dumps(train_records, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "validation_records.json").write_text(json.dumps(eval_records, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "split_manifest.json").write_text(
            json.dumps(
                {
                    "source": str(args.train_json),
                    "raw_records": len(records),
                    "train_records": len(train_records),
                    "eval_records": len(eval_records),
                    "validation_split": args.validation_split,
                    "split_by_video_id": args.split_by_video_id,
                    "seed": args.seed,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    log_main(f"[DATA] raw_records={len(records)} train_records={len(train_records)} eval_records={len(eval_records)} indexed_videos={len(video_index)}")

    dataset = FrameAlignedSFTDataset(
        train_records,
        video_index,
        processor,
        fps=args.fps,
        max_frames=args.max_frames,
        max_side=args.max_side,
        sample_strategy=args.sample_strategy,
        cutoff_len=args.cutoff_len,
        skipped_manifest=output_dir / "skipped_records.json",
    )
    if len(dataset) == 0:
        raise RuntimeError("all training records were skipped")
    eval_dataset = None
    if eval_records and args.enable_trainer_eval:
        eval_dataset = FrameAlignedSFTDataset(
            eval_records,
            video_index,
            processor,
            fps=args.fps,
            max_frames=args.max_frames,
            max_side=args.max_side,
            sample_strategy=args.sample_strategy,
            cutoff_len=args.cutoff_len,
            skipped_manifest=output_dir / "skipped_eval_records.json",
        )
        if len(eval_dataset) == 0:
            eval_dataset = None

    model = build_model(args)
    collator = FrameCollator(processor)
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    updates_per_epoch = max(
        1,
        math.ceil(len(dataset) / max(1, world_size * args.per_device_train_batch_size * args.gradient_accumulation_steps)),
    )
    planned_steps = args.max_steps if args.max_steps and args.max_steps > 0 else max(1, math.ceil(updates_per_epoch * args.epochs))
    quarter_interval = max(1, planned_steps // max(1, args.checkpoint_quarters))
    save_steps = args.save_steps or quarter_interval
    eval_steps = args.eval_steps or save_steps
    log_main(
        f"[STEPS] world_size={world_size} updates_per_epoch={updates_per_epoch} planned_steps={planned_steps} "
        f"save_steps={save_steps} eval_steps={eval_steps}"
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer_checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=eval_steps if eval_dataset is not None else None,
        prediction_loss_only=True,
        bf16=args.bf16,
        fp16=False,
        remove_unused_columns=False,
        report_to=[],
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        gradient_checkpointing=args.gradient_checkpointing,
        ddp_find_unused_parameters=False,
    )
    trainer = ChunkedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[SaveAdapterCallback(processor, output_dir, step_interval=save_steps)],
    )
    trainer.train()

    if is_main_process():
        final_adapter = output_dir / "final_adapter"
        final_adapter.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(final_adapter)
        processor.save_pretrained(final_adapter)
        log_main(f"[SAVE] final adapter -> {final_adapter}")
        best_step = None
        best_loss = None
        for row in trainer.state.log_history:
            if "eval_loss" not in row:
                continue
            loss = float(row["eval_loss"])
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_step = int(row.get("step") or 0)
        if best_step:
            src = output_dir / f"adapter_step_{best_step}"
            if src.exists():
                dst = output_dir / "selected_adapter_by_eval_loss"
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                (output_dir / "selected_adapter.json").write_text(
                    json.dumps({"selection": "min_eval_loss", "step": best_step, "eval_loss": best_loss}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                log_main(f"[SELECT] best eval adapter step={best_step} eval_loss={best_loss} -> {dst}")
            else:
                log_main(f"[WARN] best eval step {best_step} found but {src} does not exist")

    del trainer, model, dataset, eval_dataset, collator, processor
    release_memory("after training")
    if args.merge_final and is_main_process():
        merge_adapter_cpu(Path(args.base_model), output_dir / "final_adapter", output_dir / "merged_final")
    log_main("[DONE] qwen8b frame-aligned lora training finished")


if __name__ == "__main__":
    main()
