# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MethodType
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoProcessor,
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)

try:
    from peft import LoraConfig, PeftModel, get_peft_model
except Exception as exc:  # pragma: no cover - dependency error is environment-specific
    raise RuntimeError("MiniCPM DPO training requires the `peft` package.") from exc


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".mpeg", ".mpg"}


def read_json_or_jsonl(path: Path) -> Any:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def jsonable_config(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def normalize_video_id(value: str) -> str:
    value = str(value or "").strip().split("?", 1)[0].split("#", 1)[0]
    if value.lower().endswith(tuple(VIDEO_EXTS)):
        value = Path(value).stem
    return value


def loose_video_key(value: str) -> str:
    import re

    value = normalize_video_id(value).lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")


def candidate_video_keys(value: str) -> List[str]:
    value = normalize_video_id(value)
    keys = [value, loose_video_key(value)]
    if "&" in value:
        short = value.split("&", 1)[0]
        keys.extend([short, loose_video_key(short)])
    output: List[str] = []
    seen = set()
    for key in keys:
        if key and key not in seen:
            output.append(key)
            seen.add(key)
    return output


def build_video_index(video_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for path in video_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            for key in candidate_video_keys(path.stem):
                index.setdefault(key, path)
    return index


def resolve_video_path(video_id: str, video_index: Dict[str, Path]) -> Path:
    for key in candidate_video_keys(video_id):
        path = video_index.get(key)
        if path is not None:
            return path

    loose_keys = [loose_video_key(key) for key in candidate_video_keys(video_id)]
    for indexed_key, path in video_index.items():
        loose_indexed = loose_video_key(indexed_key)
        if any(key == loose_indexed or key in loose_indexed for key in loose_keys if key):
            return path
    raise FileNotFoundError(f"video not found for video_id={video_id!r}")


def resize_keep_aspect(image: Image.Image, max_side: int) -> Image.Image:
    width, height = image.size
    long_side = max(width, height)
    if long_side <= max_side:
        return image.convert("RGB")
    scale = max_side / float(long_side)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, Image.Resampling.BICUBIC).convert("RGB")


def extract_frames_cv2(
    video_path: Path,
    fps: float,
    max_frames: int,
    max_side: int,
    sample_strategy: str,
) -> List[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cv2 cannot open {video_path}")

    frames: List[Image.Image] = []
    if sample_strategy == "uniform":
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            cap.release()
            raise RuntimeError(f"cv2 cannot determine frame count: {video_path}")
        indices = np.linspace(
            0,
            max(0, frame_count - 1),
            num=min(max_frames, frame_count),
            dtype=int,
        )
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                raise RuntimeError(f"cv2 failed to read frame={frame_idx}: {video_path}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(resize_keep_aspect(Image.fromarray(rgb), max_side))
        cap.release()
        if not frames:
            raise RuntimeError(f"cv2 extracted no frames: {video_path}")
        return frames

    if fps <= 0:
        cap.release()
        raise ValueError(f"fps must be positive, got {fps}")
    step_ms = 1000.0 / fps
    next_target_ms = 0.0
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"cv2 failed to read first frame: {video_path}")
    while ok and frame is not None and len(frames) < max_frames:
        current_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if current_ms + 1e-6 >= next_target_ms:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(resize_keep_aspect(Image.fromarray(rgb), max_side))
            while next_target_ms <= current_ms:
                next_target_ms += step_ms
        ok, frame = cap.read()
    cap.release()
    if not frames:
        raise RuntimeError(f"cv2 extracted no frames: {video_path}")
    return frames


def probe_duration_seconds(video_path: Path) -> Optional[float]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        value = float(subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip())
        return value if value > 0 else None
    except Exception:
        return None


def extract_frames_ffmpeg(
    video_path: Path,
    fps: float,
    max_frames: int,
    max_side: int,
    sample_strategy: str,
) -> List[Image.Image]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found for fallback frame extraction")
    tmpdir = Path(tempfile.mkdtemp(prefix="minicpm_dpo_frames_"))
    try:
        sample_fps = fps
        if sample_strategy == "uniform":
            duration = probe_duration_seconds(video_path)
            if duration is not None:
                sample_fps = max_frames / max(duration, 1e-6)
        output_pattern = str(tmpdir / "frame_%06d.jpg")
        vf = f"fps={sample_fps},scale='if(gt(iw,ih),{max_side},-1)':'if(gt(iw,ih),-1,{max_side})'"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vf",
                vf,
                "-q:v",
                "2",
                "-frames:v",
                str(max_frames),
                output_pattern,
            ],
            check=True,
        )
        frames = [Image.open(path).convert("RGB") for path in sorted(tmpdir.glob("frame_*.jpg"))]
        if not frames:
            raise RuntimeError(f"ffmpeg extracted no frames: {video_path}")
        return frames
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def extract_frames(
    video_path: Path,
    fps: float,
    max_frames: int,
    max_side: int,
    sample_strategy: str,
) -> List[Image.Image]:
    """Extract natural samples without padding short videos with duplicate frames."""
    try:
        return extract_frames_cv2(video_path, fps, max_frames, max_side, sample_strategy)
    except Exception as first_exc:
        print(
            f"[FRAME_WARN] cv2 failed for {video_path.name}: "
            f"{type(first_exc).__name__}: {first_exc}",
            flush=True,
        )
        return extract_frames_ffmpeg(video_path, fps, max_frames, max_side, sample_strategy)


def clean_prompt_text(text: str) -> str:
    text = str(text or "").strip()
    while text.startswith("<video>"):
        text = text[len("<video>") :].lstrip()
    return text


def get_pair_prompt(record: Dict[str, Any]) -> str:
    return clean_prompt_text(
        record.get("normalized_instruction")
        or record.get("instruction")
        or record.get("prompt")
        or record.get("original_instruction")
        or ""
    )


def get_chosen(record: Dict[str, Any]) -> str:
    return str(
        record.get("chosen")
        or record.get("chosen_answer")
        or record.get("model_output")
        or record.get("answer")
        or ""
    ).strip()


def get_rejected(record: Dict[str, Any]) -> str:
    return str(record.get("rejected") or record.get("rejected_answer") or "").strip()


def get_video_id(record: Dict[str, Any]) -> str:
    value = record.get("video_id") or record.get("id") or record.get("source_id") or ""
    value = str(value).strip()
    if value:
        return value
    video_path = str(record.get("video_path") or "").strip()
    return Path(video_path).stem if video_path else ""


def validate_dpo_records(
    records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for idx, row in enumerate(records):
        reason = None
        if not get_pair_prompt(row):
            reason = "missing_prompt"
        elif not get_chosen(row):
            reason = "missing_chosen"
        elif not get_rejected(row):
            reason = "missing_rejected"
        elif get_chosen(row) == get_rejected(row):
            reason = "chosen_equals_rejected"
        elif not get_video_id(row):
            reason = "missing_video_id"
        if reason:
            skipped.append(
                {
                    "idx": idx,
                    "sample_id": row.get("sample_id"),
                    "video_id": row.get("video_id"),
                    "reason": reason,
                }
            )
        else:
            kept.append(row)
    return kept, skipped


def load_repeat_map(path: Optional[Path]) -> Dict[str, int]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict) and "repeat_by_sample_id" in payload:
        payload = payload["repeat_by_sample_id"]
    if not isinstance(payload, dict):
        raise ValueError("--repeat_map_json must be a JSON object or contain repeat_by_sample_id")
    repeat_map: Dict[str, int] = {}
    for key, value in payload.items():
        repeat = int(value)
        if repeat < 0:
            raise ValueError(f"repeat count must be non-negative for {key!r}: {repeat}")
        repeat_map[str(key)] = repeat
    return repeat_map


def apply_record_repeats(
    records: List[Dict[str, Any]],
    *,
    default_repeat: int,
    repeat_map: Dict[str, int],
    repeat_field: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if default_repeat < 1:
        raise ValueError("--sample_repeat must be at least 1")
    repeated: List[Dict[str, Any]] = []
    histogram: Dict[int, int] = {}
    missing_keys = 0
    for row in records:
        key = row.get(repeat_field)
        if key is None or str(key) == "":
            repeat = default_repeat
            missing_keys += 1
        else:
            repeat = repeat_map.get(str(key), default_repeat)
        histogram[repeat] = histogram.get(repeat, 0) + 1
        for copy_idx in range(repeat):
            if copy_idx == 0:
                repeated.append(row)
            else:
                copied = dict(row)
                copied["_repeat_copy_idx"] = copy_idx
                copied["_repeat_field"] = repeat_field
                repeated.append(copied)
    return repeated, {
        "repeat_field": repeat_field,
        "default_repeat": default_repeat,
        "repeat_map_entries": len(repeat_map),
        "base_train_records": len(records),
        "effective_train_records": len(repeated),
        "repeat_histogram": {str(key): value for key, value in sorted(histogram.items())},
        "missing_repeat_key_records": missing_keys,
    }


class MiniCPMDPODataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        video_index: Dict[str, Path],
        *,
        fps: float,
        max_frames: int,
        max_side: int,
        sample_strategy: str,
        skipped_manifest: Optional[Path],
    ):
        self.fps = float(fps)
        self.max_frames = int(max_frames)
        self.max_side = int(max_side)
        self.sample_strategy = sample_strategy
        self.records: List[Tuple[Dict[str, Any], Path]] = []
        skipped: List[Dict[str, Any]] = []
        for idx, row in enumerate(records):
            video_id = get_video_id(row)
            try:
                video_path = resolve_video_path(video_id, video_index)
            except Exception as exc:
                alternative = Path(str(row.get("video_path") or video_id)).stem
                try:
                    video_path = resolve_video_path(alternative, video_index)
                except Exception:
                    skipped.append(
                        {
                            "idx": idx,
                            "sample_id": row.get("sample_id"),
                            "video_id": video_id,
                            "reason": f"video_not_found:{exc}",
                        }
                    )
                    continue
            self.records.append((row, video_path))
        if skipped_manifest is not None:
            skipped_manifest.write_text(
                json.dumps(skipped, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(f"[DATA] resolved_records={len(self.records)} skipped_video={len(skipped)}", flush=True)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row, video_path = self.records[idx]
        frames = extract_frames(
            video_path,
            self.fps,
            self.max_frames,
            self.max_side,
            self.sample_strategy,
        )
        return {
            "idx": idx,
            "sample_id": row.get("sample_id") or row.get("source_id") or row.get("id"),
            "video_id": get_video_id(row),
            "video_path": str(video_path),
            "frames": frames,
            "prompt": get_pair_prompt(row),
            "chosen": get_chosen(row),
            "rejected": get_rejected(row),
        }


@dataclass
class MiniCPMBatchBuilder:
    processor: Any
    cutoff_len: int
    max_slice_nums: int
    use_image_id: bool

    def _text_for_messages(
        self,
        frames: List[Image.Image],
        prompt: str,
        answer: Optional[str],
    ) -> str:
        image_tags = ["<image>./</image>" for _ in frames]
        messages = [{"role": "user", "content": "\n".join([*image_tags, prompt])}]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        return self.processor.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=answer is None,
            enable_thinking=False,
        )

    def _side(self, examples: List[Dict[str, Any]], answer_key: str) -> Dict[str, Any]:
        images_batch = [example["frames"] for example in examples]
        full_texts = [
            self._text_for_messages(example["frames"], example["prompt"], example[answer_key])
            for example in examples
        ]
        prompt_texts = [
            self._text_for_messages(example["frames"], example["prompt"], None)
            for example in examples
        ]
        image_inputs = self.processor.process_image(
            images=images_batch,
            do_pad=True,
            max_slice_nums=self.max_slice_nums,
            return_tensors="pt",
        )
        full_inputs = self.processor._convert_omni_to_inputs(
            image_inputs,
            audio_phs=None,
            texts=full_texts,
            max_slice_nums=self.max_slice_nums,
            use_image_id=self.use_image_id,
            max_length=self.cutoff_len,
            return_tensors="pt",
        )
        prompt_inputs = self.processor._convert_omni_to_inputs(
            image_inputs,
            audio_phs=None,
            texts=prompt_texts,
            max_slice_nums=self.max_slice_nums,
            use_image_id=self.use_image_id,
            max_length=self.cutoff_len,
            return_tensors="pt",
        )
        labels = full_inputs["input_ids"].clone().long()
        attention_mask = full_inputs["attention_mask"].bool()
        labels = labels.masked_fill(~attention_mask, -100)
        sequence_length = labels.shape[1]
        for row in range(labels.shape[0]):
            pad_length = int((~attention_mask[row]).sum().item())
            prompt_length = int(prompt_inputs["attention_mask"][row].bool().sum().item())
            labels[row, : min(sequence_length, pad_length + prompt_length)] = -100
        if not torch.any(labels != -100):
            raise RuntimeError("all labels are masked; increase --cutoff_len or shorten the input")
        full_inputs.pop("image_sizes", None)
        full_inputs["labels"] = labels
        full_inputs["position_ids"] = torch.arange(sequence_length, dtype=torch.long).unsqueeze(0).expand(labels.shape[0], -1)
        return full_inputs

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        output: Dict[str, Any] = {}
        for prefix, side in (
            ("chosen", self._side(examples, "chosen")),
            ("rejected", self._side(examples, "rejected")),
        ):
            for key, value in side.items():
                output[f"{prefix}_{key}"] = value
        output["metadata"] = [
            {
                "idx": example["idx"],
                "sample_id": example.get("sample_id"),
                "video_id": example["video_id"],
                "video_path": example["video_path"],
                "frames": len(example["frames"]),
            }
            for example in examples
        ]
        return output


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value


def patch_vision_only_training(model: torch.nn.Module) -> None:
    if hasattr(model, "apm") or not hasattr(model, "get_omni_embedding"):
        return
    original_get_omni_embedding = model.get_omni_embedding

    def get_omni_embedding_vision_only(self, data, input_embeddings, chunk_length=-1, stream_input=False):
        has_audio = len(data.get("audio_features", [])) > 0
        if not has_audio and not hasattr(self, "apm"):
            return input_embeddings
        return original_get_omni_embedding(data, input_embeddings, chunk_length, stream_input)

    model.get_omni_embedding = MethodType(get_omni_embedding_vision_only, model)
    print("[PATCH] vision-only training skips the dummy audio embedding branch", flush=True)


def parse_lora_targets(value: str) -> Any:
    targets = [item.strip() for item in str(value).split(",") if item.strip()]
    if len(targets) > 1:
        return targets
    return targets[0] if targets else value


def configure_lora(model: torch.nn.Module, args: argparse.Namespace) -> torch.nn.Module:
    if args.freeze_vision:
        for name in ["vpm", "resampler", "apm", "audio_projection_layer", "tts"]:
            module = getattr(model, name, None)
            if module is not None and hasattr(module, "requires_grad_"):
                module.requires_grad_(False)
    if hasattr(model, "llm"):
        model.llm.requires_grad_(False)
    if not hasattr(model, "get_input_embeddings") and hasattr(model, "llm"):
        model.get_input_embeddings = model.llm.get_input_embeddings

    if args.init_adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        print(f"[LORA] initialized trainable adapter weights from {args.init_adapter}", flush=True)
        print("[LORA] optimizer and scheduler state will be newly initialized", flush=True)
    else:
        config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=parse_lora_targets(args.lora_targets),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def write_trainable_report(model: torch.nn.Module, output_dir: Path) -> None:
    total = 0
    trainable = 0
    rows: List[str] = []
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
            rows.append(f"{name}\t{count}\t{tuple(parameter.shape)}")
    report = [
        f"total_parameters\t{total}",
        f"trainable_parameters\t{trainable}",
        f"trainable_percent\t{(100.0 * trainable / total) if total else 0:.6f}",
        "",
        "name\tparameters\tshape",
        *rows,
    ]
    (output_dir / "trainable_parameters.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


def save_adapter(model: torch.nn.Module, processor: Any, output_dir: Path, name: str) -> Path:
    save_dir = output_dir / name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    processor.save_pretrained(str(save_dir))
    print(f"[SAVE] adapter -> {save_dir}", flush=True)
    return save_dir


def prune_adapter_checkpoints(output_dir: Path, save_total_limit: int) -> None:
    """Keep only the newest numbered adapter checkpoints."""
    if save_total_limit <= 0:
        return

    checkpoints: List[Tuple[int, Path]] = []
    for path in output_dir.glob("adapter_step_*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.rsplit("_", 1)[-1])
        except ValueError:
            continue
        checkpoints.append((step, path))

    checkpoints.sort(key=lambda item: item[0])
    for _, path in checkpoints[:-save_total_limit]:
        shutil.rmtree(path)
        print(f"[PRUNE] removed old adapter checkpoint -> {path}", flush=True)


def split_prefixed_inputs(inputs: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    marker = f"{prefix}_"
    return {
        key[len(marker) :]: value
        for key, value in inputs.items()
        if key.startswith(marker)
    }


def forward_model_from_peft(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(getattr(model, "base_model", None), "model", model)


def sequence_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    normalization: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    shifted_logits = logits[..., :-1, :]
    shifted_labels = labels[..., 1:]
    mask = shifted_labels.ne(-100)
    safe_labels = shifted_labels.masked_fill(~mask, 0)
    token_logps = torch.gather(
        F.log_softmax(shifted_logits.float(), dim=-1),
        dim=-1,
        index=safe_labels.unsqueeze(-1),
    ).squeeze(-1)
    token_logps = token_logps * mask
    lengths = mask.sum(dim=-1).clamp_min(1)
    summed = token_logps.sum(dim=-1)
    if normalization == "avg":
        return summed / lengths.to(summed.dtype), lengths
    if normalization == "sum":
        return summed, lengths
    raise ValueError(f"unknown log-probability normalization: {normalization}")


def side_logps(
    model: torch.nn.Module,
    side: Dict[str, Any],
    device: torch.device,
    normalization: str,
) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    labels = side["labels"].to(device)
    attention_mask = side["attention_mask"].to(device)
    data = move_to_device({key: value for key, value in side.items() if key != "labels"}, device)
    outputs = forward_model_from_peft(model)(
        data,
        labels=labels,
        attention_mask=attention_mask,
    )
    logps, lengths = sequence_logps(outputs.logits, labels, normalization)
    return logps, lengths, outputs


def dpo_step_loss(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    device: torch.device,
    beta: float,
    normalization: str,
    sft_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    chosen = split_prefixed_inputs(batch, "chosen")
    rejected = split_prefixed_inputs(batch, "rejected")
    chosen_labels = chosen["labels"].to(device)
    policy_chosen, chosen_lengths, chosen_outputs = side_logps(model, chosen, device, normalization)
    policy_rejected, rejected_lengths, _ = side_logps(model, rejected, device, normalization)

    if not hasattr(model, "disable_adapter"):
        raise RuntimeError("PeftModel.disable_adapter() is required for reference log probabilities")
    with torch.no_grad(), model.disable_adapter():
        reference_chosen, _, _ = side_logps(model, chosen, device, normalization)
        reference_rejected, _, _ = side_logps(model, rejected, device, normalization)

    policy_margin = policy_chosen - policy_rejected
    reference_margin = reference_chosen - reference_rejected
    preference_logits = beta * (policy_margin - reference_margin)
    dpo_loss = -F.logsigmoid(preference_logits).mean()
    loss = dpo_loss

    sft_loss = torch.zeros((), device=device)
    if sft_weight > 0:
        shifted_logits = chosen_outputs.logits[..., :-1, :]
        shifted_labels = chosen_labels[..., 1:]
        sft_loss = F.cross_entropy(
            shifted_logits.float().reshape(-1, shifted_logits.shape[-1]),
            shifted_labels.reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        loss = loss + sft_weight * sft_loss

    metrics = {
        "loss": float(loss.detach().cpu()),
        "dpo_loss": float(dpo_loss.detach().cpu()),
        "sft_loss": float(sft_loss.detach().cpu()),
        "reward_accuracy": float((preference_logits.detach() > 0).float().mean().cpu()),
        "policy_margin": float(policy_margin.detach().mean().cpu()),
        "reference_margin": float(reference_margin.detach().mean().cpu()),
        "chosen_length": float(chosen_lengths.float().mean().detach().cpu()),
        "rejected_length": float(rejected_lengths.float().mean().detach().cpu()),
    }
    return loss, metrics


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    warmup_steps: int,
    total_steps: int,
):
    if scheduler_type == "cosine":
        return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    if scheduler_type == "constant":
        return get_constant_schedule_with_warmup(optimizer, warmup_steps)
    raise ValueError(f"unsupported --lr_scheduler_type: {scheduler_type}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone MiniCPM-o-4.5 LoRA DPO training. --init_adapter loads "
            "adapter weights only and starts a new optimizer and scheduler."
        )
    )
    parser.add_argument(
        "--base_model",
        "--model-path",
        dest="base_model",
        default="openbmb/MiniCPM-o-4_5",
        help="A Hugging Face model ID or local MiniCPM-o-4.5 model directory.",
    )
    parser.add_argument("--train_json", "--train-json", dest="train_json", type=Path, required=True)
    parser.add_argument("--video_dir", "--video-dir", dest="video_dir", type=Path, required=True)
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", type=Path, required=True)
    parser.add_argument("--init_adapter", "--init-adapter", dest="init_adapter", type=Path, default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", "--max-steps", dest="max_steps", type=int, default=-1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lr_scheduler_type", choices=["cosine", "constant"], default="cosine")
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--attn_implementation", choices=["sdpa", "flash_attention_2"], default="sdpa")
    parser.add_argument("--fps", type=float, default=0.4)
    parser.add_argument("--max_frames", type=int, default=64)
    parser.add_argument("--max_side", type=int, default=448)
    parser.add_argument("--sample_strategy", choices=["fps", "uniform"], default="fps")
    parser.add_argument("--cutoff_len", type=int, default=8192)
    parser.add_argument("--max_slice_nums", type=int, default=1)
    parser.add_argument("--use_image_id", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--freeze_vision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_targets",
        default=r"llm\..*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        help="A PEFT regex or a comma-separated target-module list.",
    )
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--logprob_normalization", choices=["avg", "sum"], default="avg")
    parser.add_argument("--sft_loss_weight", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--sample_repeat", type=int, default=1)
    parser.add_argument("--repeat_map_json", type=Path, default=None)
    parser.add_argument("--repeat_field", default="sample_id")
    parser.add_argument("--write_repeated_train_records", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save_steps", type=int, default=40)
    parser.add_argument("--save_total_limit", type=int, default=20)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--audit_first_updates", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--smoke_limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 and args.max_steps <= 0:
        raise ValueError("--epochs must be positive when --max_steps is not set")
    if args.per_device_train_batch_size < 1:
        raise ValueError("--per_device_train_batch_size must be at least 1")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient_accumulation_steps must be at least 1")
    if args.learning_rate <= 0:
        raise ValueError("--learning_rate must be positive")
    if not 0 <= args.warmup_ratio <= 1:
        raise ValueError("--warmup_ratio must be between 0 and 1")
    if args.fps <= 0 or args.max_frames < 1 or args.max_side < 1:
        raise ValueError("--fps, --max_frames, and --max_side must be positive")
    if args.cutoff_len < 2:
        raise ValueError("--cutoff_len must be at least 2")
    if args.beta <= 0:
        raise ValueError("--beta must be positive")
    if args.sft_loss_weight < 0:
        raise ValueError("--sft_loss_weight must be non-negative")
    if args.num_workers < 0:
        raise ValueError("--num_workers must be non-negative")
    if args.init_adapter is not None and not args.init_adapter.is_dir():
        raise FileNotFoundError(f"--init_adapter directory not found: {args.init_adapter}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_payload = read_json_or_jsonl(args.train_json)
    if isinstance(raw_payload, dict):
        raw_payload = (
            raw_payload.get("data")
            or raw_payload.get("annotations")
            or raw_payload.get("items")
            or raw_payload.get("records")
            or []
        )
    raw_records = [row for row in raw_payload if isinstance(row, dict)]
    validated_records, skipped_schema = validate_dpo_records(raw_records)
    if args.smoke_limit > 0:
        validated_records = validated_records[: args.smoke_limit]
    repeat_map = load_repeat_map(args.repeat_map_json)
    train_records, repeat_manifest = apply_record_repeats(
        validated_records,
        default_repeat=args.sample_repeat,
        repeat_map=repeat_map,
        repeat_field=args.repeat_field,
    )
    if not train_records:
        raise RuntimeError("no usable DPO records loaded")

    video_index = build_video_index(args.video_dir)
    if not video_index:
        raise RuntimeError(f"no videos found under {args.video_dir}")
    print(
        f"[DATA] raw={len(raw_records)} validated={len(validated_records)} "
        f"effective={len(train_records)} indexed_videos={len(set(video_index.values()))}",
        flush=True,
    )

    run_manifest = jsonable_config(args)
    run_manifest["continuation_semantics"] = {
        "mode": "adapter_weights_only" if args.init_adapter else "new_lora_adapter",
        "optimizer_state_restored": False,
        "scheduler_state_restored": False,
        "global_step_restored": False,
    }
    (args.output_dir / "run_args.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "dpo_schema_manifest.json").write_text(
        json.dumps(
            {
                "raw_records": len(raw_records),
                "validated_records": len(validated_records),
                "skipped_schema_count": len(skipped_schema),
                "skipped_schema": skipped_schema[:200],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "oversampling_manifest.json").write_text(
        json.dumps(repeat_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.write_repeated_train_records:
        with (args.output_dir / "train_records.jsonl").open("w", encoding="utf-8") as handle:
            for row in train_records:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output_dir / "run_notes.md").write_text(
        "\n".join(
            [
                "# MiniCPM-o-4.5 LoRA DPO",
                "",
                f"- Created: {datetime.now().isoformat(timespec='seconds')}",
                f"- Training source: `{args.train_json}`",
                f"- Base model: `{args.base_model}`",
                f"- Initialization adapter: `{args.init_adapter}`",
                "- `init_adapter` loads adapter weights only; optimizer and scheduler are new.",
                "- Reference log probabilities use the base model with the adapter disabled.",
                f"- Video sampling: {args.fps} fps, cap {args.max_frames} frames, max side {args.max_side}, no padding.",
                f"- DPO beta: {args.beta}; normalization: {args.logprob_normalization}; SFT weight: {args.sft_loss_weight}.",
                "- Final adapter is not merged into the base model.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    processor = AutoProcessor.from_pretrained(str(args.base_model), trust_remote_code=True)
    model = AutoModel.from_pretrained(
        str(args.base_model),
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        init_vision=True,
        init_audio=False,
        init_tts=False,
    )
    patch_vision_only_training(model)
    model = configure_lora(model, args)
    write_trainable_report(model, args.output_dir)

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        # Do not call enable_input_require_grads(): MiniCPM mutates vision
        # embeddings in-place and that call produces a leaf-view error.
        print("[GC] enabled without enable_input_require_grads", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    dataset = MiniCPMDPODataset(
        train_records,
        video_index,
        fps=args.fps,
        max_frames=args.max_frames,
        max_side=args.max_side,
        sample_strategy=args.sample_strategy,
        skipped_manifest=args.output_dir / "skipped_video_records.json",
    )
    if len(dataset) == 0:
        raise RuntimeError("all DPO records were skipped by the video resolver")
    collator = MiniCPMBatchBuilder(
        processor=processor,
        cutoff_len=args.cutoff_len,
        max_slice_nums=args.max_slice_nums,
        use_image_id=args.use_image_id,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
    )

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("no trainable parameters after LoRA configuration")
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = max(
        1,
        math.ceil(len(loader) / args.gradient_accumulation_steps),
    )
    total_updates = (
        args.max_steps
        if args.max_steps > 0
        else max(1, math.ceil(updates_per_epoch * args.epochs))
    )
    warmup_steps = int(total_updates * args.warmup_ratio)
    scheduler = build_scheduler(
        optimizer,
        args.lr_scheduler_type,
        warmup_steps,
        total_updates,
    )
    print(
        f"[STEPS] updates_per_epoch={updates_per_epoch} total_updates={total_updates} "
        f"warmup_steps={warmup_steps}",
        flush=True,
    )

    metrics_path = args.output_dir / "train_metrics.jsonl"
    audit_path = args.output_dir / "batch_audit.jsonl"
    global_step = 0
    accumulated_micro_steps = 0
    optimizer.zero_grad(set_to_none=True)
    epoch_count = max(1, math.ceil(args.epochs)) if args.max_steps <= 0 else max(1, math.ceil(total_updates / updates_per_epoch))

    for epoch_index in range(epoch_count):
        progress = tqdm(loader, desc=f"epoch {epoch_index + 1}/{epoch_count}")
        for batch_index, batch in enumerate(progress, start=1):
            metadata = batch.pop("metadata", None)
            loss, metrics = dpo_step_loss(
                model,
                batch,
                device,
                beta=args.beta,
                normalization=args.logprob_normalization,
                sft_weight=args.sft_loss_weight,
            )
            (loss / args.gradient_accumulation_steps).backward()
            accumulated_micro_steps += 1
            is_epoch_tail = batch_index == len(loader)
            should_update = (
                accumulated_micro_steps >= args.gradient_accumulation_steps
                or is_epoch_tail
            )
            if not should_update:
                continue

            if accumulated_micro_steps < args.gradient_accumulation_steps:
                correction = args.gradient_accumulation_steps / accumulated_micro_steps
                for parameter in trainable_parameters:
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
            torch.nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accumulated_micro_steps = 0
            global_step += 1
            metrics.update(
                {
                    "global_step": global_step,
                    "epoch": epoch_index + 1,
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                }
            )
            if global_step % max(1, args.logging_steps) == 0:
                append_jsonl(metrics_path, metrics)
                progress.set_postfix(
                    loss=f"{metrics['loss']:.4f}",
                    dpo=f"{metrics['dpo_loss']:.4f}",
                    step=global_step,
                )
            if metadata and global_step <= args.audit_first_updates:
                for item in metadata:
                    append_jsonl(audit_path, {"global_step": global_step, **item})
            if args.save_steps > 0 and global_step % args.save_steps == 0:
                save_adapter(model, processor, args.output_dir, f"adapter_step_{global_step}")
                prune_adapter_checkpoints(args.output_dir, args.save_total_limit)
            if global_step >= total_updates:
                break
        if global_step >= total_updates:
            break

    if global_step != total_updates:
        raise RuntimeError(f"training ended at step {global_step}, expected {total_updates}")
    save_adapter(model, processor, args.output_dir, "final_adapter")
    print("[DONE] MiniCPM-o-4.5 frame-aligned LoRA DPO training finished", flush=True)


if __name__ == "__main__":
    main()
