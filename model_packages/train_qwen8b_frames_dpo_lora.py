# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

from peft import LoraConfig, PeftModel, get_peft_model

from model_packages.train_qwen8b_frames_lora import (
    SaveAdapterCallback,
    build_video_index,
    choose_attention_impl,
    default_lora_targets,
    is_main_process,
    load_records,
    local_rank,
    log_main,
    release_memory,
    resolve_video_path,
    split_train_eval_records,
    video_to_pil_frames,
)


def clean_prompt_text(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("<video>"):
        text = text[len("<video>") :].lstrip()
    return text


def get_pair_prompt(record: Dict[str, Any]) -> str:
    return clean_prompt_text(
        record.get("normalized_instruction")
        or record.get("instruction")
        or record.get("prompt")
        or ""
    )


def get_chosen(record: Dict[str, Any]) -> str:
    return (record.get("chosen") or record.get("chosen_answer") or "").strip()


def get_rejected(record: Dict[str, Any]) -> str:
    return (record.get("rejected") or record.get("rejected_answer") or "").strip()


def validate_dpo_records(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for idx, row in enumerate(records):
        prompt = get_pair_prompt(row)
        chosen = get_chosen(row)
        rejected = get_rejected(row)
        reason = None
        if not prompt:
            reason = "missing_prompt"
        elif not chosen:
            reason = "missing_chosen"
        elif not rejected:
            reason = "missing_rejected"
        elif chosen.strip() == rejected.strip():
            reason = "chosen_equals_rejected"
        if reason:
            skipped.append({"idx": idx, "id": row.get("id", ""), "video_id": row.get("video_id", ""), "reason": reason})
        else:
            kept.append(row)
    return kept, skipped


def load_repeat_map(path: Optional[str]) -> Dict[str, int]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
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
        raise ValueError("--sample_repeat must be >= 1")
    repeated: List[Dict[str, Any]] = []
    repeat_hist: Dict[int, int] = {}
    missing_key = 0
    for row in records:
        key_value = row.get(repeat_field)
        if key_value is None or str(key_value) == "":
            repeat = default_repeat
            missing_key += 1
        else:
            repeat = repeat_map.get(str(key_value), default_repeat)
        repeat_hist[repeat] = repeat_hist.get(repeat, 0) + 1
        for copy_idx in range(repeat):
            if copy_idx == 0:
                repeated.append(row)
            else:
                item = dict(row)
                item["_repeat_copy_idx"] = copy_idx
                item["_repeat_field"] = repeat_field
                repeated.append(item)
    manifest = {
        "repeat_field": repeat_field,
        "default_repeat": default_repeat,
        "repeat_map_entries": len(repeat_map),
        "base_train_records": len(records),
        "effective_train_records": len(repeated),
        "repeat_histogram": {str(k): v for k, v in sorted(repeat_hist.items())},
        "missing_repeat_key_records": missing_key,
    }
    return repeated, manifest


class FrameAlignedDPODataset(Dataset):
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
            video_path = resolve_video_path(row, video_index)
            if video_path is None:
                skipped.append({"idx": idx, "id": row.get("id", ""), "video_id": row.get("video_id", ""), "reason": "video_not_found"})
                continue
            self.records.append((row, video_path))

        if skipped_manifest and is_main_process():
            skipped_manifest.parent.mkdir(parents=True, exist_ok=True)
            skipped_manifest.write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")
        log_main(f"[DATA] usable dpo records={len(self.records)} skipped_video={len(skipped)}")

    def __len__(self) -> int:
        return len(self.records)

    def _encode_answer(self, frames: List[Any], prompt: str, answer: str) -> Dict[str, Any]:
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

        out: Dict[str, Any] = {"input_ids": input_ids, "labels": labels}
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
        prompt = get_pair_prompt(row)
        chosen = get_chosen(row)
        rejected = get_rejected(row)
        frames = video_to_pil_frames(video_path, self.fps, self.max_frames, self.max_side, self.sample_strategy)
        chosen_inputs = self._encode_answer(frames, prompt, chosen)
        rejected_inputs = self._encode_answer(frames, prompt, rejected)
        return {
            "chosen": chosen_inputs,
            "rejected": rejected_inputs,
            "pair_id": row.get("id", ""),
            "video_id": row.get("video_id", ""),
            "target_constraint_ids": row.get("target_constraint_ids", []),
        }


@dataclass
class DPOFrameCollator:
    processor: AutoProcessor

    def _pad_side(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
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
        }
        for key in vision_keys:
            values = [feature[key] for feature in features]
            try:
                batch[key] = torch.cat(values, dim=0)
            except Exception:
                batch[key] = values
        return batch

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        chosen = self._pad_side([feature["chosen"] for feature in features])
        rejected = self._pad_side([feature["rejected"] for feature in features])
        out: Dict[str, Any] = {}
        for prefix, side in (("chosen", chosen), ("rejected", rejected)):
            for key, value in side.items():
                out[f"{prefix}_{key}"] = value
        return out


def build_policy_model(args: argparse.Namespace) -> Qwen3VLForConditionalGeneration:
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
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        log_main(f"[LORA] initialized from adapter: {args.init_adapter}")
    else:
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
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.output_dir) / "trainable_parameters.txt").write_text("\n".join(trainable) + "\n", encoding="utf-8")
        log_main(f"[LORA] trainable parameter tensors={len(trainable)}")
    return model


def build_reference_model(args: argparse.Namespace) -> Qwen3VLForConditionalGeneration:
    attn_impl = choose_attention_impl(args.attn_implementation)
    device = None
    if local_rank() >= 0 and torch.cuda.is_available():
        device = torch.device("cuda", local_rank())
        torch.cuda.set_device(local_rank())
    elif torch.cuda.is_available():
        device = torch.device("cuda", 0)
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if args.bf16 else "auto",
        "attn_implementation": attn_impl,
    }
    try:
        ref = Qwen3VLForConditionalGeneration.from_pretrained(args.base_model, **load_kwargs)
    except Exception as exc:
        if attn_impl == "flash_attention_2":
            log_main(f"[WARN] ref flash_attention_2 failed, retrying with sdpa: {exc}")
            load_kwargs["attn_implementation"] = "sdpa"
            ref = Qwen3VLForConditionalGeneration.from_pretrained(args.base_model, **load_kwargs)
        else:
            raise
    if device is not None:
        ref.to(device)
    ref.config.use_cache = False
    ref.eval()
    for param in ref.parameters():
        param.requires_grad_(False)
    return ref


def split_prefixed_inputs(inputs: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    needle = f"{prefix}_"
    return {key[len(needle) :]: value for key, value in inputs.items() if key.startswith(needle)}


def sequence_logps(logits: torch.Tensor, labels: torch.Tensor, normalization: str) -> Tuple[torch.Tensor, torch.Tensor]:
    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:]
    mask = shift_labels.ne(-100)
    safe_labels = shift_labels.masked_fill(~mask, 0)
    token_logps = torch.gather(F.log_softmax(shift_logits.float(), dim=-1), dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logps = token_logps * mask
    lengths = mask.sum(dim=-1).clamp_min(1)
    summed = token_logps.sum(dim=-1)
    if normalization == "avg":
        return summed / lengths.to(summed.dtype), lengths
    if normalization == "sum":
        return summed, lengths
    raise ValueError(f"unknown logprob normalization: {normalization}")


class FrameDPOTrainer(Trainer):
    def __init__(self, *args, ref_model=None, beta: float = 0.05, logprob_normalization: str = "avg", sft_loss_weight: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.ref_model = ref_model
        self.beta = float(beta)
        self.logprob_normalization = logprob_normalization
        self.sft_loss_weight = float(sft_loss_weight)

    def _logps_for_side(self, model, side_inputs: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        labels = side_inputs.pop("labels")
        outputs = model(**side_inputs)
        logps, lengths = sequence_logps(outputs.logits, labels, self.logprob_normalization)
        side_inputs["labels"] = labels
        return logps, lengths, outputs

    def _reference_logps_for_side(self, model, side_inputs: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.ref_model is not None:
            logps, lengths, _ = self._logps_for_side(self.ref_model, side_inputs)
            return logps, lengths
        peft_model = model.module if hasattr(model, "module") else model
        if not hasattr(peft_model, "disable_adapter"):
            raise RuntimeError("reference model is not provided and policy model does not support disable_adapter()")
        with peft_model.disable_adapter():
            logps, lengths, _ = self._logps_for_side(model, side_inputs)
        return logps, lengths

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        chosen = split_prefixed_inputs(inputs, "chosen")
        rejected = split_prefixed_inputs(inputs, "rejected")
        chosen_labels = chosen["labels"]

        policy_chosen_logps, chosen_lengths, chosen_outputs = self._logps_for_side(model, chosen)
        policy_rejected_logps, rejected_lengths, _ = self._logps_for_side(model, rejected)

        with torch.no_grad():
            ref_chosen = split_prefixed_inputs(inputs, "chosen")
            ref_rejected = split_prefixed_inputs(inputs, "rejected")
            ref_chosen_logps, _ = self._reference_logps_for_side(model, ref_chosen)
            ref_rejected_logps, _ = self._reference_logps_for_side(model, ref_rejected)

        policy_margin = policy_chosen_logps - policy_rejected_logps
        ref_margin = ref_chosen_logps - ref_rejected_logps
        logits = self.beta * (policy_margin - ref_margin)
        dpo_loss = -F.logsigmoid(logits).mean()

        loss = dpo_loss
        if self.sft_loss_weight > 0:
            shift_logits = chosen_outputs.logits[..., :-1, :]
            shift_labels = chosen_labels[..., 1:]
            sft_loss = F.cross_entropy(
                shift_logits.float().reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="mean",
            )
            loss = loss + self.sft_loss_weight * sft_loss

        if model.training and self.state.global_step % max(1, self.args.logging_steps) == 0:
            self.log(
                {
                    "dpo_loss": float(dpo_loss.detach().cpu()),
                    "reward_accuracy": float((logits.detach() > 0).float().mean().cpu()),
                    "policy_margin": float(policy_margin.detach().mean().cpu()),
                    "ref_margin": float(ref_margin.detach().mean().cpu()),
                    "chosen_len": float(chosen_lengths.float().mean().cpu()),
                    "rejected_len": float(rejected_lengths.float().mean().cpu()),
                }
            )
        return (loss, chosen_outputs) if return_outputs else loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", default="data/training/vcif_train540_dpo_pairs.jsonl")
    parser.add_argument("--video_dir", default="videos/train")
    parser.add_argument("--base_model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--output_dir", default="outputs/qwen8b_dpo_lora")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-7)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.10)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--logging_steps", type=int, default=2)
    parser.add_argument("--save_total_limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--attn_implementation", default="auto", choices=["auto", "sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max_frames", type=int, default=120)
    parser.add_argument("--max_side", type=int, default=1080)
    parser.add_argument("--sample_strategy", default="fps", choices=["fps", "uniform"])
    parser.add_argument("--cutoff_len", type=int, default=None)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_targets", default=None)
    parser.add_argument("--init_adapter", default=None)
    parser.add_argument("--include_deepstack_merger", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--validation_split", type=float, default=0.0)
    parser.add_argument("--split_by_video_id", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sample_repeat", type=int, default=1)
    parser.add_argument("--repeat_map_json", default=None)
    parser.add_argument("--repeat_field", default="sample_id")
    parser.add_argument("--write_repeated_train_records", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--checkpoint_quarters", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--logprob_normalization", default="avg", choices=["avg", "sum"])
    parser.add_argument("--sft_loss_weight", type=float, default=0.05)
    parser.add_argument("--separate_ref_model", action="store_true")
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
            "\n".join(
                [
                    "# Qwen8B frame-aligned LoRA DPO training",
                    "",
                    "- Input layout: prompt text first, then extracted image frames.",
                    "- Pairwise objective: chosen answer preferred over rejected answer.",
                    f"- DPO beta: {args.beta}.",
                    f"- Log-probability normalization: {args.logprob_normalization}.",
                    f"- Auxiliary chosen-answer SFT loss weight: {args.sft_loss_weight}.",
                    f"- Frame sampling strategy: {args.sample_strategy}, fps={args.fps}, max_frames={args.max_frames}, max_side={args.max_side}.",
                    f"- Training record repeat: default={args.sample_repeat}, repeat_field={args.repeat_field}, repeat_map={args.repeat_map_json}.",
                    f"- Write repeated train records: {args.write_repeated_train_records}.",
                    f"- Include deepstack merger LoRA: {args.include_deepstack_merger}.",
                    "- Vision backbone blocks are not directly targeted.",
                    f"- Created at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    processor.tokenizer.padding_side = "right"
    records_raw = load_records(Path(args.train_json))
    records, skipped_schema = validate_dpo_records(records_raw)
    if is_main_process():
        (output_dir / "dpo_schema_manifest.json").write_text(
            json.dumps(
                {"raw_records": len(records_raw), "kept_records": len(records), "skipped_records": len(skipped_schema), "skipped": skipped_schema},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    if not records:
        raise RuntimeError(f"no usable DPO records loaded from {args.train_json}")
    video_index = build_video_index(Path(args.video_dir))
    if not video_index:
        raise RuntimeError(f"no videos found under {args.video_dir}")
    train_records_base, eval_records = split_train_eval_records(records, args.validation_split, args.seed, args.split_by_video_id)
    repeat_map = load_repeat_map(args.repeat_map_json)
    train_records, repeat_manifest = apply_record_repeats(
        train_records_base,
        default_repeat=args.sample_repeat,
        repeat_map=repeat_map,
        repeat_field=args.repeat_field,
    )
    if is_main_process():
        (output_dir / "train_records_base.json").write_text(json.dumps(train_records_base, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "train_records.json").write_text(json.dumps(train_records_base, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.write_repeated_train_records:
            (output_dir / "train_records_effective_repeated.json").write_text(
                json.dumps(train_records, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        (output_dir / "validation_records.json").write_text(json.dumps(eval_records, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "oversampling_manifest.json").write_text(
            json.dumps(repeat_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output_dir / "split_manifest.json").write_text(
            json.dumps(
                {
                    "source": str(args.train_json),
                    "raw_records": len(records_raw),
                    "usable_records": len(records),
                    "base_train_records": len(train_records_base),
                    "effective_train_records": len(train_records),
                    "eval_records": len(eval_records),
                    "validation_split": args.validation_split,
                    "split_by_video_id": args.split_by_video_id,
                    "sample_repeat": args.sample_repeat,
                    "repeat_map_json": args.repeat_map_json,
                    "repeat_field": args.repeat_field,
                    "repeat_manifest": repeat_manifest,
                    "seed": args.seed,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    log_main(
        "[DATA] "
        f"raw_records={len(records_raw)} usable_records={len(records)} "
        f"base_train_records={len(train_records_base)} effective_train_records={len(train_records)} "
        f"eval_records={len(eval_records)} indexed_videos={len(video_index)} "
        f"sample_repeat={args.sample_repeat} repeat_map_entries={len(repeat_map)}"
    )

    dataset = FrameAlignedDPODataset(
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
        raise RuntimeError("all DPO records were skipped")

    policy_model = build_policy_model(args)
    ref_model = build_reference_model(args) if args.separate_ref_model else None
    collator = DPOFrameCollator(processor)
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    updates_per_epoch = max(
        1,
        math.ceil(len(dataset) / max(1, world_size * args.per_device_train_batch_size * args.gradient_accumulation_steps)),
    )
    planned_steps = args.max_steps if args.max_steps and args.max_steps > 0 else max(1, math.ceil(updates_per_epoch * args.epochs))
    quarter_interval = max(1, planned_steps // max(1, args.checkpoint_quarters))
    save_steps = args.save_steps or quarter_interval
    log_main(f"[STEPS] world_size={world_size} updates_per_epoch={updates_per_epoch} planned_steps={planned_steps} save_steps={save_steps}")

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
        eval_strategy="no",
        bf16=args.bf16,
        fp16=False,
        remove_unused_columns=False,
        report_to=[],
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        gradient_checkpointing=args.gradient_checkpointing,
        ddp_find_unused_parameters=False,
    )
    trainer = FrameDPOTrainer(
        model=policy_model,
        ref_model=ref_model,
        beta=args.beta,
        logprob_normalization=args.logprob_normalization,
        sft_loss_weight=args.sft_loss_weight,
        args=training_args,
        train_dataset=dataset,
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

    del trainer, policy_model, ref_model, dataset, collator, processor
    release_memory("after dpo training")
    log_main("[DONE] qwen8b frame-aligned lora dpo training finished")


if __name__ == "__main__":
    main()
