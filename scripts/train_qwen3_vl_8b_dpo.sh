#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
VIDEO_DIR="${VIDEO_DIR:-videos/train}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/qwen3_vl_8b_dpo}"
PAIR_JSON="data/training/vcif_train540_dpo_pairs.jsonl"
TRAIN_JSON="${OUTPUT_ROOT}/qwen8_historical_clean540.jsonl"
INITIAL_DIR="${OUTPUT_ROOT}/initial"
CONTINUATION_DIR="${OUTPUT_ROOT}/continued"

if [[ ! -f "${PAIR_JSON}" ]]; then
  echo "Missing training data: ${PAIR_JSON}" >&2
  exit 1
fi

if [[ ! -d "${VIDEO_DIR}" ]]; then
  echo "Missing video directory: ${VIDEO_DIR}" >&2
  echo "Set VIDEO_DIR to the directory containing the training videos." >&2
  exit 1
fi

if [[ -e "${INITIAL_DIR}" || -e "${CONTINUATION_DIR}" ]]; then
  echo "Refusing to overwrite an existing training run under ${OUTPUT_ROOT}." >&2
  echo "Set OUTPUT_ROOT to a new directory or move the existing run." >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}"

"${PYTHON}" - "${PAIR_JSON}" "${TRAIN_JSON}" <<'PY'
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
rows = []

with source.open("r", encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("sample_id", "")).startswith("v65_cleanv1_"):
            rows.append(row)

source_ids = {row.get("source_id") for row in rows}
if len(rows) != 540 or len(source_ids) != 540:
    raise RuntimeError(
        f"Expected 540 selected rows and source IDs, found "
        f"{len(rows)} rows and {len(source_ids)} source IDs."
    )

with destination.open("w", encoding="utf-8", newline="\n") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"Prepared {len(rows)} training pairs at {destination}")
PY

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

COMMON_ARGS=(
  --train_json "${TRAIN_JSON}"
  --video_dir "${VIDEO_DIR}"
  --base_model "${BASE_MODEL}"
  --epochs 1
  --max_steps 80
  --per_device_train_batch_size 1
  --gradient_accumulation_steps 8
  --weight_decay 0.0
  --warmup_ratio 0.08
  --lr_scheduler_type cosine
  --seed 42
  --bf16
  --gradient_checkpointing
  --attn_implementation auto
  --fps 0.5
  --max_frames 120
  --max_side 448
  --sample_strategy fps
  --lora_r 8
  --lora_alpha 16
  --lora_dropout 0.05
  --lora_targets q_proj,k_proj,v_proj,o_proj
  --no-include_deepstack_merger
  --validation_split 0.0
  --split_by_video_id
  --checkpoint_quarters 10
  --save_total_limit 12
  --logging_steps 1
  --beta 0.05
  --logprob_normalization avg
  --sft_loss_weight 0.25
)

echo "Starting DPO optimization with learning rate 1.5e-7"
"${PYTHON}" -m model_packages.train_qwen8b_frames_dpo_lora \
  "${COMMON_ARGS[@]}" \
  --learning_rate 1.5e-7 \
  --output_dir "${INITIAL_DIR}"

if [[ ! -d "${INITIAL_DIR}/final_adapter" ]]; then
  echo "The initial run did not produce ${INITIAL_DIR}/final_adapter." >&2
  exit 1
fi

echo "Continuing DPO optimization with learning rate 1e-7"
"${PYTHON}" -m model_packages.train_qwen8b_frames_dpo_lora \
  "${COMMON_ARGS[@]}" \
  --learning_rate 1e-7 \
  --init_adapter "${INITIAL_DIR}/final_adapter" \
  --output_dir "${CONTINUATION_DIR}"

if [[ ! -d "${CONTINUATION_DIR}/final_adapter" ]]; then
  echo "The continuation run did not produce ${CONTINUATION_DIR}/final_adapter." >&2
  exit 1
fi

echo "DPO training completed."
echo "Final adapter: ${CONTINUATION_DIR}/final_adapter"
