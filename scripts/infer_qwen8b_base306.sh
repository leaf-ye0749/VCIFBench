#!/usr/bin/env bash
set -euo pipefail

python -m model_packages.qwen8_frames_cli \
  --input-json data/annotations/vcif_eval_base_306.json \
  --video-dir videos/eval \
  --out-dir outputs/inference/qwen8b_base306 \
  --model-path "${QWEN3VL_8B_MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}" \
  --model-name qwen3vl8b \
  --fps 0.5 \
  --max-side 1080 \
  --max-frames 120 \
  --temperature 0.1
