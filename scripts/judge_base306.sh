#!/usr/bin/env bash
set -euo pipefail

python -m evaluation.unified_reeval_cli \
  --input-dir outputs/inference/qwen8b_base306 \
  --annotation-json data/annotations/vcif_eval_base_306.json \
  --output-dir outputs/evaluation/qwen8b_base306 \
  --video-dir videos/eval \
  --judge-model "${VCIF_JUDGE_MODEL:-gpt-5}" \
  --base-url "${OPENAI_BASE_URL:-}" \
  --api-key-env OPENAI_API_KEY \
  --workers "${VCIF_JUDGE_WORKERS:-10}" \
  --fps 0.5 \
  --max-side 1080 \
  --max-frames 120
