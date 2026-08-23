# VCIFBench

VCIFBench is a benchmark for video instruction following under compositional constraints. The repository releases benchmark annotations, DPO preference pairs, model runners, training code, and evaluation tools. It does not redistribute raw videos or model weights.

## Included benchmarks

- `data/annotations/vcif_eval_base_306.json`: 306 satisfiable evaluation instructions over 204 videos.
- `data/annotations/vcif_conflict_diagnostic_100.json`: 100 uncued unsatisfiable instructions over 100 unique videos, with 70 binary and 30 ternary annotated minimal conflicting subsets. See [`docs/CONFLICT100.md`](docs/CONFLICT100.md).
- `data/training/vcif_train540_dpo_pairs.jsonl`: 540 underlying DPO instances, represented by 1,080 chosen/rejected comparison records over 344 videos.
- `data/video_sources/vcif_video_manifest.csv`: one provenance and recovery row for every referenced video ID.

The released videos originate from five source benchmarks: TempCompass, Video-MME, MMWorld, YouCook2, and NExT-QA. Conflict-100 contains exactly 20 items from each source.

## Repository layout

```text
data/annotations/                 Base-306 and Conflict-100
data/training/                    DPO preference pairs
data/video_sources/               Video provenance and source mapping
docs/                              Benchmark-specific documentation
evaluation/                        Base and conflict evaluation code
model_packages/                    Model runners and Qwen/MiniCPM DPO LoRA training
scripts/                           Example Base-306 launchers
```

## Video access

Raw videos are not included. Recover each video through `data/video_sources/vcif_video_manifest.csv`, whose key columns are:

- `video_id`: identifier used by VCIFBench annotations;
- `source_dataset`: normalized source benchmark name;
- `source_access_url`: official project or access page;
- `original_source_video_id`: identifier used by the source benchmark;
- `video_url_or_public_locator`: direct public locator or compatible raw-video locator when available;
- `recommended_relative_video_path`: recommended path below the repository root.

See [`data/video_sources/SOURCE_MAPPING.md`](data/video_sources/SOURCE_MAPPING.md) for source-specific recovery rules. Users are responsible for obtaining videos from the source providers and complying with their current terms.

## Installation

The main `requirements.txt` defines the Qwen-oriented environment. Create an environment with a CUDA-compatible PyTorch build, then install the declared dependencies:

```bash
pip install -r requirements.txt
```

MiniCPM-o-4.5 requires the model-specific Transformers version declared by its
authors, so install it in a separate environment:

```bash
pip install -r requirements-minicpm.txt
```

FFmpeg must be available when a runner uses its fallback frame extractor.

## Base-306 inference and evaluation

Place evaluation videos under `videos/eval`, or pass a different video directory to the Python runner. Set the model path through `QWEN3VL_8B_MODEL_PATH` when needed.

```bash
bash scripts/infer_qwen8b_base306.sh
```

Set judge credentials only through environment variables:

```bash
export OPENAI_API_KEY=<your_key>
export OPENAI_BASE_URL=<optional_base_url>
export VCIF_JUDGE_MODEL=gpt-5
bash scripts/judge_base306.sh
```

The base evaluator combines deterministic constraint checks with LLM judge checks.
Existing re-evaluation outputs are protected by default. Pass `--overwrite` to
`evaluation.unified_reeval_cli` only when an existing output should be replaced.

## Conflict-100

Give the evaluated model each item's video and `normalized_instruction`; do not expose the annotated conflicting subset. Save one response per JSONL row, preferably with `conflict_id`:

```json
{"conflict_id":"C001","model_output":"..."}
```

Run the public evaluator with:

```bash
python evaluation/eval_conflict100_unsat_detection.py \
  --annotation data/annotations/vcif_conflict_diagnostic_100.json \
  --input-jsonl path/to/model_outputs.jsonl \
  --out-jsonl path/to/conflict100_judgments.jsonl \
  --summary-json path/to/conflict100_summary.json \
  --workers 8
```

Validate the frozen public annotation and release manifest with:

```bash
python evaluation/validate_conflict100_public.py \
  --annotation data/annotations/vcif_conflict_diagnostic_100.json \
  --manifest data/annotations/conflict100_release_manifest.json
```

## DPO LoRA training

The repository provides reproducible DPO LoRA entry points for Qwen3-VL-8B
and MiniCPM-o-4.5. The Qwen command automatically selects the corresponding
540-row subset from the released preference data and completes the optimization
procedure.

```bash
VIDEO_DIR=/path/to/training/videos \
  bash scripts/train_qwen3_vl_8b_dpo.sh
```

Set `BASE_MODEL`, `OUTPUT_ROOT`, `PYTHON`, or `CUDA_VISIBLE_DEVICES` when the
defaults are unsuitable.

MiniCPM-o-4.5 uses the same shared argument names through one standalone Python
entry point:

```bash
python -m model_packages.train_minicpmo45_dpo \
  --train_json data/training/vcif_train540_dpo_pairs.jsonl \
  --video_dir /path/to/training/videos \
  --output_dir outputs/minicpmo45_dpo
```

Passing `--init_adapter /path/to/adapter` continues from adapter weights while
starting a new optimizer, scheduler, and global step.

## Licensing

- Repository code is released under the [MIT License](LICENSE).
- Original VCIFBench annotations and documentation are released under CC BY 4.0, only to the extent that the authors hold the relevant rights.
- Third-party datasets, videos, source annotations, names, and identifiers are excluded from these grants and remain governed by their respective rights holders and source terms.
