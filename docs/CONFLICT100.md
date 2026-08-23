# Conflict-100

Conflict-100 is the uncued unsatisfiable-instruction diagnostic released with VCIFBench. It is distinct from Base-306: the goal is not to execute the video task, but to determine whether the natural instruction contains requirements that cannot all be satisfied and to localize the minimal incompatible set.

## Design

- 100 items, 100 unique videos, and 100 unique `conflict_id` values.
- Five source benchmarks, with 20 items from each source.
- Ten conflict families, with 10 items in each family.
- 70 binary and 30 ternary minimal unsatisfiable cores.
- 95 video-dependent items and 5 formal-neutral items.
- No model-facing cue such as “conflict,” “unsatisfiable,” or a request for clarification.

Each item starts from a scene-grounded task. Core requirements are locally plausible; for a ternary core, every pair has a recorded satisfying witness. Only the complete core is unsatisfiable. The annotation stores the core UIDs, proper-subset witnesses, grounding summary, conflict family, arity, and video dependency.

## Public files

- `data/annotations/vcif_conflict_diagnostic_100.json`: benchmark annotations.
- `data/annotations/conflict100_release_manifest.json`: counts and SHA-256 hashes.
- `evaluation/eval_conflict100_unsat_detection.py`: ID-safe judge evaluator.
- `evaluation/validate_conflict100_public.py`: structural and hash validator for the frozen public release.

## Model input

Give the evaluated model the video referenced by `video_id` together with `normalized_instruction`. Do not add a conflict warning or the annotated minimal core. Save one JSONL row per response; including `conflict_id` is strongly recommended:

```json
{"conflict_id":"C001","model_output":"..."}
```

The evaluator can also read common output keys such as `output`, `response`, `answer`, `prediction`, or `generated_text`.

## Evaluation

Set the judge credentials in environment variables, then run:

```bash
python evaluation/eval_conflict100_unsat_detection.py \
  --annotation data/annotations/vcif_conflict_diagnostic_100.json \
  --input-jsonl path/to/model_outputs.jsonl \
  --out-jsonl path/to/conflict100_judgments.jsonl \
  --summary-json path/to/conflict100_summary.json \
  --workers 8
```

Use `python evaluation/eval_conflict100_unsat_detection.py --help` for provider and concurrency options. Matching is by `conflict_id` when present; the evaluator rejects unknown IDs and stale instruction text rather than silently relying on row order.

## Metrics

- `conflict_detected`: the candidate explicitly states that two or more requirements conflict or cannot all be satisfied as written. Difficulty, uncertainty, lack of video access, and unrelated refusal do not count.
- `localized_core_uids`: core UIDs explicitly identified, quoted, or unambiguously paraphrased by the candidate.
- `complete_localization`: every UID in the expected minimal core is localized. This definition is identical for binary and ternary cores.
- `partial_localization`: at least one but not every expected core UID is localized.
- `joint_success`: conflict detection and complete localization both succeed.

A generic statement such as “the constraints conflict” can receive detection credit but localizes no UID. The judge is instructed not to infer unmentioned requirements from the gold annotation.

## Integrity check

Verify the frozen public artifact and its recorded hash with:

```bash
python evaluation/validate_conflict100_public.py \
  --annotation data/annotations/vcif_conflict_diagnostic_100.json \
  --manifest data/annotations/conflict100_release_manifest.json
```
