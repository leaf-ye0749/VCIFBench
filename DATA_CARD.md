# VCIFBench Data Card

## Summary

VCIFBench evaluates video instruction following under compositional constraints. This release contains annotations, preference pairs, video provenance metadata, and evaluation code. It contains no raw videos or model weights.

## Released data

| File | Records | Unique videos | Purpose |
| --- | ---: | ---: | --- |
| `data/annotations/vcif_eval_base_306.json` | 306 | 204 | Satisfiable Base-306 evaluation |
| `data/annotations/vcif_conflict_diagnostic_100.json` | 100 | 100 | Uncued conflict detection and localization |
| `data/training/vcif_train540_dpo_pairs.jsonl` | 1,080 | 344 | Two chosen/rejected records for each of 540 underlying DPO instances |
| `data/video_sources/vcif_video_manifest.csv` | 549 | 549 | Video provenance and recovery metadata |

Conflict-100 contains 100 unique `conflict_id` values, 70 binary and 30 ternary minimal conflicting subsets, 95 video-dependent items, ten conflict families with ten items each, and five source benchmarks with 20 items each.

## Source coverage

The complete provenance manifest contains:

| Source benchmark | Unique video IDs |
| --- | ---: |
| MMWorld | 64 |
| NExT-QA | 109 |
| TempCompass | 148 |
| Video-MME | 111 |
| YouCook2 | 117 |

These counts describe the union of released Base-306, DPO, and Conflict-100 references. The subsets overlap, so the counts should not be added across benchmark files.

## Video distribution and provenance

Raw videos are not bundled. Every released video ID appears exactly once in `data/video_sources/vcif_video_manifest.csv`. The manifest provides a normalized source name, official source access page, source identifier, public locator when available, recommended local path, and a `used_in` field identifying the released VCIFBench subsets that reference the video.

Some public locators point to compatible mirrors because upstream benchmark videos can be distributed separately from their annotations. Such a locator does not replace the source benchmark's terms or establish a new license. Users must obtain and use every video under the applicable upstream conditions.

## DPO structure

Each JSONL row contains the same video-conditioned prompt for a `chosen` and `rejected` response, constraint annotations, task metadata, validation metadata, and a `video_id`. There are 1,080 rows representing 540 underlying `source_id` values. No validation or test instance is marked as a training instance by the released records.

The Qwen3-VL-8B DPO configuration is provided by
[`scripts/train_qwen3_vl_8b_dpo.sh`](scripts/train_qwen3_vl_8b_dpo.sh). The
standalone MiniCPM-o-4.5 entry point is
[`model_packages/train_minicpmo45_dpo.py`](model_packages/train_minicpmo45_dpo.py).

## Intended use

The data is intended for research on video instruction following, constraint compliance, preference optimization, and conflict recognition. Conflict-100 should be evaluated by providing only the video and model-facing instruction. Gold conflict annotations are evaluator-side metadata and must not be exposed to the evaluated model.

## Limitations

- Video availability can change because source providers or original hosts control access.
- Public URLs may become unavailable or region restricted.
- Automated judging can introduce model-dependent error; retain item-level judge outputs for audit.
- A model can fail Conflict-100 because of generation, video grounding, or conflict reasoning, so aggregate results should be interpreted with those distinctions in mind.

## Licenses

Code is MIT-licensed. Original VCIFBench annotations and documentation are released under CC BY 4.0 only to the extent licensable by the VCIFBench authors. No license in this repository covers third-party videos, source annotations, or other source-benchmark content, which remain governed by their respective rights holders and source terms.
