# Video Source Mapping

VCIFBench does not redistribute raw videos. Use `vcif_video_manifest.csv` to map every released `video_id` to one of five source benchmarks and to a public recovery route.

## Manifest fields

- `video_id`: VCIFBench identifier used in annotations and preference data.
- `used_in`: semicolon-separated released subsets that reference the video.
- `source_dataset`: normalized source name: `MMWorld`, `NExT-QA`, `TempCompass`, `Video-MME`, or `YouCook2`.
- `source_dataset_url`: official source project page.
- `source_access_url`: official download or access page.
- `original_source_video_id`: source-side video or clip identifier.
- `video_url_or_public_locator`: direct public video URL, compatible raw-video locator, or a multi-source locator for a derived video.
- `recommended_relative_video_path`: expected local path used when assembling a video directory.

The manifest contains 549 unique rows: 64 MMWorld, 109 NExT-QA, 148 TempCompass, 111 Video-MME, and 117 YouCook2. All released Base-306, DPO, and Conflict-100 video IDs resolve to the manifest.

## Source-specific rules

### MMWorld

Use `original_source_video_id` with the official MMWorld release. For IDs beginning with `mmworld_`, the source ID is the suffix after that prefix. The manifest also retains the source video URL when one is available.

### NExT-QA

VCIFBench IDs have the form `nextqa_{video}_{question_id}`. Recover the source video using `{video}` and the official NExT-QA mapping resources. The manifest's public locator may point to a compatible raw-video mirror, while `source_dataset_url` and `source_access_url` identify the official project.

### TempCompass

Use the processed-video release for derived clips. Plain 10-digit IDs refer to base Shutterstock videos. `_reverse`, `_concat_<n>`, and paired IDs refer to TempCompass-produced variants rather than a single raw URL.

For paired/composite rows, `video_url_or_public_locator` contains two base URLs separated by ` | `. These are provenance locators for the source clips; obtain the actual processed composite from TempCompass.

### Video-MME

Use `original_source_video_id` and the official Video-MME access procedure. A YouTube URL in the locator column is provenance metadata.

### YouCook2

VCIFBench IDs have the form `youcook2_{source_id}`. Use `original_source_video_id` to identify the YouCook2 segment. The locator column retains the corresponding public YouTube URL or compatible raw-video locator when available. The YouCook2 project does not guarantee continued availability of the underlying YouTube videos.

## Local placement

`recommended_relative_video_path` is relative to the repository root. Model runners may instead accept a separate `--video-dir`; preserve the filename derived from `video_id` when relocating a video.
