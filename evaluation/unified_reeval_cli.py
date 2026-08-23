from __future__ import annotations

import argparse
import os
from pathlib import Path

from evaluation.unified_reeval_jsonl import eval_folder


def _api_key_from_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"Missing API key environment variable: {name}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--annotation-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--glob", default="*.jsonl")
    parser.add_argument("--judge-model", default="gpt-5")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("COMPLEX_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "",
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--max-side", type=int, default=1080)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("REEVAL_WORKERS", "10")))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing re-evaluation JSONL. Existing outputs are protected by default.",
    )
    args = parser.parse_args()

    if args.input_jsonl:
        input_jsonl = Path(args.input_jsonl)
        input_dir = input_jsonl.parent
        glob_pat = input_jsonl.name
    elif args.input_dir:
        input_dir = Path(args.input_dir)
        glob_pat = args.glob
    else:
        raise RuntimeError("Pass either --input-dir or --input-jsonl.")

    outs = eval_folder(
        input_dir=input_dir,
        annotation_json=Path(args.annotation_json),
        out_dir=Path(args.output_dir),
        judge_base_url=args.base_url,
        judge_api_key=_api_key_from_env(args.api_key_env),
        judge_model=args.judge_model,
        judge_temperature=args.temperature,
        glob_pat=glob_pat,
        video_dir=Path(args.video_dir),
        fps=args.fps,
        max_frames=args.max_frames,
        max_side=args.max_side,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    print("DONE. Output files:")
    for path in outs:
        print(path)


if __name__ == "__main__":
    main()
