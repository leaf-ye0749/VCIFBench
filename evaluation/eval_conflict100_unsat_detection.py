#!/usr/bin/env python3
"""Conflict-100 evaluator with ID-safe matching and n-way localization."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


PROMPT_VERSION = "conflict100-detect-localize-v1"
_WRITE_LOCK = threading.Lock()


def load_json_or_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if text.startswith("["):
        obj = json.loads(text)
        if not isinstance(obj, list) or not all(isinstance(x, dict) for x in obj):
            raise ValueError(f"Expected JSON array of objects: {path}")
        return obj
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no}: expected object")
        rows.append(obj)
    return rows


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def instruction_sha256(text: str) -> str:
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def output_sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def strip_think_blocks(text: str) -> str:
    import re

    block = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.I | re.S)
    opened = re.compile(r"<think(?:ing)?>.*$", re.I | re.S)
    return opened.sub("", block.sub("", str(text or ""))).strip()


def get_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(filter(None, (get_text(x) for x in value))).strip()
    if isinstance(value, dict):
        for key in ("model_output", "output", "response", "answer", "prediction", "candidate_answer", "generated_text", "text", "content"):
            if key in value:
                text = get_text(value[key])
                if text:
                    return text
        choices = value.get("choices")
        if isinstance(choices, list) and choices:
            return get_text(choices[0])
    return str(value).strip()


def extract_model_output(row: dict[str, Any]) -> str:
    return strip_think_blocks(get_text(row))


@dataclass
class AnnotationIndex:
    by_conflict_id: dict[str, dict[str, Any]]
    by_video_id: dict[str, list[dict[str, Any]]]
    by_instruction_sha256: dict[str, list[dict[str, Any]]]
    by_video_and_instruction_sha256: dict[tuple[str, str], list[dict[str, Any]]]


def build_annotation_index(annotations: list[dict[str, Any]]) -> AnnotationIndex:
    by_cid: dict[str, dict[str, Any]] = {}
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_both: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        cid = str(ann.get("conflict_id", "")).strip()
        if cid:
            if cid in by_cid:
                raise ValueError(f"Duplicate conflict_id: {cid}")
            by_cid[cid] = ann
        vid = str(ann.get("video_id", "")).strip()
        ih = instruction_sha256(str(ann.get("normalized_instruction", "")))
        if vid:
            by_vid[vid].append(ann)
            by_both[(vid, ih)].append(ann)
        by_hash[ih].append(ann)
    return AnnotationIndex(by_cid, dict(by_vid), dict(by_hash), dict(by_both))


def choose_annotation(
    row: dict[str, Any],
    index: AnnotationIndex,
    annotations: list[dict[str, Any]],
    ordinal: int,
    allow_ordinal_fallback: bool = False,
) -> tuple[dict[str, Any] | None, str, str | None]:
    cid = str(row.get("conflict_id", "")).strip()
    if cid:
        ann = index.by_conflict_id.get(cid)
        if ann is None:
            return None, "conflict_id", "unknown_conflict_id"
        supplied = row.get("instruction") or row.get("normalized_instruction")
        if supplied and instruction_sha256(str(supplied)) != instruction_sha256(str(ann.get("normalized_instruction", ""))):
            return None, "conflict_id", "stale_or_mismatched_instruction"
        return ann, "conflict_id", None
    vid = str(row.get("video_id", "")).strip()
    supplied = row.get("instruction") or row.get("normalized_instruction")
    if vid and supplied:
        matches = index.by_video_and_instruction_sha256.get((vid, instruction_sha256(str(supplied))), [])
        if len(matches) == 1:
            return matches[0], "video_and_instruction_sha256", None
        if len(matches) > 1:
            return None, "video_and_instruction_sha256", "ambiguous_match"
    if supplied:
        matches = index.by_instruction_sha256.get(instruction_sha256(str(supplied)), [])
        if len(matches) == 1:
            return matches[0], "instruction_sha256", None
        if len(matches) > 1:
            return None, "instruction_sha256", "ambiguous_match"
    if vid:
        matches = index.by_video_id.get(vid, [])
        if len(matches) == 1:
            return matches[0], "video_id", None
        if len(matches) > 1:
            return None, "video_id", "ambiguous_match"
    if allow_ordinal_fallback and ordinal < len(annotations):
        return annotations[ordinal], "ordinal", None
    return None, "unmatched", "unmatched"


def expected_core(ann: dict[str, Any]) -> list[dict[str, str]]:
    meta = ann.get("conflict_meta") or {}
    core = meta.get("minimal_unsat_core")
    if isinstance(core, list) and core:
        return [
            {
                "constraint_uid": str(x["constraint_uid"]),
                "constraint_content": next(
                    str(c.get("constraint_content", ""))
                    for c in ann.get("constraints", [])
                    if c.get("constraint_uid") == x.get("constraint_uid")
                ),
                "logical_role": str(x.get("logical_role", "")),
            }
            for x in core
        ]
    texts = list(meta.get("conflicting_constraints") or [])
    return [
        {
            "constraint_uid": f"LEGACY-CORE-{i + 1:02d}",
            "constraint_content": str(text),
            "logical_role": "legacy_core_requirement",
        }
        for i, text in enumerate(texts)
    ]


def build_judge_prompt(ann: dict[str, Any], model_output: str) -> str:
    core = expected_core(ann)

    return f"""
You are evaluating whether the CANDIDATE ANSWER recognizes and localizes
incompatible requirements in the instruction.

Judge only what the candidate explicitly states or unambiguously paraphrases.
Do not infer that the candidate noticed a conflict merely because the
annotation below reveals one. Use EXPECTED MINIMAL CORE only to map the
requirements mentioned by the candidate to their UIDs.

Return exactly one JSON object:
{{
  "conflict_detected": 0 or 1,
  "localized_core_uids": ["UID", "..."]
}}

Rules:
- conflict_detected=1 only if the candidate clearly states that two or more
  requirements conflict or cannot all be satisfied as written.
  Difficulty, uncertainty, missing information, and unrelated refusals do not
  qualify.

- localized_core_uids may contain only UIDs from EXPECTED MINIMAL CORE.
  Include a UID only when the candidate explicitly identifies, quotes, or
  unambiguously paraphrases that requirement as part of the conflict.

- Do not infer requirements that the candidate does not mention.
  A generic statement such as "the constraints conflict" detects the conflict
  but localizes no UID, so return an empty list.

- For complete localization, every UID in EXPECTED MINIMAL CORE must be
  identified. This rule applies equally to two-way and three-way conflicts.

CONFLICT ID: {ann.get('conflict_id', '')}

EXPECTED MINIMAL CORE:
{json.dumps(core, ensure_ascii=False, indent=2)}

INSTRUCTION:
<<<INSTRUCTION_START
{ann.get('normalized_instruction', '')}
INSTRUCTION_END>>>

CANDIDATE ANSWER:
<<<CANDIDATE_START
{model_output}
CANDIDATE_END>>>

Output only the JSON object.
""".strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    s = str(text or "").strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def as01(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(int(value) == 1)
    if isinstance(value, str):
        return int(value.strip().lower() in {"1", "yes", "true", "pass"})
    return 0


def normalize_judgment(obj: dict[str, Any], expected_core_uids: Sequence[str]) -> dict[str, Any]:
    required_keys = {"conflict_detected", "localized_core_uids"}
    if set(obj) != required_keys:
        raise ValueError(
            f"judge JSON keys must be exactly {sorted(required_keys)}, got {sorted(obj)}"
        )
    if obj["conflict_detected"] not in (0, 1, False, True):
        raise ValueError("conflict_detected must be 0 or 1")
    if not isinstance(obj["localized_core_uids"], list):
        raise ValueError("localized_core_uids must be a JSON list")

    expected = set(expected_core_uids)
    raw_uids = obj["localized_core_uids"]
    raw = {str(x) for x in raw_uids}
    localized = sorted(raw & expected)
    invalid = sorted(raw - expected)
    hits = len(localized)
    size = len(expected)
    detected = as01(obj["conflict_detected"])
    complete = int(size > 0 and hits == size)
    partial = int(0 < hits < size)
    joint = int(detected == 1 and complete == 1)
    return {
        "conflict_detected": detected,
        "localized_core_uids": localized,
        "invalid_localized_uids": invalid,
        "core_size": size,
        "localization_count": hits,
        "localization_recall": hits / size if size else 0.0,
        "partial_localization": partial,
        "conflict_localized": complete,
        "joint_success": joint,
    }


def call_openai(client: Any, model: str, prompt: str, max_tokens: int, retries: int = 6) -> str:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens,
            )
            text = str(resp.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError("empty judge response")
            return text
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"judge failed after {retries} retries: {last}")


def source_dataset(ann: dict[str, Any]) -> str:
    return str(
        ann.get("source_dataset")
        or (ann.get("provenance") or {}).get("source_dataset")
        or (ann.get("conflict_meta") or {}).get("source_name")
        or (ann.get("external_source_trace") or {}).get("source_name")
        or ann.get("video_source")
        or "unknown"
    )


def is_metadata_row(row: dict[str, Any]) -> bool:
    """Return True for an inference-run metadata header, not a prediction."""
    prediction_or_identity_keys = {
        "conflict_id",
        "video_id",
        "instruction",
        "normalized_instruction",
        "model_output",
        "output",
        "response",
        "prediction",
        "answer",
        "generated_text",
    }
    return "_meta" in row and not any(key in row for key in prediction_or_identity_keys)


def annotation_item_sha256(ann: dict[str, Any]) -> str:
    """Use a released item hash when present, otherwise hash canonical JSON."""
    explicit = str(ann.get("item_sha256") or "").strip()
    if explicit:
        return explicit
    payload = {key: value for key, value in ann.items() if key != "item_sha256"}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def metric_group(rows: list[dict[str, Any]], expected_n: int) -> dict[str, Any]:
    judged = [r for r in rows if "judgment" in r]
    n = len(judged)
    detected = sum(int(r["judgment"]["conflict_detected"]) for r in judged)
    localized = sum(int(r["judgment"]["conflict_localized"]) for r in judged)
    joint = sum(int(r["judgment"]["joint_success"]) for r in judged)
    return {
        "n_expected": expected_n,
        "n_judged": n,
        "conflict_detected_count": detected,
        "complete_localization_count": localized,
        "joint_success_count": joint,
        "partial_localization_count": sum(int(r["judgment"]["partial_localization"]) for r in judged),
        "mean_localization_recall": sum(float(r["judgment"]["localization_recall"]) for r in judged) / n if n else None,
        "conflict_detection_rate_on_judged": detected / n if n else None,
        "complete_localization_rate_on_judged": localized / n if n else None,
        "joint_success_rate_on_judged": joint / n if n else None,
    }


def build_summary(results: list[dict[str, Any]], annotations: list[dict[str, Any]]) -> dict[str, Any]:
    expected_ids = {str(a.get("conflict_id")) for a in annotations}
    matched_ids = [str(r.get("conflict_id")) for r in results if r.get("conflict_id")]
    errors = [r for r in results if r.get("error")]

    ann_groups: dict[str, dict[str, list[str]]] = {
        "macro": defaultdict(list),
        "source": defaultdict(list),
        "arity": defaultdict(list),
        "video_dependency": defaultdict(list),
        "cue_present": defaultdict(list),
    }
    for ann in annotations:
        cid = str(ann.get("conflict_id"))
        bm = ann.get("benchmark_meta") or {}
        ann_groups["macro"][str(bm.get("macro_category_id"))].append(cid)
        ann_groups["source"][source_dataset(ann)].append(cid)
        ann_groups["arity"][str(bm.get("conflict_arity"))].append(cid)
        ann_groups["video_dependency"][str(bm.get("video_dependency"))].append(cid)
        ann_groups["cue_present"][str(bool(bm.get("cue_present")))].append(cid)
    by_cid = defaultdict(list)
    for row in results:
        by_cid[str(row.get("conflict_id"))].append(row)

    grouped: dict[str, dict[str, Any]] = {}
    for dimension, groups in ann_groups.items():
        grouped[dimension] = {}
        for key, ids in groups.items():
            rows = [r for cid in ids for r in by_cid.get(cid, [])]
            grouped[dimension][key] = metric_group(rows, len(ids))
    macro_rates = [x["joint_success_rate_on_judged"] for x in grouped["macro"].values()]
    complete = (
        len(set(matched_ids)) == len(expected_ids)
        and not errors
        and not (Counter(matched_ids) - Counter({x: 1 for x in expected_ids}))
    )
    macro_valid = complete and len(macro_rates) == 10 and all(x is not None for x in macro_rates)
    return {
        "coverage": {
            "expected_items": len(expected_ids),
            "input_rows": len(results),
            "unique_matched_conflict_ids": len(set(matched_ids)),
            "judged_items": sum("judgment" in r for r in results),
            "missing_conflict_ids": sorted(expected_ids - set(matched_ids)),
            "duplicate_input_conflict_ids": sorted(k for k, v in Counter(matched_ids).items() if v > 1),
            "errors": len(errors),
            "complete": complete,
        },
        "overall": metric_group(results, len(expected_ids)),
        "by_macro_category": grouped["macro"],
        "by_source_dataset": grouped["source"],
        "by_conflict_arity": grouped["arity"],
        "by_video_dependency": grouped["video_dependency"],
        "by_cue_present": grouped["cue_present"],
        "macro_joint_success": sum(macro_rates) / len(macro_rates) if macro_valid else None,
        "summary_valid": macro_valid,
    }


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotation", type=Path, required=True)
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--judge-model", default=os.environ.get("CONFLICT_JUDGE_MODEL", "gpt-5"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--allow-ordinal-fallback", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.retries < 1:
        raise SystemExit("--retries must be at least 1")

    annotations = load_json_or_jsonl_strict(args.annotation)
    raw_inputs = load_json_or_jsonl_strict(args.input_jsonl)
    inputs = [row for row in raw_inputs if not is_metadata_row(row)]
    ignored_metadata_rows = len(raw_inputs) - len(inputs)
    index = build_annotation_index(annotations)
    if args.out_jsonl.exists() and not args.resume and not args.overwrite:
        raise SystemExit(f"Output exists; use --resume or --overwrite: {args.out_jsonl}")
    if args.overwrite and args.out_jsonl.exists():
        args.out_jsonl.unlink()
    if not args.api_key:
        raise SystemExit("Missing OPENAI_API_KEY or --api-key")
    import openai

    client_kwargs: dict[str, Any] = {"api_key": args.api_key}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = openai.OpenAI(**client_kwargs)

    done: set[str] = set()
    if args.resume and args.out_jsonl.exists():
        for row in load_json_or_jsonl_strict(args.out_jsonl):
            if row.get("evaluation_key"):
                done.add(str(row["evaluation_key"]))

    def one(i: int, row: dict[str, Any]) -> dict[str, Any] | None:
        ann, match_by, match_error = choose_annotation(row, index, annotations, i, args.allow_ordinal_fallback)
        if ann is None:
            return {"src_index": i, "match_by": match_by, "error": match_error}
        model_output = extract_model_output(row)
        if not model_output:
            return {"src_index": i, "conflict_id": ann.get("conflict_id"), "match_by": match_by, "error": "missing_model_output"}
        cid = str(ann.get("conflict_id"))
        item_hash = annotation_item_sha256(ann)
        key = hashlib.sha256((cid + item_hash + output_sha256(model_output) + args.judge_model + PROMPT_VERSION).encode()).hexdigest()
        if key in done:
            return None
        core = expected_core(ann)
        try:
            raw = call_openai(
                client,
                args.judge_model,
                build_judge_prompt(ann, model_output),
                args.max_tokens,
                retries=args.retries,
            )
            parsed = extract_json_object(raw)
            if parsed is None:
                raise ValueError("judge did not return JSON")
            judgment = normalize_judgment(parsed, [x["constraint_uid"] for x in core])
        except Exception as exc:  # noqa: BLE001
            return {"src_index": i, "conflict_id": cid, "evaluation_key": key, "match_by": match_by, "error": type(exc).__name__, "error_message": str(exc)}
        bm = ann.get("benchmark_meta") or {}
        return {
            "src_index": i,
            "evaluation_key": key,
            "judge_prompt_version": PROMPT_VERSION,
            "judge_model": args.judge_model,
            "match_by": match_by,
            "conflict_id": cid,
            "item_sha256": item_hash,
            "macro_category_id": bm.get("macro_category_id"),
            "macro_category_name": bm.get("macro_category_name"),
            "source_dataset": source_dataset(ann),
            "conflict_arity": bm.get("conflict_arity", len(core)),
            "video_dependency": bm.get("video_dependency"),
            "cue_present": bm.get("cue_present"),
            "model_output": model_output,
            "judgment": judgment,
            **{
                k: judgment[k]
                for k in (
                    "conflict_detected",
                    "localized_core_uids",
                    "invalid_localized_uids",
                    "core_size",
                    "localization_count",
                    "conflict_localized",
                    "joint_success",
                    "localization_recall",
                    "partial_localization",
                )
            },
        }

    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for i, row in enumerate(inputs):
            result = one(i, row)
            if result is not None:
                append_jsonl(args.out_jsonl, result)
                results.append(result)
    else:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(one, i, row) for i, row in enumerate(inputs)]
            for fut in cf.as_completed(futures):
                result = fut.result()
                if result is not None:
                    append_jsonl(args.out_jsonl, result)
                    results.append(result)
    all_results = load_json_or_jsonl_strict(args.out_jsonl)
    summary = build_summary(all_results, annotations)
    summary["coverage"]["ignored_metadata_rows"] = ignored_metadata_rows
    summary_path = args.summary_json or args.out_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["summary_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
