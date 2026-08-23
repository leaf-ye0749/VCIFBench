#!/usr/bin/env python3
"""Validate the path-sanitized public Conflict-100 release."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATION = ROOT / "data" / "annotations" / "vcif_conflict_diagnostic_100.json"
DEFAULT_MANIFEST = ROOT / "data" / "annotations" / "conflict100_release_manifest.json"
WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


def walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for child in value:
            yield from walk_strings(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from walk_strings(child)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    annotation_bytes = args.annotation.read_bytes()
    items = json.loads(annotation_bytes.decode("utf-8-sig"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    errors: list[str] = []

    if not isinstance(items, list) or len(items) != 100:
        errors.append("annotation must contain exactly 100 objects")
        items = items if isinstance(items, list) else []

    ids = [str(x.get("conflict_id", "")) for x in items]
    videos = [str(x.get("video_id", "")) for x in items]
    if len(set(ids)) != 100 or "" in ids:
        errors.append("conflict_id values are missing or not unique")
    if len(set(videos)) != 100 or "" in videos:
        errors.append("video_id values are missing or not unique")

    for item in items:
        cid = str(item.get("conflict_id", "<missing>"))
        constraints = item.get("constraints") or []
        uids = [str(c.get("constraint_uid", "")) for c in constraints]
        meta = item.get("conflict_meta") or {}
        bench = item.get("benchmark_meta") or {}
        core = list(meta.get("minimal_unsat_core_uids") or [])
        arity = int(bench.get("conflict_arity") or 0)
        if arity not in {2, 3} or len(core) != arity or not set(core) <= set(uids):
            errors.append(f"{cid}: invalid arity or core UID mapping")
        witnesses = meta.get("proper_subset_satisfiable_checks") or []
        if len(witnesses) != arity:
            errors.append(f"{cid}: improper proper-subset witness coverage")
        required = (meta.get("evaluation_target") or {}).get("required_localization_uids") or []
        if list(required) != core:
            errors.append(f"{cid}: evaluation target does not match minimal core")
        if any(WINDOWS_ABSOLUTE.match(s) for s in walk_strings(item)):
            errors.append(f"{cid}: local absolute Windows path leaked")
        if bool(bench.get("cue_present")):
            errors.append(f"{cid}: conflict cue flag is not false")

    expected = {
        "source_counts": {"MMWorld": 20, "NExT-QA": 20, "TempCompass": 20, "Video-MME": 20, "YouCook2": 20},
        "macro_category_counts": {f"M{i:02d}": 10 for i in range(1, 11)},
    }
    source_counts = dict(sorted(Counter(x.get("source_dataset") for x in items).items()))
    macro_counts = dict(sorted(Counter((x.get("benchmark_meta") or {}).get("macro_category_id") for x in items).items()))
    if source_counts != expected["source_counts"]:
        errors.append(f"source quota mismatch: {source_counts}")
    if macro_counts != expected["macro_category_counts"]:
        errors.append(f"macro-category quota mismatch: {macro_counts}")

    binary = sum((x.get("benchmark_meta") or {}).get("conflict_arity") == 2 for x in items)
    ternary = sum((x.get("benchmark_meta") or {}).get("conflict_arity") == 3 for x in items)
    video_required = sum((x.get("benchmark_meta") or {}).get("video_dependency") == "required" for x in items)
    if (binary, ternary) != (70, 30):
        errors.append(f"arity quotas mismatch: binary={binary}, ternary={ternary}")
    if video_required != 95:
        errors.append(f"video-dependency quota mismatch: {video_required}")

    actual_hash = hashlib.sha256(annotation_bytes).hexdigest()
    if manifest.get("public_json_sha256") != actual_hash:
        errors.append("public JSON hash does not match release manifest")

    report = {
        "valid": not errors,
        "items": len(items),
        "unique_conflict_ids": len(set(ids)),
        "unique_video_ids": len(set(videos)),
        "binary_cores": binary,
        "ternary_cores": ternary,
        "video_dependent_items": video_required,
        "source_counts": source_counts,
        "macro_category_counts": macro_counts,
        "public_json_sha256": actual_hash,
        "errors": errors,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
