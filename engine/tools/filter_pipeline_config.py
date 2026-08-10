#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter pipeline_config.json by object categories.")
    parser.add_argument("--input", type=Path, required=True, help="input pipeline_config.json")
    parser.add_argument("--output", type=Path, required=True, help="output pipeline_config.json")
    parser.add_argument(
        "--exclude-category",
        type=str,
        default="",
        help="comma-separated categories to exclude",
    )
    parser.add_argument(
        "--include-category",
        type=str,
        default="",
        help="comma-separated categories to include (if set, only these remain)",
    )
    parser.add_argument(
        "--drop-missing-masks",
        action="store_true",
        help="drop objects whose masks_dir is missing or has no mask files",
    )
    parser.add_argument(
        "--mask-glob",
        type=str,
        default="",
        help="mask glob for --drop-missing-masks (default: config.mask_glob or frame_*.png)",
    )
    return parser.parse_args()


def _resolve_path(base: Path, raw: object) -> Path:
    path = Path(str(raw or "").strip())
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.input.read_text())
    objs = cfg.get("objects", [])
    if not isinstance(objs, list):
        objs = []

    exclude = {x.strip().lower() for x in args.exclude_category.split(",") if x.strip()}
    include = {x.strip().lower() for x in args.include_category.split(",") if x.strip()}
    mask_glob = args.mask_glob.strip() or str(cfg.get("mask_glob", "")).strip() or "frame_*.png"
    cfg_base = args.input.parent.resolve()

    filtered: List[dict] = []
    dropped_missing: List[str] = []
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        cat = str(obj.get("category", "")).lower()
        if include and cat not in include:
            continue
        if exclude and cat in exclude:
            continue
        if args.drop_missing_masks:
            masks_dir = _resolve_path(cfg_base, obj.get("masks_dir", ""))
            has_masks = masks_dir.exists() and any(masks_dir.glob(mask_glob))
            if not has_masks:
                dropped_missing.append(str(obj.get("name", "<unknown>")))
                continue
        filtered.append(obj)

    cfg["objects"] = filtered
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cfg, indent=2))

    if dropped_missing:
        print(
            f"[filter] dropped {len(dropped_missing)} objects with missing masks "
            f"(glob={mask_glob}): {', '.join(dropped_missing)}"
        )


if __name__ == "__main__":
    main()
