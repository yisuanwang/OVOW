#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan Motion324 processed outputs and build manifest.")
    parser.add_argument("--input-root", type=Path, required=True, help="motion324 input root (motion324_inputs)")
    parser.add_argument("--output-root", type=Path, required=True, help="motion324 output root (motion324_outputs)")
    parser.add_argument("--video-name", type=str, required=True, help="video name")
    return parser.parse_args()


def _find_first(glob_list: List[Path]) -> Optional[Path]:
    for p in glob_list:
        if p.exists():
            return p
    return None


def _pick_ref_mesh(proc_dir: Path) -> Optional[Path]:
    hu_dir = proc_dir / "Hunyuan_Gen_Input"
    if not hu_dir.exists():
        return None
    candidates = sorted(hu_dir.glob("*_hunyuan_original_wo_remap.glb"))
    candidates += sorted(hu_dir.glob("*_hunyuan_original_watertight.glb"))
    candidates += sorted(hu_dir.glob("*_hunyuan_original_wo_remap_converted.fbx"))
    return _find_first(candidates)


def _pick_animation(proc_dir: Path) -> Optional[Path]:
    anim_dir = proc_dir / "animation"
    if not anim_dir.exists():
        return None
    candidates = [anim_dir / "output_animation.glb", anim_dir / "output_animation.fbx"]
    return _find_first(candidates)


def main() -> None:
    args = parse_args()
    in_root = args.input_root / args.video_name
    out_root = args.output_root / args.video_name
    out_root.mkdir(parents=True, exist_ok=True)

    objects = []
    if in_root.exists():
        for obj_dir in sorted([d for d in in_root.iterdir() if d.is_dir()]):
            masked_video = obj_dir / "masked.mp4"
            if not masked_video.exists():
                continue
            proc_dir = obj_dir / "masked_processed"
            anim_path = _pick_animation(proc_dir)
            ref_mesh = _pick_ref_mesh(proc_dir)
            objects.append(
                {
                    "name": obj_dir.name,
                    "masked_video": str(masked_video),
                    "processed_dir": str(proc_dir),
                    "animation": str(anim_path) if anim_path else None,
                    "ref_mesh": str(ref_mesh) if ref_mesh else None,
                }
            )

    manifest = {
        "video_name": args.video_name,
        "input_root": str(in_root),
        "output_root": str(out_root),
        "objects": objects,
    }

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(str(manifest_path))


if __name__ == "__main__":
    main()
