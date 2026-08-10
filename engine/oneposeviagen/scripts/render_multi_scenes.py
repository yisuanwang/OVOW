#!/usr/bin/env python
"""
Batch render multiple scenes (each with multiple objects) into combined frames.
Scene spec supports single number (e.g., 15 or 02) or ranges/commas
(e.g., 1-5,8,12 or 01-05,08,12). Leading zeros are preserved so folders
named like scene_02 are handled correctly. Background can be black or
the original RGB.
"""
import argparse
import sys
from pathlib import Path
from typing import List

# ensure repo root on path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oneposeviagen.scripts.render_multi_objects import render_multi  # type: ignore


def parse_scene_spec(spec: str) -> List[str]:
    """
    Parse scene specification while preserving leading zeros.
    Returns a list of scene id strings (e.g., ["02", "03"]).
    """
    scenes: List[str] = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a_str, b_str = [p.strip() for p in part.split('-', 1)]
            try:
                a_int, b_int = int(a_str), int(b_str)
            except ValueError:
                raise ValueError(f"Invalid scene range: {part}")
            width = max(len(a_str), len(b_str))
            step = 1 if b_int >= a_int else -1
            for n in range(a_int, b_int + step, step):
                scenes.append(str(n).zfill(width))
        else:
            try:
                num = int(part)
            except ValueError:
                raise ValueError(f"Invalid scene id: {part}")
            width = len(part)
            scenes.append(str(num).zfill(width))
    # preserve order while deduping
    seen = set()
    ordered_unique: List[str] = []
    for s in scenes:
        if s not in seen:
            seen.add(s)
            ordered_unique.append(s)
    return ordered_unique


def main():
    ap = argparse.ArgumentParser(description="Batch render multi-object scenes")
    ap.add_argument('--batch_root', required=True, type=Path, help='Root dir containing scene_xx folders')
    ap.add_argument('--scenes', required=True, type=str, help='Scene spec, e.g., 1,3,5-7')
    ap.add_argument('--background', choices=['black', 'rgb'], default='black')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--light', action='store_true')
    ap.add_argument('--scale_intrinsics', action='store_true', help='Scale K if rgb resized (uses frame_meta.json)')
    ap.add_argument('--output_root', required=True, type=Path, help='Where to store rendered outputs by scene')
    args = ap.parse_args()

    scene_ids = parse_scene_spec(args.scenes)
    if not scene_ids:
        raise SystemExit("No scenes parsed from spec")

    for sid in scene_ids:
        # try padded id first, then fallback to non-padded for compatibility
        candidates = [sid]
        unpadded = str(int(sid)) if sid.lstrip('0') != '' else sid
        if unpadded != sid:
            candidates.append(unpadded)

        scene_dir = None
        for cid in candidates:
            candidate_path = args.batch_root / f"scene_{cid}"
            if candidate_path.exists():
                scene_dir = candidate_path
                sid = cid  # use the actual matched id for logging/output
                break
        if scene_dir is None:
            print(f"[Skip] scene_{sid} not found under {args.batch_root}")
            continue
        intrinsics = scene_dir / 'intrinsics.json'
        rgb_dir = scene_dir / 'rgb'
        objects_root = scene_dir / 'objects'
        if not intrinsics.exists() or not rgb_dir.exists() or not objects_root.exists():
            print(f"[Skip] {scene_dir} missing required files")
            continue
        out_dir = args.output_root / f"scene_{sid}" / f"render_multi_{args.background}"
        print(f"[Scene {sid}] rendering to {out_dir} (bg={args.background})")
        render_multi(
            objects_root=objects_root,
            intrinsics_path=intrinsics,
            rgb_dir=rgb_dir,
            out_dir=out_dir,
            device=args.device,
            background=args.background,
            use_light=args.light,
            scale_intrinsics=args.scale_intrinsics,
        )


if __name__ == '__main__':
    main()
