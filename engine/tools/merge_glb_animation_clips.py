#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from copy import deepcopy
from pathlib import Path

from pygltflib import Animation, GLTF2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge multiple GLB animation clips into a single clip.")
    parser.add_argument("--input", type=Path, required=True, help="Input GLB path")
    parser.add_argument("--output", type=Path, required=True, help="Output GLB path")
    parser.add_argument("--name", type=str, default="MergedAnimation", help="Merged animation name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_glb = args.input.resolve()
    out_glb = args.output.resolve()

    if not in_glb.exists():
        raise FileNotFoundError(in_glb)

    gltf = GLTF2().load(str(in_glb))
    animations = gltf.animations or []

    if len(animations) <= 1:
        if in_glb != out_glb:
            out_glb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(in_glb, out_glb)
        print(f"[Info] No clip merge needed ({len(animations)} clip).")
        print(f"[OK] Wrote: {out_glb}")
        return

    merged_samplers = []
    merged_channels = []
    for anim in animations:
        base = len(merged_samplers)
        if anim.samplers:
            merged_samplers.extend(deepcopy(anim.samplers))
        if anim.channels:
            for ch in anim.channels:
                ch_new = deepcopy(ch)
                ch_new.sampler = int(ch_new.sampler) + base
                merged_channels.append(ch_new)

    gltf.animations = [Animation(name=args.name, samplers=merged_samplers, channels=merged_channels)]
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(out_glb))
    print(
        f"[OK] Merged {len(animations)} clips -> 1 "
        f"(samplers={len(merged_samplers)}, channels={len(merged_channels)})"
    )
    print(f"[OK] Wrote: {out_glb}")


if __name__ == "__main__":
    main()

