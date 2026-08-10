#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge multiple GLBs into one using Blender.")
    parser.add_argument("--base", type=Path, required=True, help="base glb")
    parser.add_argument("--add", type=Path, action="append", default=[], help="additional glb (repeatable)")
    parser.add_argument("--output", type=Path, required=True, help="output glb")
    parser.add_argument("--blender", type=Path, required=True, help="blender binary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.base.exists():
        raise FileNotFoundError(args.base)
    if not args.blender.exists():
        raise FileNotFoundError(args.blender)

    script = Path(__file__).parent / "blender_merge_glb.py"
    cmd = [str(args.blender), "-b", "-P", str(script), "--", "--base", str(args.base), "--out", str(args.output)]
    for p in args.add:
        cmd.extend(["--add", str(p)])

    subprocess.check_call(cmd)
    print(f"[OK] Wrote: {args.output}")


if __name__ == "__main__":
    main()
