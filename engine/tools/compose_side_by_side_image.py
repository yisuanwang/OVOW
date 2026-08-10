#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


_RESAMPLE = getattr(Image, "Resampling", Image)


def _load_rgb(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose two images side-by-side.")
    parser.add_argument("--left", type=Path, required=True, help="Left image path")
    parser.add_argument("--right", type=Path, required=True, help="Right image path")
    parser.add_argument("--output", type=Path, required=True, help="Output path")
    parser.add_argument(
        "--left-output",
        type=Path,
        default=None,
        help="Optional output path for the normalized left image",
    )
    parser.add_argument(
        "--separator",
        type=int,
        default=2,
        help="Separator width in pixels (default: 2)",
    )
    parser.add_argument(
        "--separator-gray",
        type=int,
        default=255,
        help="Separator gray level in [0,255] (default: 255)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    left = _load_rgb(args.left)
    right = _load_rgb(args.right)

    if right.height != left.height:
        new_w = max(1, int(round(right.width * (left.height / float(max(1, right.height))))))
        right = right.resize((new_w, left.height), resample=_RESAMPLE.LANCZOS)

    sep_w = max(0, int(args.separator))
    sep_gray = max(0, min(255, int(args.separator_gray)))
    out_w = left.width + sep_w + right.width
    out_h = max(left.height, right.height)
    out = Image.new("RGB", (out_w, out_h), (sep_gray, sep_gray, sep_gray))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + sep_w, 0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.output)
    if args.left_output is not None:
        args.left_output.parent.mkdir(parents=True, exist_ok=True)
        left.save(args.left_output)


if __name__ == "__main__":
    main()
