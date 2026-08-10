#!/usr/bin/env python3
"""Repeat a single RGB image into a short MP4 clip for OnePoseviaGen."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Wrap ffmpeg so that a single image can be fed to OnePoseviaGen's "
            "video-based Gradio interface."
        )
    )
    parser.add_argument("image", type=Path, help="Input image path (jpg/png/etc.)")
    parser.add_argument(
        "output", type=Path, help="Output MP4 file that OnePoseviaGen can ingest"
    )
    parser.add_argument(
        "--fps", type=float, default=3.0, help="Target frame rate (default: 3 fps)"
    )
    parser.add_argument(
        "--seconds", type=float, default=2.0, help="Clip duration in seconds (default: 2)"
    )
    parser.add_argument(
        "--min-side",
        type=int,
        default=512,
        help="Shorter side after resizing; preserves aspect ratio (default: 512)",
    )
    parser.add_argument(
        "--codec", default="libx264", help="ffmpeg video codec (default: libx264)"
    )
    return parser.parse_args()


def _resolve_ffmpeg_bin() -> Optional[str]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg  # type: ignore
    except Exception:
        return None
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def run_ffmpeg(args: argparse.Namespace) -> None:
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if ffmpeg_bin is None:
        raise SystemExit(
            "ffmpeg not found in PATH and imageio-ffmpeg is unavailable; install ffmpeg or imageio-ffmpeg."
        )

    if not args.image.exists():
        raise SystemExit(f"Input image not found: {args.image}")

    if args.output.suffix.lower() != ".mp4":
        raise SystemExit("Output file must have .mp4 extension")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    vf = f"scale={args.min_side}:-2:flags=lanczos"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loop",
        "1",
        "-i",
        str(args.image),
        "-c:v",
        args.codec,
        "-t",
        f"{args.seconds}",
        "-r",
        f"{args.fps}",
        "-vf",
        vf,
        "-pix_fmt",
        "yuv420p",
        str(args.output),
    ]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    run_ffmpeg(args)
    print(f"Created {args.output} from {args.image}")


if __name__ == "__main__":
    main()
