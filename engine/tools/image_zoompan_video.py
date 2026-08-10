#!/usr/bin/env python3
"""Generate a jittered MP4 from a single image using ffmpeg zoompan."""
import argparse
import shutil
import subprocess
from pathlib import Path


def parse_size(value: str) -> tuple[int, int]:
    if "x" not in value:
        raise argparse.ArgumentTypeError("尺寸格式必须是 <宽>x<高>，例如 720x720")
    w_str, h_str = value.lower().split("x", 1)
    try:
        width = int(w_str)
        height = int(h_str)
    except ValueError as exc:  # pragma: no cover
        raise argparse.ArgumentTypeError("尺寸数值必须是整数，例如 720x720") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("尺寸必须为正整数")
    return width, height


def build_cmd(args: argparse.Namespace, ffmpeg_bin: str) -> list[str]:
    width, height = args.size
    # ffmpeg 的 zoompan 不支持变量 t，改用 on (输出帧编号) 逼近时间
    time_expr = f"(on/{max(args.fps, 1e-6)})"
    zoom_expr = (
        "zoompan="
        f"z='{args.base_zoom}+{args.zoom_amp}*sin(2*PI*{args.frequency}*{time_expr})'"
        f":d={args.hold_frames}:s={width}x{height}"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loop",
        "1",
        "-i",
        str(args.image),
        "-filter_complex",
        zoom_expr,
        "-c:v",
        args.codec,
        "-pix_fmt",
        args.pix_fmt,
        "-r",
        str(args.fps),
        "-t",
        str(args.duration),
        str(args.output),
    ]
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 zoompan 给单张图片制造轻微视角抖动，输出 MP4 伪视频。"
    )
    parser.add_argument("image", type=Path, help="输入图片路径（jpg/png 等）")
    parser.add_argument("output", type=Path, help="输出 MP4 路径")
    parser.add_argument("--fps", type=float, default=2.0, help="输出视频帧率，默认 2")
    parser.add_argument("--duration", type=float, default=2.0, help="视频时长（秒），默认 2")
    parser.add_argument(
        "--size",
        type=parse_size,
        default=(720, 720),
        help="缩放后分辨率，格式 <宽>x<高>，默认 720x720",
    )
    parser.add_argument(
        "--zoom-amp",
        type=float,
        default=0.03,
        help="缩放抖动幅度，默认 0.03 (±3%)",
    )
    parser.add_argument(
        "--base-zoom",
        type=float,
        default=1.0,
        help="基础缩放倍率，默认 1.0",
    )
    parser.add_argument(
        "--frequency",
        type=float,
        default=1.0,
        help="sin 波频率（Hz），默认 1",
    )
    parser.add_argument(
        "--hold-frames",
        type=int,
        default=5,
        help="zoompan 中的 d 参数，控制每个输入帧复制次数，默认 5",
    )
    parser.add_argument(
        "--codec",
        default="libx264",
        help="ffmpeg 视频编码器，默认 libx264",
    )
    parser.add_argument(
        "--pix-fmt",
        default="yuv420p",
        help="像素格式，默认 yuv420p（兼容性最好）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.suffix.lower() != ".mp4":
        raise SystemExit("输出文件必须是 .mp4")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise SystemExit("未检测到 ffmpeg，请先安装或放到 PATH 中")

    if not args.image.exists():
        raise SystemExit(f"输入图片不存在: {args.image}")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_cmd(args, ffmpeg_bin)
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"✅ 已生成 {args.output} (约 {args.duration}s @ {args.fps}fps)")


if __name__ == "__main__":
    main()
