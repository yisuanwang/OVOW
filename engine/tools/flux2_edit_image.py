#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image


DEFAULT_FLUX_PY = Path("@FLUX_PY@")
DEFAULT_FLUX_REPO = Path("@OVOW_ROOT@/flux2")
DEFAULT_MODEL_NAME = "flux.2-klein-9b"
DEFAULT_CKPT_ROOT = Path("@CKPTS@/flux2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple FLUX.2 single-image edit wrapper: input image + prompt + output dir."
    )
    parser.add_argument("img_path", type=Path, help="Input image path")
    parser.add_argument("prompt", type=str, help="Edit prompt")
    parser.add_argument("output_dir", type=Path, help="Output directory")
    parser.add_argument("--seed", type=int, default=1234, help="Sampling seed")
    parser.add_argument(
        "--gpu",
        type=str,
        default="",
        help="Optional CUDA_VISIBLE_DEVICES value, e.g. 0 or 1",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        choices=[
            "flux.2-klein-4b",
            "flux.2-klein-9b",
            "flux.2-klein-base-4b",
            "flux.2-klein-base-9b",
            "flux.2-dev",
        ],
        help="FLUX.2 model name",
    )
    parser.add_argument(
        "--flux-python",
        type=Path,
        default=DEFAULT_FLUX_PY,
        help="Python executable inside the FLUX environment",
    )
    parser.add_argument(
        "--flux-repo",
        type=Path,
        default=DEFAULT_FLUX_REPO,
        help="Path to the local flux2 repository",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_CKPT_ROOT / "flux-2-klein-9b.safetensors",
        help="Path to the FLUX model weights",
    )
    parser.add_argument(
        "--ae-path",
        type=Path,
        default=DEFAULT_CKPT_ROOT / "ae.safetensors",
        help="Path to the FLUX autoencoder weights",
    )
    parser.add_argument(
        "--text-encoder-dir",
        type=Path,
        default=DEFAULT_CKPT_ROOT / "text_encoder",
        help="Path to the Qwen text encoder directory for klein models",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=DEFAULT_CKPT_ROOT / "tokenizer",
        help="Path to the tokenizer directory for klein models",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=0,
        help="Output width; default is auto-computed from the input image",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=0,
        help="Output height; default is auto-computed from the input image",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=1024,
        help="When width/height are not set, resize the input to this max side while keeping aspect ratio",
    )
    parser.add_argument(
        "--match-image-size",
        type=str,
        default="none",
        help="Pass through to flux2 CLI, e.g. 0 or none",
    )
    parser.add_argument(
        "--cpu-offloading",
        action="store_true",
        help="Enable FLUX CPU offloading",
    )
    parser.add_argument(
        "--enable-aux-model",
        action="store_true",
        help="Enable FLUX2 auxiliary model for local prompt upsampling and checks",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the final command without running FLUX",
    )
    return parser.parse_args()


def shlex_quote(value: str) -> str:
    if not value:
        return "''"
    if all(ch.isalnum() or ch in "._-/:=," for ch in value):
        return value
    return "'" + value.replace("'", "'\"'\"'") + "'"


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path.resolve()


def require_dir(path: Path, label: str) -> Path:
    path = path.expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path.resolve()


def model_env_name(model_name: str) -> str:
    mapping = {
        "flux.2-klein-4b": "KLEIN_4B_MODEL_PATH",
        "flux.2-klein-9b": "KLEIN_9B_MODEL_PATH",
        "flux.2-klein-base-4b": "KLEIN_4B_BASE_MODEL_PATH",
        "flux.2-klein-base-9b": "KLEIN_9B_BASE_MODEL_PATH",
        "flux.2-dev": "FLUX2_MODEL_PATH",
    }
    try:
        return mapping[model_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported model name: {model_name}") from exc


def qwen_variant(model_name: str) -> str | None:
    if "klein" not in model_name:
        return None
    if "4b" in model_name:
        return "4B"
    if "9b" in model_name:
        return "8B"
    raise ValueError(f"Cannot infer Qwen variant from model name: {model_name}")


def find_latest_sample(output_dir: Path) -> Path:
    samples = sorted(output_dir.glob("sample_*.png"), key=lambda path: path.stat().st_mtime)
    if not samples:
        raise RuntimeError(f"No sample_*.png found under {output_dir}")
    return samples[-1]


def floor_to_multiple(value: int, base: int) -> int:
    if base <= 0:
        raise ValueError(f"Invalid base: {base}")
    return max(base, (int(value) // base) * base)


def auto_output_size(input_width: int, input_height: int, max_side: int) -> tuple[int, int]:
    if input_width <= 0 or input_height <= 0:
        raise ValueError(f"Invalid input size: {input_width}x{input_height}")

    if max_side <= 0:
        raw_width = input_width
        raw_height = input_height
    else:
        scale = min(1.0, float(max_side) / float(max(input_width, input_height)))
        raw_width = max(16, int(round(input_width * scale)))
        raw_height = max(16, int(round(input_height * scale)))

    return floor_to_multiple(raw_width, 16), floor_to_multiple(raw_height, 16)


def main() -> None:
    args = parse_args()

    prompt = args.prompt.strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    img_path = require_file(args.img_path, "Input image")
    flux_python = require_file(args.flux_python, "FLUX python")
    flux_repo = require_dir(args.flux_repo, "FLUX repo")
    cli_script = require_file(flux_repo / "scripts" / "cli.py", "FLUX CLI script")
    model_path = require_file(args.model_path, "FLUX model weights")
    ae_path = require_file(args.ae_path, "FLUX AE weights")

    qwen_model_dir: Path | None = None
    tokenizer_dir: Path | None = None
    variant = qwen_variant(args.model_name)
    if variant is not None:
        qwen_model_dir = require_dir(args.text_encoder_dir, "Qwen text encoder dir")
        tokenizer_dir = require_dir(args.tokenizer_dir, "Qwen tokenizer dir")

    with Image.open(img_path) as img:
        input_width, input_height = img.size

    auto_sized = int(args.width) <= 0 and int(args.height) <= 0
    if auto_sized:
        out_width, out_height = auto_output_size(input_width, input_height, int(args.max_side))
    else:
        if int(args.width) > 0 and int(args.height) > 0:
            out_width = int(args.width)
            out_height = int(args.height)
        elif int(args.width) > 0:
            out_width = int(args.width)
            out_height = max(16, int(round(input_height * (float(out_width) / float(input_width)))))
        elif int(args.height) > 0:
            out_height = int(args.height)
            out_width = max(16, int(round(input_width * (float(out_height) / float(input_height)))))
        else:
            out_width = int(input_width)
            out_height = int(input_height)
        out_width = floor_to_multiple(out_width, 16)
        out_height = floor_to_multiple(out_height, 16)
    if out_width <= 0 or out_height <= 0:
        raise ValueError(f"Invalid output size: {out_width}x{out_height}")

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (output_dir / f"run_{timestamp}_seed{args.seed}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_output_dir = run_dir / "output"
    raw_output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(flux_python),
        str(cli_script),
        f"--model_name={args.model_name}",
        "--single_eval=True",
        f"--prompt={prompt}",
        f"--input_images={img_path}",
        f"--width={out_width}",
        f"--height={out_height}",
        f"--match_image_size={args.match_image_size}",
        f"--seed={args.seed}",
        "--upsample_prompt_mode=none",
    ]
    if args.cpu_offloading:
        cmd.append("--cpu_offloading=True")

    env = os.environ.copy()
    flux_src = str((flux_repo / "src").resolve())
    env["PYTHONPATH"] = f"{flux_src}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else flux_src
    env[model_env_name(args.model_name)] = str(model_path)
    env["AE_MODEL_PATH"] = str(ae_path)
    env["FLUX2_ENABLE_AUX_MODEL"] = "1" if args.enable_aux_model else "0"
    if variant is not None and qwen_model_dir is not None and tokenizer_dir is not None:
        env[f"QWEN3_{variant}_MODEL_PATH"] = str(qwen_model_dir)
        env[f"QWEN3_{variant}_TOKENIZER_PATH"] = str(tokenizer_dir)
    if args.gpu:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("[flux2-edit] command:")
    print("  " + " ".join(shlex_quote(item) for item in cmd))
    print(
        f"[flux2-edit] input size: {input_width}x{input_height} -> output size: {out_width}x{out_height}"
    )
    print(f"[flux2-edit] run dir: {run_dir}")

    if args.dry_run:
        print("[flux2-edit] dry-run enabled, skip execution.")
        return

    subprocess.run(cmd, cwd=str(run_dir), env=env, check=True)

    raw_output = find_latest_sample(raw_output_dir)
    final_output = output_dir.resolve() / f"edited_{timestamp}_seed{args.seed}.png"
    latest_output = output_dir.resolve() / "latest.png"
    shutil.copy2(raw_output, final_output)
    shutil.copy2(final_output, latest_output)

    run_info = {
        "input_image": str(img_path),
        "prompt": prompt,
        "output_dir": str(output_dir.resolve()),
        "run_dir": str(run_dir),
        "model_name": args.model_name,
        "seed": args.seed,
        "gpu": args.gpu,
        "input_width": int(input_width),
        "input_height": int(input_height),
        "output_width": int(out_width),
        "output_height": int(out_height),
        "auto_sized": bool(auto_sized),
        "max_side": int(args.max_side),
        "match_image_size": args.match_image_size,
        "cpu_offloading": bool(args.cpu_offloading),
        "enable_aux_model": bool(args.enable_aux_model),
        "raw_output": str(raw_output),
        "final_output": str(final_output),
        "latest_output": str(latest_output),
        "command": cmd,
    }

    run_json = run_dir / "run_info.json"
    latest_json = output_dir.resolve() / "latest.json"
    run_json.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
    latest_json.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] final output: {final_output}")
    print(f"[OK] latest output: {latest_output}")
    print(f"[OK] run metadata: {run_json}")
    print(f"[OK] latest metadata: {latest_json}")
    print(f"FINAL_OUTPUT={final_output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
