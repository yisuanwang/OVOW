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

import numpy as np
from PIL import Image, ImageFilter

if hasattr(Image, "Resampling"):
    RESAMPLE_NEAREST = Image.Resampling.NEAREST
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
else:
    RESAMPLE_NEAREST = Image.NEAREST
    RESAMPLE_LANCZOS = Image.LANCZOS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FLUX.2 single-reference editing for one object in a OnePose run directory."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Scene run dir that contains objects/ and rgb/")
    parser.add_argument("--obj-name", type=str, required=True, help="Object folder name under objects/")
    parser.add_argument("--mode", type=str, required=True, choices=["amodal", "view"], help="Editing mode")
    parser.add_argument(
        "--flux-python",
        type=Path,
        default=Path("@FLUX_PY@"),
        help="Python executable in flux environment",
    )
    parser.add_argument(
        "--flux-repo",
        type=Path,
        default=Path("@OVOW_ROOT@/flux2"),
        help="flux2 repository path",
    )
    parser.add_argument("--model-name", type=str, default="flux.2-klein-9b", help="flux2 model name")
    parser.add_argument("--seed", type=int, default=1234, help="Sampling seed")
    parser.add_argument("--crop-expand", type=float, default=1.35, help="BBox expand ratio around mask")
    parser.add_argument(
        "--min-side",
        type=int,
        default=64,
        help="If crop is too thin/small, upscale so shorter side >= this value before FLUX",
    )
    parser.add_argument("--out-width", type=int, default=518, help="Output width for FLUX generation")
    parser.add_argument("--out-height", type=int, default=518, help="Output height for FLUX generation")
    parser.add_argument(
        "--match-image-size",
        type=str,
        default="none",
        help="Set to input index (e.g. 0) to match reference size; use 'none' for fixed output resolution",
    )
    parser.add_argument(
        "--use-rgb-crop-ref",
        type=int,
        default=0,
        choices=[0, 1],
        help="1: pass both reference_crop.png and rgb_crop.png to FLUX; 0: keep legacy single-image input",
    )
    parser.add_argument("--min-mask-area", type=int, default=64, help="Minimal mask area to accept a frame")
    parser.add_argument(
        "--prompt-amodal",
        type=str,
        default="",
        help="Optional custom prompt for amodal completion mode",
    )
    parser.add_argument(
        "--prompt-view",
        type=str,
        default="",
        help="Optional custom prompt for viewpoint-change mode",
    )
    parser.add_argument(
        "--overwrite-mode-output",
        type=int,
        default=1,
        choices=[0, 1],
        help="1: clear existing objects/fluxoutput/<obj>/<mode> before writing new output",
    )
    parser.add_argument("--bg-gray", type=int, default=255, help="Background gray value for masked reference image")
    parser.add_argument("--no-mask-bg", action="store_true", help="Keep original background in reference crop")
    parser.add_argument("--dry-run", action="store_true", help="Only prepare inputs and print command")
    return parser.parse_args()


def resolve_scene_run_dir(run_dir: Path, obj_name: str) -> Path:
    run_dir = run_dir.resolve()
    if (run_dir / "objects" / obj_name).is_dir() and (run_dir / "rgb").is_dir():
        return run_dir

    candidates = sorted(run_dir.glob(f"*/objects/{obj_name}"))
    if len(candidates) == 1:
        scene_dir = candidates[0].parents[1]
        if (scene_dir / "rgb").is_dir():
            return scene_dir

    if len(candidates) > 1:
        cand_str = "\n".join(str(p.parents[1]) for p in candidates)
        raise RuntimeError(
            f"Found multiple scene directories for object '{obj_name}'. "
            f"Please pass a precise --run-dir.\nCandidates:\n{cand_str}"
        )
    raise RuntimeError(
        f"Cannot resolve scene run dir from '{run_dir}' for object '{obj_name}'. "
        "Expect run_dir/objects/<obj_name>/masks and run_dir/rgb/."
    )


def find_rgb_frame(rgb_dir: Path, frame_stem: str) -> Path:
    exts = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
    for ext in exts:
        cand = rgb_dir / f"{frame_stem}{ext}"
        if cand.is_file():
            return cand
    cands = sorted(rgb_dir.glob(f"{frame_stem}.*"))
    if cands:
        return cands[0]
    raise FileNotFoundError(f"No rgb frame matches stem '{frame_stem}' under {rgb_dir}")


def select_best_mask(mask_dir: Path, min_mask_area: int) -> tuple[Path, int]:
    mask_paths = sorted(mask_dir.glob("*.png"))
    if not mask_paths:
        raise RuntimeError(f"No mask png files found in {mask_dir}")

    best_path = None
    best_area = -1
    for p in mask_paths:
        m = np.array(Image.open(p).convert("L"))
        area = int((m > 0).sum())
        if area > best_area:
            best_area = area
            best_path = p

    if best_path is None or best_area < min_mask_area:
        raise RuntimeError(
            f"Best mask area too small in {mask_dir}: area={best_area}, min_mask_area={min_mask_area}"
        )
    return best_path, best_area


def expand_bbox(mask: np.ndarray, expand_ratio: float) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise RuntimeError("Mask is empty after thresholding.")
    x0 = int(xs.min())
    x1 = int(xs.max())
    y0 = int(ys.min())
    y1 = int(ys.max())

    h, w = mask.shape
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = (x1 - x0 + 1) * max(1.0, expand_ratio)
    bh = (y1 - y0 + 1) * max(1.0, expand_ratio)

    nx0 = max(0, int(round(cx - 0.5 * bw)))
    ny0 = max(0, int(round(cy - 0.5 * bh)))
    nx1 = min(w - 1, int(round(cx + 0.5 * bw)))
    ny1 = min(h - 1, int(round(cy + 0.5 * bh)))
    if nx1 <= nx0 or ny1 <= ny0:
        raise RuntimeError("Expanded bbox is invalid.")
    return nx0, ny0, nx1, ny1


def build_default_prompt(obj_name: str, mode: str) -> str:
    obj_phrase = obj_name.replace("_", " ").strip()
    if mode == "amodal":
        return (
            f"Studio product photo of a single {obj_phrase}. "
            "Complete the full object shape and restore all occluded or missing parts. "
            "The object should occupy most of the image area while remaining fully visible. "
            "Keep about 5% clean margin on all four sides. "
            "No cropping, no truncation, no cut-off, no part outside the image. "
            "Keep exact identity, geometry proportions, material, color, and texture consistent with the reference. "
            "Pure white background, shadowless lighting, no cast shadow, no floor shadow, no halo, no ring at the bottom, no base, no pedestal, no extra objects, no text."
        )
    if mode == "view":
        return (
            f"Studio product photo of the same {obj_phrase} from a different viewpoint, around 30 to 60 degree yaw change. "
            "Treat the reference as a partially occluded observation of the same object, not as a truncated object. "
            "The reference object may be partially occluded, so complete and restore all occluded, hidden, or missing parts, and remove any occlusion artifact instead of preserving it. "
            "Infer the full object shape from the visible parts while preserving its identity. "
            "Preserve geometry identity, material, color, and texture from the reference image. "
            "Keep the whole object visible and make it occupy most of the image area with about 5% clean margin on all four sides. "
            "Pure white background, shadowless lighting, no cast shadow, no floor shadow, no halo, no ring at the bottom, no base, no pedestal, no extra objects, no text."
        )
    raise ValueError(f"Unsupported mode: {mode}")


def prepare_reference_image(
    rgb_path: Path,
    mask_path: Path,
    out_dir: Path,
    crop_expand: float,
    min_side: int,
    bg_gray: int,
    keep_bg: bool,
) -> dict[str, str | int]:
    rgb_img = Image.open(rgb_path).convert("RGB")
    mask_img = Image.open(mask_path).convert("L")
    if rgb_img.size != mask_img.size:
        mask_img = mask_img.resize(rgb_img.size, resample=RESAMPLE_NEAREST)

    mask_np = np.array(mask_img)
    x0, y0, x1, y1 = expand_bbox(mask_np, crop_expand)

    crop_box = (x0, y0, x1 + 1, y1 + 1)
    rgb_crop = rgb_img.crop(crop_box)
    mask_crop = mask_img.crop(crop_box)

    if keep_bg:
        ref_img = rgb_crop
    else:
        bg_gray = max(0, min(255, int(bg_gray)))
        bg = Image.new("RGB", rgb_crop.size, (bg_gray, bg_gray, bg_gray))
        soft_mask = mask_crop.filter(ImageFilter.GaussianBlur(radius=1.2))
        ref_img = Image.composite(rgb_crop, bg, soft_mask)

    # FLUX I2I may reject very small/thin crops; enforce a minimum short side.
    short_side = min(ref_img.size)
    resize_scale = 1.0
    if int(min_side) > 0 and short_side < int(min_side):
        resize_scale = float(min_side) / float(max(1, short_side))
        new_w = max(1, int(round(ref_img.size[0] * resize_scale)))
        new_h = max(1, int(round(ref_img.size[1] * resize_scale)))
        rgb_crop = rgb_crop.resize((new_w, new_h), resample=RESAMPLE_LANCZOS)
        ref_img = ref_img.resize((new_w, new_h), resample=RESAMPLE_LANCZOS)
        mask_crop = mask_crop.resize((new_w, new_h), resample=RESAMPLE_NEAREST)

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "reference_crop.png"
    rgb_crop_path = out_dir / "rgb_crop.png"
    mask_crop_path = out_dir / "mask_crop.png"
    ref_img.save(ref_path)
    rgb_crop.save(rgb_crop_path)
    mask_crop.save(mask_crop_path)

    return {
        "reference_path": str(ref_path),
        "rgb_crop_path": str(rgb_crop_path),
        "mask_crop_path": str(mask_crop_path),
        "bbox_x0": x0,
        "bbox_y0": y0,
        "bbox_x1": x1,
        "bbox_y1": y1,
        "crop_width": int(x1 - x0 + 1),
        "crop_height": int(y1 - y0 + 1),
        "prepared_width": int(ref_img.size[0]),
        "prepared_height": int(ref_img.size[1]),
        "resize_scale": float(resize_scale),
    }


def run_flux_single_ref(
    flux_python: Path,
    flux_repo: Path,
    model_name: str,
    prompt: str,
    ref_image_paths: list[Path],
    seed: int,
    out_width: int,
    out_height: int,
    match_image_size: str,
    work_dir: Path,
    dry_run: bool,
) -> Path | None:
    cli_script = flux_repo / "scripts" / "cli.py"
    if not cli_script.is_file():
        raise FileNotFoundError(f"flux2 cli script not found: {cli_script}")

    if not flux_python.is_file():
        raise FileNotFoundError(f"flux python not found: {flux_python}")

    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = work_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    before = set(out_dir.glob("sample_*.png"))

    cmd = [
        str(flux_python),
        str(cli_script),
        f"--model_name={model_name}",
        "--single_eval=True",
        f"--prompt={prompt}",
        f"--input_images={','.join(str(p) for p in ref_image_paths)}",
        f"--width={int(out_width)}",
        f"--height={int(out_height)}",
        f"--match_image_size={match_image_size}",
        f"--seed={seed}",
        "--upsample_prompt_mode=none",
    ]

    env = os.environ.copy()
    py_path = str((flux_repo / "src").resolve())
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = f"{py_path}:{env['PYTHONPATH']}"
    else:
        env["PYTHONPATH"] = py_path

    print("[flux2] command:")
    print("  " + " ".join(shlex_quote(x) for x in cmd))
    if dry_run:
        return None

    subprocess.run(cmd, cwd=str(work_dir), env=env, check=True)

    after = sorted(out_dir.glob("sample_*.png"), key=lambda p: p.stat().st_mtime)
    if not after:
        raise RuntimeError("No output images found under flux work dir.")
    new_files = [p for p in after if p not in before]
    if new_files:
        return new_files[-1]
    return after[-1]


def shlex_quote(s: str) -> str:
    if not s:
        return "''"
    if all(c.isalnum() or c in "._-/:=" for c in s):
        return s
    return "'" + s.replace("'", "'\"'\"'") + "'"


def main() -> None:
    args = parse_args()
    if int(args.out_width) <= 0 or int(args.out_height) <= 0:
        raise ValueError(f"Invalid output size: {args.out_width}x{args.out_height}")
    match_image_size = str(args.match_image_size).strip().lower()
    if match_image_size in {"", "none", "null", "-1"}:
        match_image_size = "none"
    elif not match_image_size.isdigit():
        raise ValueError("--match-image-size must be a non-negative integer or 'none'")

    scene_run_dir = resolve_scene_run_dir(args.run_dir, args.obj_name)
    obj_dir = scene_run_dir / "objects" / args.obj_name
    mask_dir = obj_dir / "masks"
    rgb_dir = scene_run_dir / "rgb"

    if not obj_dir.is_dir():
        raise RuntimeError(f"Object dir not found: {obj_dir}")
    if not mask_dir.is_dir():
        raise RuntimeError(f"Mask dir not found: {mask_dir}")
    if not rgb_dir.is_dir():
        raise RuntimeError(f"RGB dir not found: {rgb_dir}")

    best_mask_path, best_area = select_best_mask(mask_dir, args.min_mask_area)
    frame_stem = best_mask_path.stem
    rgb_path = find_rgb_frame(rgb_dir, frame_stem)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_out_dir = scene_run_dir / "objects" / "fluxoutput" / args.obj_name / args.mode
    if int(args.overwrite_mode_output) == 1 and mode_out_dir.exists():
        shutil.rmtree(mode_out_dir, ignore_errors=True)
    job_dir = mode_out_dir / f"{ts}_seed{args.seed}"
    prep_dir = job_dir / "inputs"
    prep_info = prepare_reference_image(
        rgb_path=rgb_path,
        mask_path=best_mask_path,
        out_dir=prep_dir,
        crop_expand=args.crop_expand,
        min_side=args.min_side,
        bg_gray=args.bg_gray,
        keep_bg=args.no_mask_bg,
    )

    if args.mode == "amodal":
        prompt = args.prompt_amodal.strip() or build_default_prompt(args.obj_name, "amodal")
    else:
        prompt = args.prompt_view.strip() or build_default_prompt(args.obj_name, "view")

    ref_image_paths = [Path(str(prep_info["reference_path"])).resolve()]
    if int(args.use_rgb_crop_ref) == 1:
        ref_image_paths.append(Path(str(prep_info["rgb_crop_path"])).resolve())

    flux_work_dir = job_dir / "flux_work"
    generated_path = run_flux_single_ref(
        flux_python=args.flux_python.resolve(),
        flux_repo=args.flux_repo.resolve(),
        model_name=args.model_name,
        prompt=prompt,
        ref_image_paths=ref_image_paths,
        seed=args.seed,
        out_width=args.out_width,
        out_height=args.out_height,
        match_image_size=match_image_size,
        work_dir=flux_work_dir,
        dry_run=args.dry_run,
    )

    run_info = {
        "scene_run_dir": str(scene_run_dir),
        "obj_name": args.obj_name,
        "mode": args.mode,
        "seed": args.seed,
        "model_name": args.model_name,
        "output_width": int(args.out_width),
        "output_height": int(args.out_height),
        "match_image_size": match_image_size,
        "use_rgb_crop_ref": bool(args.use_rgb_crop_ref),
        "input_images": [str(p) for p in ref_image_paths],
        "prompt": prompt,
        "best_mask_frame": frame_stem,
        "best_mask_path": str(best_mask_path),
        "best_mask_area": int(best_area),
        "rgb_path": str(rgb_path),
        "prepared_inputs": prep_info,
        "flux_work_dir": str(flux_work_dir),
        "dry_run": bool(args.dry_run),
    }

    if generated_path is not None:
        final_path = job_dir / f"{args.obj_name}_{args.mode}_seed{args.seed}.png"
        shutil.copy2(generated_path, final_path)
        run_info["flux_raw_output"] = str(generated_path)
        run_info["final_output"] = str(final_path)
        print(f"[OK] generated image: {final_path}")
    else:
        final_path = None

    job_dir.mkdir(parents=True, exist_ok=True)
    run_json = job_dir / "run_info.json"
    run_json.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")

    latest_json = mode_out_dir / "latest.json"
    latest_json.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] run metadata: {run_json}")
    print(f"[OK] latest metadata: {latest_json}")
    if final_path is not None:
        print(f"FINAL_OUTPUT={final_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
