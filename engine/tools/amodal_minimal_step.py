#!/usr/bin/env python3
"""
Minimal "amodal completion" step extracted from OnePoseviaGen-style inputs.

Goal:
  Given a OnePoseviaGen batch/session folder (e.g. temp_local/.../scene_19),
  use (rgb + depth + visible mask) to:
    1) estimate an occluder region (depth+mask heuristic),
    2) inpaint that occluder region (OpenCV Telea) to produce a "completed" image.

This is a *minimal runnable sample* (no diffusion, no external services).
Later you can swap the inpainting backend with your /amodal pipeline.

Example (scene_19):
  @OPG_PY@ \\
    @ENGINE_DIR@/tools/amodal_minimal_step.py \\
    --scene-session-dir @ENGINE_DIR@/temp_local/batch_run_20251211_060644/scene_19 \\
    --object "black fountain pen" \\
    --out-root /tmp/amodal_step_scene_19
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class OccluderParams:
    depth_percentile: float = 90.0
    area_threshold: int = 100
    band_dilate_iters: int = 8


@dataclass(frozen=True)
class CropParams:
    out_size: int = 518
    padding_scale: float = 1.2


@dataclass(frozen=True)
class InpaintParams:
    radius: float = 3.0
    method: str = "telea"  # telea | ns


@dataclass(frozen=True)
class Sd2InpaintParams:
    model: str = "stabilityai/stable-diffusion-2-inpainting"
    device: str = "cuda"
    dtype: str = "fp16"  # fp16 | fp32
    steps: int = 25
    guidance_scale: float = 7.5
    strength: Optional[float] = None
    seed: Optional[int] = 0
    negative_prompt: str = ""


def _read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def _read_u16_depth(path: Path) -> np.ndarray:
    dep = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if dep is None:
        raise FileNotFoundError(f"Failed to read depth: {path}")
    if dep.dtype != np.uint16:
        raise ValueError(f"Expected uint16 depth png, got {dep.dtype} from {path}")
    return dep


def _read_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    return m


def _compute_square_crop_bbox(mask: np.ndarray, padding_scale: float) -> Tuple[int, int, int, int]:
    """
    Compute a square crop bbox around mask foreground, with a padding factor.
    Returns (left, top, right, bottom) in pixel coords. Can be outside image bounds.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        # fallback: whole image
        h, w = mask.shape[:2]
        return (0, 0, w, h)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    size = max(x1 - x0, y1 - y0) * float(padding_scale)
    size = max(1.0, size)
    half = size / 2.0
    left = int(np.floor(cx - half))
    top = int(np.floor(cy - half))
    right = int(np.ceil(cx + half))
    bottom = int(np.ceil(cy + half))
    return (left, top, right, bottom)


def _crop_resize_rgb_and_masks(
    rgb_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    out_size: int,
    *,
    visible_mask: np.ndarray,
    occluder_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    rgb_pil = Image.fromarray(rgb)

    vis_pil = Image.fromarray(visible_mask.astype(np.uint8))
    occ_pil = Image.fromarray(occluder_mask.astype(np.uint8))

    rgb_crop = rgb_pil.crop(bbox).resize((out_size, out_size), Image.Resampling.LANCZOS)
    vis_crop = vis_pil.crop(bbox).resize((out_size, out_size), Image.Resampling.NEAREST)
    occ_crop = occ_pil.crop(bbox).resize((out_size, out_size), Image.Resampling.NEAREST)

    rgb_np = np.array(rgb_crop, dtype=np.uint8)
    vis_np = np.array(vis_crop, dtype=np.uint8)
    occ_np = np.array(occ_crop, dtype=np.uint8)
    return rgb_np, vis_np, occ_np


def _filter_connected_components(mask_u8: np.ndarray, area_threshold: int) -> np.ndarray:
    if mask_u8.dtype != np.uint8:
        mask_u8 = mask_u8.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    out = np.zeros_like(mask_u8, dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= int(area_threshold):
            out[labels == i] = 255
    return out


def compute_occluder_mask_from_depth(
    depth_u16: np.ndarray,
    visible_mask_u8: np.ndarray,
    params: OccluderParams,
) -> np.ndarray:
    """
    Depth+mask heuristic (compatible with OnePoseviaGen's generate_final_mask spirit).
    Returns an occluder mask uint8 {0,255} in the same resolution as depth/rgb.
    """
    if depth_u16.shape[:2] != visible_mask_u8.shape[:2]:
        visible_mask_u8 = cv2.resize(
            visible_mask_u8, (depth_u16.shape[1], depth_u16.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    object_mask = visible_mask_u8 > 128
    if int(object_mask.sum()) < 10:
        return np.zeros(depth_u16.shape[:2], dtype=np.uint8)

    object_depths = depth_u16[object_mask]
    thresh = float(np.percentile(object_depths, float(params.depth_percentile)))

    # Candidate occluder: closer-than-object pixels inside bbox (excluding object mask).
    candidate = (depth_u16 > 0) & (depth_u16 < thresh) & (~object_mask)

    x, y, w, h = cv2.boundingRect(object_mask.astype(np.uint8))
    candidate_bbox = np.zeros_like(candidate, dtype=np.uint8)
    candidate_bbox[y : y + h, x : x + w] = (candidate[y : y + h, x : x + w]).astype(np.uint8) * 255

    # Optional: restrict to a band around the object boundary to suppress background/table false positives.
    if int(params.band_dilate_iters) > 0:
        kernel = np.ones((3, 3), np.uint8)
        dil = cv2.dilate(object_mask.astype(np.uint8) * 255, kernel, iterations=int(params.band_dilate_iters))
        band = (dil > 0) & (~object_mask)
        candidate_bbox = np.where(band, candidate_bbox, 0).astype(np.uint8)

    return _filter_connected_components(candidate_bbox, params.area_threshold)


def inpaint_occluder(
    rgb_u8: np.ndarray,
    occluder_mask_u8: np.ndarray,
    params: InpaintParams,
) -> np.ndarray:
    """
    Inpaint occluder region on RGB image (uint8 RGB), return uint8 RGB.
    """
    if rgb_u8.dtype != np.uint8:
        raise ValueError("rgb_u8 must be uint8")
    if occluder_mask_u8.dtype != np.uint8:
        occluder_mask_u8 = occluder_mask_u8.astype(np.uint8)

    method = params.method.lower().strip()
    if method == "telea":
        flag = cv2.INPAINT_TELEA
    elif method in ("ns", "navier", "navier-stokes"):
        flag = cv2.INPAINT_NS
    else:
        raise ValueError(f"Unknown inpaint method: {params.method}")

    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.inpaint(bgr, occluder_mask_u8, float(params.radius), flag)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def _call_with_supported_kwargs(fn, **kwargs):
    """Call `fn` with only the kwargs it supports (robust across diffusers versions)."""
    import inspect

    sig = inspect.signature(fn)
    supported = {k: v for k, v in kwargs.items() if k in sig.parameters and v is not None}
    return fn(**supported)


def inpaint_occluder_sd2(
    rgb_u8: np.ndarray,
    occluder_mask_u8: np.ndarray,
    prompt: str,
    params: Sd2InpaintParams,
) -> np.ndarray:
    """
    Stable Diffusion 2 inpainting (diffusers) backend.
    Expects RGB uint8 image and uint8 mask {0,255}, returns RGB uint8.
    """
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "diffusers backend requested but dependencies are missing. "
            "Install `diffusers`, `accelerate`, `safetensors`, and ensure torch is available."
        ) from exc

    if params.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device={params.device} but CUDA is not available.")

    dtype = torch.float16 if params.dtype == "fp16" else torch.float32
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        params.model,
        torch_dtype=dtype,
    )
    pipe = pipe.to(params.device)

    # Memory tweaks (best-effort).
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

    image_pil = Image.fromarray(rgb_u8)
    mask_pil = Image.fromarray(occluder_mask_u8).convert("L")

    generator = None
    if params.seed is not None:
        generator = torch.Generator(device=params.device).manual_seed(int(params.seed))

    out = _call_with_supported_kwargs(
        pipe,
        prompt=prompt,
        negative_prompt=params.negative_prompt or None,
        image=image_pil,
        mask_image=mask_pil,
        num_inference_steps=int(params.steps),
        guidance_scale=float(params.guidance_scale),
        strength=float(params.strength) if params.strength is not None else None,
        generator=generator,
    )
    images = getattr(out, "images", None)
    if not images:
        raise RuntimeError("diffusers pipeline returned no images.")
    return np.array(images[0].convert("RGB"), dtype=np.uint8)


def _whiten_background(rgb_u8: np.ndarray, keep_mask_u8: np.ndarray) -> np.ndarray:
    out = rgb_u8.copy()
    bg = keep_mask_u8 <= 0
    out[bg] = 255
    return out


def _resolve_frame_paths(scene_session_dir: Path, frame: int) -> Tuple[Path, Path]:
    rgb_path = scene_session_dir / "rgb" / f"{frame:06d}.jpg"
    depth_path = scene_session_dir / "depth" / f"{frame:06d}.png"
    if not rgb_path.exists():
        raise FileNotFoundError(f"Missing rgb frame: {rgb_path}")
    if not depth_path.exists():
        raise FileNotFoundError(f"Missing depth frame: {depth_path}")
    return rgb_path, depth_path


def _resolve_object_visible_mask(object_dir: Path, frame: int) -> Path:
    mask_path = object_dir / "masks" / f"{frame:06d}.png"
    if mask_path.exists():
        return mask_path
    # Fallback: derive visible mask from final_mask if available (188=object)
    final_mask_path = object_dir / "final_mask.png"
    if final_mask_path.exists():
        return final_mask_path
    raise FileNotFoundError(f"Missing mask for object: {object_dir}")


def _load_visible_mask_u8(mask_path: Path) -> np.ndarray:
    m = _read_mask(mask_path)
    # If it's a final_mask.png (188/255/0), treat 188 as object.
    unique = np.unique(m)
    if len(unique) <= 4 and 188 in unique:
        out = np.zeros_like(m, dtype=np.uint8)
        out[m == 188] = 255
        return out
    # Otherwise assume standard binary mask (0/255).
    return (m > 0).astype(np.uint8) * 255


def process_one_object(
    scene_session_dir: Path,
    object_name: str,
    frame: int,
    out_root: Path,
    *,
    occ_params: OccluderParams,
    crop_params: CropParams,
    inpaint_params: InpaintParams,
    sd2_params: Optional[Sd2InpaintParams],
    backend: str,
    save_debug: bool,
) -> Path:
    rgb_path, depth_path = _resolve_frame_paths(scene_session_dir, frame)
    object_dir = scene_session_dir / "objects" / object_name
    if not object_dir.exists():
        raise FileNotFoundError(f"Object dir not found: {object_dir}")

    visible_mask_path = _resolve_object_visible_mask(object_dir, frame)

    rgb_bgr = _read_bgr(rgb_path)
    depth_u16 = _read_u16_depth(depth_path)
    visible_mask_u8 = _load_visible_mask_u8(visible_mask_path)
    if visible_mask_u8.shape[:2] != rgb_bgr.shape[:2]:
        visible_mask_u8 = cv2.resize(
            visible_mask_u8, (rgb_bgr.shape[1], rgb_bgr.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    if depth_u16.shape[:2] != rgb_bgr.shape[:2]:
        # depth is expected to be aligned with session rgb; keep consistent by resizing depth to rgb.
        depth_u16 = cv2.resize(depth_u16, (rgb_bgr.shape[1], rgb_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

    occluder_mask_u8 = compute_occluder_mask_from_depth(depth_u16, visible_mask_u8, occ_params)
    union_mask_u8 = np.maximum(visible_mask_u8, occluder_mask_u8)

    bbox = _compute_square_crop_bbox(union_mask_u8 > 0, crop_params.padding_scale)
    rgb_crop, vis_crop, occ_crop = _crop_resize_rgb_and_masks(
        rgb_bgr,
        bbox,
        crop_params.out_size,
        visible_mask=visible_mask_u8,
        occluder_mask=occluder_mask_u8,
    )
    union_crop = np.maximum(vis_crop, occ_crop)

    # Input "occluded"/incomplete view (keep union area, whiten outside).
    input_img = _whiten_background(rgb_crop, union_crop)
    if backend == "opencv":
        completed_rgb = inpaint_occluder(input_img, occ_crop, inpaint_params)
    elif backend == "sd2":
        if sd2_params is None:
            raise ValueError("sd2 backend requires sd2_params")
        completed_rgb = inpaint_occluder_sd2(input_img, occ_crop, object_name, sd2_params)
    else:
        raise ValueError(f"Unknown backend: {backend}")
    output_img = _whiten_background(completed_rgb, union_crop)

    out_dir = out_root / object_name
    out_dir.mkdir(parents=True, exist_ok=True)

    input_path = out_dir / "input_occluded.png"
    output_path = out_dir / "output_completed.png"
    Image.fromarray(input_img).save(input_path)
    Image.fromarray(output_img).save(output_path)
    # Helpful for downstream 3D: an RGBA with union alpha (visible+filled region).
    rgba = np.dstack([output_img, (union_crop > 0).astype(np.uint8) * 255])
    Image.fromarray(rgba).convert("RGBA").save(out_dir / "output_completed_rgba.png")

    if save_debug:
        Image.fromarray(vis_crop).save(out_dir / "visible_mask.png")
        Image.fromarray(occ_crop).save(out_dir / "occluder_mask.png")
        Image.fromarray(union_crop).save(out_dir / "union_mask.png")

        meta = {
            "scene_session_dir": str(scene_session_dir),
            "object": object_name,
            "frame": frame,
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "visible_mask_path": str(visible_mask_path),
            "occluder_params": asdict(occ_params),
            "crop_params": asdict(crop_params),
            "inpaint_params": asdict(inpaint_params),
            "sd2_params": asdict(sd2_params) if sd2_params is not None else None,
            "backend": backend,
            "stats": {
                "visible_px": int((visible_mask_u8 > 0).sum()),
                "occluder_px": int((occluder_mask_u8 > 0).sum()),
                "union_px": int((union_mask_u8 > 0).sum()),
                "crop_bbox_xyxy": list(map(int, bbox)),
            },
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return output_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimal amodal completion step (depth+mask -> inpaint).")
    p.add_argument("--scene-session-dir", type=Path, required=True, help="OnePoseviaGen session dir (e.g. .../scene_19)")
    p.add_argument("--object", type=str, default="", help="Object name (subfolder under objects/). If empty, process all.")
    p.add_argument("--frame", type=int, default=0, help="Frame index (default: 0)")
    p.add_argument("--out-root", type=Path, default=None, help="Output root dir (default: <scene-session-dir>/amodal_step_minimal)")
    p.add_argument("--backend", type=str, default="opencv", choices=["opencv", "sd2"], help="Inpainting backend.")
    p.add_argument("--no-debug", action="store_true", help="Do not save debug masks/meta.json")

    # Occluder params
    p.add_argument("--depth-percentile", type=float, default=90.0)
    p.add_argument("--area-threshold", type=int, default=100)
    p.add_argument("--band-dilate-iters", type=int, default=8)

    # Crop params
    p.add_argument("--out-size", type=int, default=518)
    p.add_argument("--padding-scale", type=float, default=1.2)

    # Inpaint params
    p.add_argument("--inpaint-radius", type=float, default=3.0)
    p.add_argument("--inpaint-method", type=str, default="telea", choices=["telea", "ns"])

    # SD2 params (backend=sd2)
    p.add_argument("--sd2-model", type=str, default="stabilityai/stable-diffusion-2-inpainting")
    p.add_argument("--sd2-device", type=str, default="cuda")
    p.add_argument("--sd2-dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--sd2-steps", type=int, default=25)
    p.add_argument("--sd2-guidance", type=float, default=7.5)
    p.add_argument("--sd2-strength", type=float, default=None)
    p.add_argument("--sd2-seed", type=int, default=0)
    p.add_argument("--sd2-negative-prompt", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    scene_session_dir: Path = args.scene_session_dir.resolve()
    out_root = (args.out_root or (scene_session_dir / "amodal_step_minimal")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    occ_params = OccluderParams(
        depth_percentile=float(args.depth_percentile),
        area_threshold=int(args.area_threshold),
        band_dilate_iters=int(args.band_dilate_iters),
    )
    crop_params = CropParams(out_size=int(args.out_size), padding_scale=float(args.padding_scale))
    inpaint_params = InpaintParams(radius=float(args.inpaint_radius), method=str(args.inpaint_method))
    sd2_params: Optional[Sd2InpaintParams] = None
    if args.backend == "sd2":
        sd2_params = Sd2InpaintParams(
            model=str(args.sd2_model),
            device=str(args.sd2_device),
            dtype=str(args.sd2_dtype),
            steps=int(args.sd2_steps),
            guidance_scale=float(args.sd2_guidance),
            strength=float(args.sd2_strength) if args.sd2_strength is not None else None,
            seed=int(args.sd2_seed) if args.sd2_seed is not None else None,
            negative_prompt=str(args.sd2_negative_prompt),
        )
    save_debug = not bool(args.no_debug)

    objects_dir = scene_session_dir / "objects"
    if not objects_dir.exists():
        raise FileNotFoundError(f"Missing objects dir: {objects_dir}")

    if args.object:
        obj_names = [args.object]
    else:
        obj_names = sorted([p.name for p in objects_dir.iterdir() if p.is_dir()])

    outputs = []
    for obj_name in obj_names:
        out_path = process_one_object(
            scene_session_dir,
            obj_name,
            int(args.frame),
            out_root,
            occ_params=occ_params,
            crop_params=crop_params,
            inpaint_params=inpaint_params,
            sd2_params=sd2_params,
            backend=str(args.backend),
            save_debug=save_debug,
        )
        outputs.append(str(out_path))

    (out_root / "outputs.txt").write_text("\n".join(outputs) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {len(outputs)} completed image(s) under: {out_root}")


if __name__ == "__main__":
    main()
