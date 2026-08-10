"""
Render a textured OBJ using precomputed poses/intrinsics to per-frame PNGs.
Supports black background or overlay onto original RGBs.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import trimesh
from tqdm import tqdm

# Make repo root importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oneposeviagen.fpose.fpose.Utils import nvdiffrast_render, make_mesh_tensors
import nvdiffrast.torch as dr


def load_json(path: Path) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def _has_uv(mesh: trimesh.Trimesh) -> bool:
    return isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals) and mesh.visual.uv is not None


def load_mesh_with_fallback(mesh_path: Path) -> Tuple[trimesh.Trimesh, str]:
    """Load mesh; if missing UVs try a nearby textured mesh; else fall back to vertex colors."""
    mesh = trimesh.load(mesh_path, force='mesh')
    if _has_uv(mesh):
        return mesh, str(mesh_path)

    # try fallback candidates that likely have UVs
    candidates = []
    # e.g., .../objects/xxx/model/middle_file/high_mesh.obj -> .../objects/xxx/mid_files/scaled_mesh.obj
    if mesh_path.parent.name == 'middle_file':
        candidates.append(mesh_path.parent.parent.parent / 'mid_files' / 'scaled_mesh.obj')
        candidates.append(mesh_path.parent.parent / 'model.obj')  # .../model/model.obj
    # also try sibling model.obj
    candidates.append(mesh_path.parent / 'model.obj')

    for cand in candidates:
        if cand.exists():
            cand_mesh = trimesh.load(cand, force='mesh')
            if _has_uv(cand_mesh):
                return cand_mesh, str(cand)

    # final fallback: strip texture visuals to avoid None UV and use vertex colors
    mesh = mesh.copy()
    mesh.visual = mesh.visual.to_color()
    return mesh, f"{mesh_path} (no UV; converted to vertex color)"


def find_rgb(rgb_dir: Path, idx: str) -> Path:
    # try zero-padded jpg first
    candidates: List[Path] = [rgb_dir / f"{int(idx):06d}.jpg", rgb_dir / f"{int(idx):06d}.png"]
    # fallbacks: non-padded
    candidates += [rgb_dir / f"{idx}.jpg", rgb_dir / f"{idx}.png"]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"RGB frame for id {idx} not found in {rgb_dir}")


def render_frames(mesh_path: Path, poses_path: Path, intrinsics_path: Path, rgb_dir: Path, out_dir: Path,
                  device: str = "cuda", background: str = "black", use_light: bool = False,
                  scale_intrinsics: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh, mesh_source = load_mesh_with_fallback(mesh_path)
    print(f"[Render] Using mesh: {mesh_source}")
    mesh_tensors = make_mesh_tensors(mesh, device=device)

    poses = load_json(poses_path)
    intrinsics = load_json(intrinsics_path)

    frame_ids = sorted(poses.keys(), key=lambda x: int(x))

    # optional intrinsics scaling if frame_meta.json (original H,W) exists
    meta_path = rgb_dir.parent / "frame_meta.json"
    meta_shape = None
    if scale_intrinsics and meta_path.exists():
        try:
            meta = load_json(meta_path)
            if 'shape' in meta and len(meta['shape']) >= 2:
                meta_shape = meta['shape']
                print(f"[Render] Detected original frame shape from {meta_path}: {meta_shape}")
        except Exception as e:
            print(f"[Render] Warning: failed to read frame_meta.json: {e}")

    # Create reusable rasterizer context
    if device.startswith('cuda'):
        glctx = dr.RasterizeCudaContext()
        context = 'cuda'
    else:
        glctx = dr.RasterizeGLContext()
        context = 'gl'

    for fid in tqdm(frame_ids, desc="Rendering"):
        pose = torch.tensor(np.array(poses[fid], dtype=np.float32), device=device).unsqueeze(0)
        K = np.array(intrinsics[fid], dtype=np.float32)

        rgb_path = find_rgb(rgb_dir, fid)
        rgb_bgr = cv2.imread(str(rgb_path))
        if rgb_bgr is None:
            raise RuntimeError(f"Failed to read RGB at {rgb_path}")
        H, W = rgb_bgr.shape[:2]

        if meta_shape is not None:
            H0, W0 = int(meta_shape[0]), int(meta_shape[1])
            sx, sy = W / W0, H / H0
            if not np.isclose(sx, 1.0) or not np.isclose(sy, 1.0):
                K = K.copy()
                K[0, 0] *= sx
                K[0, 2] *= sx
                K[1, 1] *= sy
                K[1, 2] *= sy
                # optional log
                # print(f"[Render] Scaled intrinsics by (sx={sx:.3f}, sy={sy:.3f}) for frame {fid}")

        color, depth, _ = nvdiffrast_render(
            K=K,
            H=H,
            W=W,
            ob_in_cams=pose,
            glctx=glctx,
            context=context,
            get_normal=False,
            mesh_tensors=mesh_tensors,
            output_size=(H, W),
            use_light=use_light,
        )
        color_np = (color[0].detach().cpu().numpy() * 255).astype(np.uint8)  # RGB

        if background == 'overlay':
            rgb_rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            mask = color_np.sum(axis=2) > 0  # where mesh rendered
            rgb_rgb[mask] = color_np[mask]
            out_rgb = rgb_rgb
        else:
            out_rgb = color_np

        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_dir / f"{int(fid):06d}.png"), out_bgr)


def parse_args():
    parser = argparse.ArgumentParser(description="Render OBJ with given poses/intrinsics to PNG frames")
    parser.add_argument('--mesh', required=True, type=Path, help='Path to textured OBJ')
    parser.add_argument('--poses', required=True, type=Path, help='poses.json (OpenCV world->cam 4x4)')
    parser.add_argument('--intrinsics', required=True, type=Path, help='intrinsics.json keyed by frame id')
    parser.add_argument('--rgb_dir', required=True, type=Path, help='Directory containing source RGB frames')
    parser.add_argument('--out_dir', required=True, type=Path, help='Output directory for PNGs')
    parser.add_argument('--device', default='cuda', help='cuda or cpu')
    parser.add_argument('--background', choices=['black', 'overlay'], default='black', help='black: pure render; overlay: fill background with original RGB')
    parser.add_argument('--light', action='store_true', help='Enable simple diffuse lighting')
    parser.add_argument('--scale_intrinsics', action='store_true', help='Scale K if rgb is resized (uses frame_meta.json)')
    return parser.parse_args()


def main():
    args = parse_args()
    render_frames(
        mesh_path=args.mesh,
        poses_path=args.poses,
        intrinsics_path=args.intrinsics,
        rgb_dir=args.rgb_dir,
        out_dir=args.out_dir,
        device=args.device,
        background=args.background,
        use_light=args.light,
        scale_intrinsics=args.scale_intrinsics,
    )


if __name__ == "__main__":
    main()
