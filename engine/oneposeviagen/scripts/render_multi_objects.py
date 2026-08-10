#!/usr/bin/env python
"""
Render multiple objects into a single frame using their poses/intrinsics.
Supports black background or compositing onto the original RGB.
Outputs one PNG per frame.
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
from tqdm import tqdm
import nvdiffrast.torch as dr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oneposeviagen.fpose.fpose.Utils import nvdiffrast_render, make_mesh_tensors
from oneposeviagen.scripts.render_rgb_views import load_mesh_with_fallback, find_rgb


def load_json(path: Path) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def pick_mesh_path(obj_dir: Path) -> Path:
    """Choose the best mesh candidate in an object directory."""
    candidates: List[Path] = []
    candidates.append(obj_dir / "mid_files" / "scaled_mesh.obj")
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"No mesh found in {obj_dir}")


def render_multi(objects_root: Path, intrinsics_path: Path, rgb_dir: Path, out_dir: Path,
                 device: str = "cuda", background: str = "black", use_light: bool = False,
                 scale_intrinsics: bool = False, pose_name: str = "poses.json"):
    out_dir.mkdir(parents=True, exist_ok=True)

    intrinsics = load_json(intrinsics_path)

    # load per-object data
    obj_dirs = sorted([d for d in objects_root.iterdir() if d.is_dir()])
    objects = []
    for d in obj_dirs:
        pose_path = d / "pose_result" / pose_name
        if not pose_path.exists():
            fallback = d / "pose_result" / "poses.json"
            if pose_name != "poses.json" and fallback.exists():
                print(f"[Fallback] {d} missing {pose_name}, use poses.json")
                pose_path = fallback
            else:
                print(f"[Skip] {d} missing {pose_name}")
                continue
        poses = load_json(pose_path)
        mesh_path = pick_mesh_path(d)
        mesh, mesh_src = load_mesh_with_fallback(mesh_path)
        mesh_tensors = make_mesh_tensors(mesh, device=device)
        objects.append({
            'name': d.name,
            'poses': poses,
            'mesh_tensors': mesh_tensors,
            'mesh_src': mesh_src,
        })
        print(f"[Load] {d.name}: poses {len(poses)}, mesh {mesh_src}")

    if not objects:
        raise RuntimeError("No valid objects to render")

    # frame ids intersection
    frame_ids = set(objects[0]['poses'].keys())
    for obj in objects[1:]:
        frame_ids &= set(obj['poses'].keys())
    if not frame_ids:
        raise RuntimeError("No common frame ids across objects")
    frame_ids = sorted(frame_ids, key=lambda x: int(x))
    print(f"[Info] Rendering {len(frame_ids)} frames: {frame_ids}")

    # optional intrinsics scaling
    meta_shape = None
    meta_path = rgb_dir.parent / "frame_meta.json"
    if scale_intrinsics and meta_path.exists():
        try:
            meta = load_json(meta_path)
            if 'shape' in meta and len(meta['shape']) >= 2:
                meta_shape = meta['shape']
                print(f"[Render] Detected original frame shape from {meta_path}: {meta_shape}")
        except Exception as e:
            print(f"[Render] Warning: failed to read frame_meta.json: {e}")

    # context
    if device.startswith('cuda'):
        glctx = dr.RasterizeCudaContext()
        context = 'cuda'
    else:
        glctx = dr.RasterizeGLContext()
        context = 'gl'

    for fid in tqdm(frame_ids, desc="Rendering multi-objects"):
        rgb_path = find_rgb(rgb_dir, fid)
        rgb_bgr = cv2.imread(str(rgb_path))
        if rgb_bgr is None:
            raise RuntimeError(f"Failed to read RGB at {rgb_path}")
        H, W = rgb_bgr.shape[:2]

        # base canvas
        if background == 'rgb':
            base_rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        else:
            base_rgb = np.zeros_like(rgb_bgr[..., ::-1])  # RGB zeros

        for obj in objects:
            pose = torch.tensor(np.array(obj['poses'][fid], dtype=np.float32), device=device).unsqueeze(0)
            K = np.array(intrinsics[fid], dtype=np.float32)

            if meta_shape is not None:
                H0, W0 = int(meta_shape[0]), int(meta_shape[1])
                sx, sy = W / W0, H / H0
                if not np.isclose(sx, 1.0) or not np.isclose(sy, 1.0):
                    K = K.copy()
                    K[0, 0] *= sx; K[0, 2] *= sx
                    K[1, 1] *= sy; K[1, 2] *= sy

            color, depth, _ = nvdiffrast_render(
                K=K,
                H=H,
                W=W,
                ob_in_cams=pose,
                glctx=glctx,
                context=context,
                get_normal=False,
                mesh_tensors=obj['mesh_tensors'],
                output_size=(H, W),
                use_light=use_light,
            )
            color_np = (color[0].detach().cpu().numpy() * 255).astype(np.uint8)  # RGB
            mask = color_np.sum(axis=2) > 0
            base_rgb[mask] = color_np[mask]

        out_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_dir / f"{int(fid):06d}.png"), out_bgr)


def parse_args():
    parser = argparse.ArgumentParser(description="Render multiple objects into one frame")
    parser.add_argument('--objects_root', required=True, type=Path, help='Directory containing object subfolders')
    parser.add_argument('--intrinsics', required=True, type=Path, help='scene intrinsics.json')
    parser.add_argument('--rgb_dir', required=True, type=Path, help='RGB frames directory')
    parser.add_argument('--out_dir', required=True, type=Path, help='Output directory for combined frames')
    parser.add_argument('--device', default='cuda', help='cuda or cpu')
    parser.add_argument('--background', choices=['black', 'rgb'], default='black', help='black: render on black; rgb: composite on original RGB')
    parser.add_argument('--light', action='store_true', help='Enable diffuse lighting')
    parser.add_argument('--scale_intrinsics', action='store_true', help='Scale K if rgb resized (uses frame_meta.json)')
    parser.add_argument('--pose_name', default='poses.json', help='Pose json filename under pose_result (default: poses.json)')
    return parser.parse_args()


def main():
    args = parse_args()
    render_multi(
        objects_root=args.objects_root,
        intrinsics_path=args.intrinsics,
        rgb_dir=args.rgb_dir,
        out_dir=args.out_dir,
        device=args.device,
        background=args.background,
        use_light=args.light,
        scale_intrinsics=args.scale_intrinsics,
        pose_name=args.pose_name,
    )


if __name__ == "__main__":
    main()
