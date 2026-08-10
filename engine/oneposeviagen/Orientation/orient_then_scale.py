import os
import sys
import glob
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh

# make project root importable
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ensure pose_refinement package-local imports (Utils, etc.) are visible
POSE_REFINE_DIR = Path(__file__).resolve().parent / "orientation_estimation" / "pose_refinement"
if str(POSE_REFINE_DIR) not in sys.path:
    sys.path.insert(0, str(POSE_REFINE_DIR))

# --- import Orientation Estimation components ---
from oneposeviagen.Orientation.orientation_estimation.pose_refinement.estimater import (
    FoundationPose,
    ScorePredictor,
    PoseRefinePredictor,
)
from oneposeviagen.Orientation.orientation_estimation.pose_refinement.datareader import (
    YcbineoatReader,
)
import kaolin as _  # ensure kaolin is initialized if available
import nvdiffrast.torch as dr

# --- torch hub will load local dinov2 ---
from PIL import Image
import torchvision.transforms as T
import torch.nn as nn


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _load_K(k_path: Path) -> np.ndarray:
    if k_path.suffix == ".json":
        with open(k_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        k = np.array(data["0"]).reshape(3, 3)
    else:
        k = np.loadtxt(k_path).reshape(3, 3)
    return k.astype(np.float32)


def _copy_rgb_depth_mask(rgb_path: Path, depth_path: Path, mask_path: Path, dst_root: Path):
    rgb_dst = dst_root / "rgb" / "000000.png"
    depth_dst = dst_root / "depth" / "000000.png"
    mask_dst = dst_root / "masks" / "000000.png"
    _ensure_dir(rgb_dst.parent)
    _ensure_dir(depth_dst.parent)
    _ensure_dir(mask_dst.parent)

    rgb = cv2.imread(str(rgb_path))
    if rgb is None:
        raise FileNotFoundError(rgb_path)
    cv2.imwrite(str(rgb_dst), rgb)

    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(depth_path)
    cv2.imwrite(str(depth_dst), depth)

    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(mask_path)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask_bin = (mask > 0).astype(np.uint8) * 255
    cv2.imwrite(str(mask_dst), mask_bin)
    return rgb_dst, depth_dst, mask_dst


def _run_orientation_estimation(mesh_path: Path, input_root: Path, ckpt_root: Path, debug: int = 2):
    # Mirror of run_demo.py + dinov2_pose.py but in-process
    test_scene_dir = input_root
    output_dir = input_root / "foundationpose_outputs"
    _ensure_dir(output_dir)
    mesh = trimesh.load(mesh_path, force="mesh")

    # mesh normalization (same as default run_demo)
    bbox_min, bbox_max = mesh.bounds
    center = (bbox_min + bbox_max) / 2
    scale = np.max(bbox_max - bbox_min)
    mesh.apply_translation(-center)
    mesh.apply_scale(1.0 / scale)

    scorer = ScorePredictor(ckpt_root_dir=str(ckpt_root / "pose_refinement" / "ckpts"))
    refiner = PoseRefinePredictor(ckpt_root_dir=str(ckpt_root / "pose_refinement" / "ckpts"))
    glctx = dr.RasterizeCudaContext()
    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=str(output_dir),
        debug=debug,
        glctx=glctx,
        bg_color="black",
        object_level=True,
        rgb_only=True,
        crop_ratio=1.8,
    )

    reader = YcbineoatReader(video_dir=str(test_scene_dir), shorter_side=None, zfar=np.inf)
    poses = []
    _ensure_dir(output_dir / "ob_in_cam")
    for i in range(len(reader.color_files)):
        color = reader.get_color(i)
        depth = reader.get_depth(i)
        mask = reader.get_mask(i).astype(bool)
        if i == 0:
            pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=mask, iteration=5)
        else:
            pose = est.track_one(rgb=color, depth=depth, K=reader.K, iteration=2)
        np.savetxt(output_dir / "ob_in_cam" / f"{reader.id_strs[i]}.txt", pose.reshape(4, 4))
        poses.append(pose.reshape(4, 4))
    # save K for pose selection
    _ensure_dir(output_dir / "refiner")
    np.savetxt(output_dir / "refiner" / "K.txt", reader.K)
    return output_dir, poses


def _pose_selection_dinov2(output_dir: Path, test_image: Path, ckpt_root: Path):
    refiner_dir = output_dir / "refiner"
    rgbA_files = sorted(refiner_dir.glob("rgbA_vis_*.png"))
    if not rgbA_files:
        raise RuntimeError("No rgbA_vis_*.png found for pose selection.")
    num_frames = len(rgbA_files)

    # torch.hub expects the directory that directly contains hubconf.py
    dinov2_repo_root = ckpt_root / "pose_selection" / "facebookresearch_dinov2_main"
    if not (dinov2_repo_root / "hubconf.py").exists():
        alt = dinov2_repo_root / "facebookresearch_dinov2_main"
        if (alt / "hubconf.py").exists():
            dinov2_repo_root = alt
    dinov2_model = torch.hub.load(str(dinov2_repo_root), "dinov2_vitl14_reg", source="local")
    dinov2_model.eval().cuda()

    def _score(idx):
        rgbA_path = refiner_dir / f"rgbA_vis_{idx}.png"
        rgbB_path = refiner_dir / f"rgbB_vis_{idx}.png"
        rgbA = Image.open(rgbA_path).convert("RGB")
        rgbB = Image.open(rgbB_path).convert("RGB")
        image_transforms = T.Compose(
            [
                T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        a = image_transforms(rgbA)[:3].unsqueeze(0).cuda()
        b = image_transforms(rgbB)[:3].unsqueeze(0).cuda()
        with torch.no_grad():
            fa = dinov2_model.forward_features(a)["x_norm_patchtokens"]
            fb = dinov2_model.forward_features(b)["x_norm_patchtokens"]
            mse_loss = nn.MSELoss()
            return (1 - mse_loss(fa, fb)).item()

    scores = [ _score(i) for i in range(num_frames) ]
    best_id = int(np.argmax(scores))

    out_dir = output_dir.parent / "orientation_estimation_results"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    _ensure_dir(out_dir)

    shutil.copy(refiner_dir / f"ob_in_cam_{best_id}.txt", out_dir / "ob_in_cam.txt")
    shutil.copy(refiner_dir / f"rgbA_vis_{best_id}.png", out_dir / "rgbA_vis.png")
    shutil.copy(refiner_dir / f"rgbB_vis_{best_id}.png", out_dir / "rgbB_vis.png")

    ob_in_cam = np.loadtxt(out_dir / "ob_in_cam.txt")
    K = np.loadtxt(refiner_dir / "K.txt")
    color_rgb = np.array(Image.open(test_image))[:, :, :3]
    vis = _draw_xyz_axis(color_rgb, ob_in_cam, K, scale=0.5)
    cv2.imwrite(str(out_dir / "vis.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    return out_dir, scores, best_id


def _draw_xyz_axis(img_rgb, ob_in_cam, K, scale=0.5, thickness=3):
    def proj(pt):
        pt = pt.reshape(4, 1)
        p2 = K @ ((ob_in_cam @ pt)[:3, :])
        p2 = p2.flatten()
        return (p2[:2] / p2[2]).round().astype(int)

    origin = tuple(proj(np.array([0, 0, 0, 1], dtype=float)))
    axes = [
        (np.array([scale, 0, 0, 1]), (255, 0, 0)),  # X red (RGB)
        (np.array([0, scale, 0, 1]), (0, 255, 0)),  # Y green
        (np.array([0, 0, scale, 1]), (0, 0, 255)),  # Z blue
    ]
    canvas = img_rgb.copy()
    for pt, col in axes:
        dst = tuple(proj(pt))
        cv2.arrowedLine(canvas, origin, dst, col, thickness, tipLength=0.1)
    return canvas


def _compute_scale(mesh: trimesh.Trimesh, depth_path: Path, mask_path: Path, K: np.ndarray,
                   R_cam_obj: np.ndarray, max_points=20000, mesh_samples=50000, q_lo=0.05, q_hi=0.95):
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(depth_path)
    depth = depth.astype(np.float32) / 1000.0
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(mask_path)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = mask > 0

    h, w = depth.shape[:2]
    yy, xx = np.where(mask)
    if len(xx) == 0:
        raise RuntimeError("Mask is empty.")
    z = depth[yy, xx]
    valid = z > 1e-4
    xx = xx[valid]
    yy = yy[valid]
    z = z[valid]
    if len(z) == 0:
        raise RuntimeError("No valid depth in mask.")

    if len(z) > max_points:
        sel = np.random.choice(len(z), max_points, replace=False)
        xx, yy, z = xx[sel], yy[sel], z[sel]

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (xx - cx) * z / fx
    y = (yy - cy) * z / fy
    P_cam = np.stack([x, y, z], axis=1)
    P_obj = (R_cam_obj.T @ P_cam.T).T  # rotate into mesh frame

    # mesh sampling
    verts, _ = trimesh.sample.sample_surface(mesh, mesh_samples)

    # center both
    P0 = P_obj - P_obj.mean(axis=0, keepdims=True)
    V0 = verts - verts.mean(axis=0, keepdims=True)

    scales = []
    for axis in range(3):
        ext_v = np.quantile(V0[:, axis], q_hi) - np.quantile(V0[:, axis], q_lo)
        ext_p = np.quantile(P0[:, axis], q_hi) - np.quantile(P0[:, axis], q_lo)
        if ext_v > 1e-6 and ext_p > 1e-6:
            scales.append(ext_p / ext_v)
    if not scales:
        raise RuntimeError("Failed to compute scale; degenerate extents.")
    scale = float(np.median(scales))
    return scale


def orient_then_scale(
    object_dir: Path,
    scene_dir: Path,
    ckpt_root: Path,
    frame: int = 0,
    out_dir: Path = None,
    use_existing_ob: Path = None,
):
    object_dir = object_dir.resolve()
    scene_dir = scene_dir.resolve()
    if out_dir is None:
        out_dir = object_dir / "oe_scale"
    out_dir = out_dir.resolve()
    _ensure_dir(out_dir)

    mesh_path = object_dir / "model" / "model.obj"
    rgb_path = scene_dir / "rgb" / f"{frame:06d}.jpg"
    depth_path = scene_dir / "depth" / f"{frame:06d}.png"
    mask_path = object_dir / "masks" / f"{frame:06d}.png"

    # prefer anchor_file/intrinsic.txt, fallback to intrinsics.json
    k_path = object_dir / "anchor_file" / "intrinsic.txt"
    if not k_path.exists():
        k_path = scene_dir / "intrinsics.json"
    K = _load_K(k_path)

    # prepare OE input
    fp_inputs = out_dir / "foundationpose_inputs"
    _copy_rgb_depth_mask(rgb_path, depth_path, mask_path, fp_inputs)
    np.savetxt(fp_inputs / "cam_K.txt", K, fmt="%.6f")

    # Orientation Estimation
    if use_existing_ob is None:
        fp_outputs, _ = _run_orientation_estimation(mesh_path, fp_inputs, ckpt_root, debug=3)
        oe_results, _, best_id = _pose_selection_dinov2(fp_outputs, rgb_path, ckpt_root)
        ob_path = oe_results / "ob_in_cam.txt"
    else:
        ob_path = use_existing_ob
        oe_results = out_dir / "orientation_estimation_results"
        _ensure_dir(oe_results)
        shutil.copy(ob_path, oe_results / "ob_in_cam.txt")

    ob_in_cam = np.loadtxt(ob_path)
    R = ob_in_cam[:3, :3]

    # scale estimation
    mesh = trimesh.load(mesh_path, force="mesh")
    scale = _compute_scale(mesh, depth_path, mask_path, K, R)
    mesh.apply_scale(scale)
    mesh.export(out_dir / "scaled_mesh.obj")
    with open(out_dir / "scale.txt", "w", encoding="utf-8") as f:
        f.write(f"{scale:.8f}\n")

    # optional: save combined pose with scale
    S = np.eye(4, dtype=np.float32)
    S[:3, :3] *= scale
    M = S @ ob_in_cam
    np.savetxt(out_dir / "scaled_ob_in_cam.txt", M)

    return {
        "scaled_mesh": str(out_dir / "scaled_mesh.obj"),
        "scale": scale,
        "ob_in_cam": str(ob_path),
        "scaled_ob_in_cam": str(out_dir / "scaled_ob_in_cam.txt"),
    }


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Single-process Orientation Estimation + scale recovery")
    parser.add_argument("--object_dir", type=str, required=True, help="Path to object dir (contains model/, masks/, anchor_file/)")
    parser.add_argument("--scene_dir", type=str, required=True, help="Path to scene dir (contains rgb/, depth/, intrinsics.json)")
    parser.add_argument("--ckpt_root", type=str, required=True, help="Orientation Estimation checkpoints root")
    parser.add_argument("--frame", type=int, default=0, help="Anchor frame index, default 0")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default: object_dir/oe_scale)")
    parser.add_argument("--ob_in_cam", type=str, default=None, help="Use existing ob_in_cam.txt instead of running OE")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    res = orient_then_scale(
        object_dir=Path(args.object_dir),
        scene_dir=Path(args.scene_dir),
        ckpt_root=Path(args.ckpt_root),
        frame=args.frame,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        use_existing_ob=Path(args.ob_in_cam) if args.ob_in_cam else None,
    )
    print(json.dumps(res, indent=2))
