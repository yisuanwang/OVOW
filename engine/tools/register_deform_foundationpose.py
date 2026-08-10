#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh

from fpose.estimater import FoundationPose


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Register Motion324 deform objects back to scene using FoundationPose.")
    parser.add_argument("--run-dir", type=Path, required=True, help="OPG run dir (video_pipeline_*/<NAME>)")
    parser.add_argument("--manifest", type=Path, required=True, help="motion324 outputs manifest.json")
    parser.add_argument("--mask-summary", type=Path, required=True, help="mask summary json (metadata/*_mask_summary.json)")
    parser.add_argument("--output-root", type=Path, required=True, help="motion324 output root/<NAME>")
    parser.add_argument("--min-mask-pix", type=int, default=50, help="min mask pixels to run pose")
    parser.add_argument("--iter", type=int, default=5, help="FoundationPose refinement iterations")
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=Path("@OVOW_OUTPUTS@/fpose_debug"),
        help="debug output directory for FoundationPose",
    )
    return parser.parse_args()


def _load_summary(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text())


def _load_manifest(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text())


def _mask_path(mask_dir: Path, frame_id: int) -> Path:
    return mask_dir / f"frame_{frame_id:06d}.png"


def _load_mask(mask_dir: Path, frame_id: int, shape: Tuple[int, int]) -> np.ndarray:
    mask_path = _mask_path(mask_dir, frame_id)
    if not mask_path.exists():
        return np.zeros(shape, dtype=np.uint8)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros(shape, dtype=np.uint8)
    if mask.shape[0] != shape[0] or mask.shape[1] != shape[1]:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask


def _to_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3 and frame.shape[0] == 3:
        frame = np.transpose(frame, (1, 2, 0))
    if frame.max() <= 1.5:
        frame = (frame * 255.0).clip(0, 255)
    return frame.astype(np.uint8)


def _fill_missing(poses: Dict[int, np.ndarray], num_frames: int) -> Dict[int, np.ndarray]:
    if not poses:
        return {i: np.eye(4, dtype=np.float32) for i in range(num_frames)}
    frame_ids = sorted(poses.keys())
    filled: Dict[int, np.ndarray] = {}
    for i in range(num_frames):
        if i in poses:
            filled[i] = poses[i]
        else:
            nearest = min(frame_ids, key=lambda x: abs(x - i))
            filled[i] = poses[nearest]
    return filled


def main() -> None:
    args = parse_args()

    run_dir = args.run_dir
    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)
    data = np.load(result_npz)
    video = data["video"]
    depths = data["depths"]
    intrinsics = data["intrinsics"]
    extrinsics = data["extrinsics"]
    num_frames = video.shape[0]

    summary = _load_summary(args.mask_summary)
    objects_summary = summary.get("objects", [])
    mask_root = Path(str(summary.get("mask_root", "")))

    deform_masks: Dict[str, Path] = {}
    for obj in objects_summary:
        if not isinstance(obj, dict):
            continue
        if str(obj.get("category", "")).lower() != "deform":
            continue
        name = str(obj.get("name", ""))
        mdir = Path(str(obj.get("masks_dir", "")))
        if not mdir.exists():
            mdir = mask_root / name
        deform_masks[name] = mdir

    manifest = _load_manifest(args.manifest)
    objects = manifest.get("objects", [])
    if not isinstance(objects, list):
        objects = []

    for obj in objects:
        name = str(obj.get("name", ""))
        if name not in deform_masks:
            continue
        mask_dir = deform_masks[name]

        ref_mesh_path = obj.get("ref_mesh")
        scaled_ref = args.output_root / name / "scaled_ref_mesh.obj"
        scale_json = args.output_root / name / "scale.json"
        if scale_json.exists():
            try:
                payload = json.loads(scale_json.read_text())
                candidate = Path(str(payload.get("scaled_mesh", "")))
                if candidate.exists():
                    scaled_ref = candidate
            except Exception:
                pass
        if scaled_ref.exists():
            ref_mesh_path = str(scaled_ref)
        if not ref_mesh_path:
            print(f"[Skip] {name}: ref_mesh not found")
            continue
        ref_mesh = trimesh.load(ref_mesh_path, force="mesh")
        if not isinstance(ref_mesh, trimesh.Trimesh):
            print(f"[Skip] {name}: invalid mesh")
            continue

        est = FoundationPose(
            model_pts=ref_mesh.vertices,
            model_normals=ref_mesh.vertex_normals,
            mesh=ref_mesh,
            debug=0,
            debug_dir=str(args.debug_dir / name),
            export_mesh_path=False,
        )

        H, W = depths.shape[1], depths.shape[2]
        areas = []
        for f in range(num_frames):
            mask = _load_mask(mask_dir, f, (H, W))
            areas.append(int((mask > 0).sum()))
        ref_frame = int(np.argmax(np.array(areas))) if areas else 0

        poses_cam: Dict[int, np.ndarray] = {}

        for f in range(num_frames):
            mask = _load_mask(mask_dir, f, (H, W))
            if int((mask > 0).sum()) < args.min_mask_pix:
                continue
            rgb = _to_bgr(video[f])
            depth = depths[f].astype(np.float32)
            K = intrinsics[f].astype(np.float32)
            pose_cam = est.register(K=K, rgb=rgb, depth=depth, ob_mask=(mask > 0), iteration=args.iter)
            poses_cam[f] = pose_cam.astype(np.float32)

        poses_cam = _fill_missing(poses_cam, num_frames)

        poses_world: Dict[int, np.ndarray] = {}
        for f, pose_cam in poses_cam.items():
            w_T_o = np.linalg.inv(extrinsics[f]) @ pose_cam
            poses_world[f] = w_T_o.astype(np.float32)

        out_dir = args.output_root / name
        out_dir.mkdir(parents=True, exist_ok=True)

        cam_path = out_dir / "poses_fp_cam.json"
        world_path = out_dir / "poses_fp_world.json"

        cam_path.write_text(json.dumps({str(k): v.tolist() for k, v in poses_cam.items()}, indent=2))
        world_path.write_text(json.dumps({str(k): v.tolist() for k, v in poses_world.items()}, indent=2))

        print(f"[OK] {name}: {world_path}")


if __name__ == "__main__":
    main()
