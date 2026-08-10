#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from oneposeviagen.scripts.render_normals import render_high_model_to_normal_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render deform scale-check overlay video (normals on RGB).")
    parser.add_argument("--run-dir", type=Path, required=True, help="OPG run dir (video_pipeline_*/<NAME>)")
    parser.add_argument("--object-name", type=str, required=True, help="deform object name")
    parser.add_argument(
        "--motion-output-root",
        type=Path,
        required=True,
        help="motion324 output root/<NAME>",
    )
    parser.add_argument("--poses-cam", type=Path, default=None, help="poses_fp_cam.json (camera-space)")
    parser.add_argument("--mesh", type=Path, default=None, help="scaled_ref_mesh.obj (fallback to scale.json)")
    parser.add_argument("--output", type=Path, default=None, help="output mp4")
    parser.add_argument("--fps", type=float, default=10.0, help="fps override")
    return parser.parse_args()


def _load_intrinsics(path: Path, num_frames: int) -> List[np.ndarray]:
    data = json.loads(path.read_text())
    intr_list: List[np.ndarray] = []
    if isinstance(data, dict):
        keys = sorted(data.keys(), key=lambda x: int(x) if str(x).isdigit() else x)
        for i in range(num_frames):
            key = str(i)
            if key not in data:
                key = keys[0]
            intr_list.append(np.asarray(data[key], dtype=np.float32))
    elif isinstance(data, list):
        for i in range(num_frames):
            idx = min(i, len(data) - 1)
            intr_list.append(np.asarray(data[idx], dtype=np.float32))
    else:
        raise ValueError("Invalid intrinsics.json format")
    return intr_list


def _load_poses(path: Path, num_frames: int) -> List[np.ndarray]:
    data = json.loads(path.read_text())
    poses: Dict[int, np.ndarray] = {}
    for k, v in data.items():
        try:
            idx = int(k)
        except Exception:
            continue
        poses[idx] = np.asarray(v, dtype=np.float32)
    if not poses:
        raise RuntimeError(f"No poses found in {path}")
    frame_ids = sorted(poses.keys())
    filled: List[np.ndarray] = []
    for i in range(num_frames):
        if i in poses:
            filled.append(poses[i])
        else:
            nearest = min(frame_ids, key=lambda x: abs(x - i))
            filled.append(poses[nearest])
    return filled


def _rgb_paths(run_dir: Path) -> List[Path]:
    rgb_dir = run_dir / "rgb"
    if not rgb_dir.exists():
        raise FileNotFoundError(rgb_dir)
    exts = ("*.jpg", "*.png", "*.jpeg")
    paths = []
    for ext in exts:
        paths.extend(rgb_dir.glob(ext))
    def _key(p: Path) -> int:
        try:
            return int(p.stem)
        except Exception:
            return 0
    return sorted(paths, key=_key)


def _pick_mesh(obj_root: Path) -> Path:
    scaled_ref = obj_root / "scaled_ref_mesh.obj"
    if scaled_ref.exists():
        return scaled_ref
    scale_json = obj_root / "scale.json"
    if scale_json.exists():
        try:
            data = json.loads(scale_json.read_text())
            candidate = Path(str(data.get("scaled_mesh", "")))
            if candidate.exists():
                return candidate
        except Exception:
            pass
    raise FileNotFoundError("scaled_ref_mesh.obj not found")


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    name = run_dir.name
    obj_root = args.motion_output_root / name / args.object_name
    obj_root.mkdir(parents=True, exist_ok=True)

    poses_cam = args.poses_cam or (obj_root / "poses_fp_cam.json")
    if not poses_cam.exists():
        raise FileNotFoundError(poses_cam)

    mesh_path = args.mesh or _pick_mesh(obj_root)
    if not mesh_path.exists():
        raise FileNotFoundError(mesh_path)

    rgb_paths = _rgb_paths(run_dir)
    num_frames = len(rgb_paths)

    intr_path = run_dir / "intrinsics.json"
    if not intr_path.exists():
        raise FileNotFoundError(intr_path)
    intr_list = _load_intrinsics(intr_path, num_frames)
    poses = _load_poses(poses_cam, num_frames)

    out_path = args.output or (obj_root / "pose_result" / "normal_video_converted.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    render_high_model_to_normal_video(
        poses,
        [str(p) for p in rgb_paths],
        intr_list,
        str(mesh_path),
        str(out_path),
        fps=args.fps,
        device="cuda",
    )
    print(f"[OK] Wrote: {out_path}")


if __name__ == "__main__":
    main()
