#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply per-frame world poses to deform mesh frames and export world-space OBJ sequence."
    )
    parser.add_argument("--mesh-frames", type=Path, required=True, help="Directory with frame_*.obj mesh sequence")
    parser.add_argument("--poses-world", type=Path, required=True, help="Per-frame world poses json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output world mesh directory")
    parser.add_argument("--scale-json", type=Path, default=None, help="Optional scale.json with key scale")
    parser.add_argument("--scale", type=float, default=None, help="Optional explicit uniform scale")
    parser.add_argument("--frame-glob", type=str, default="frame_*.obj", help="Glob for mesh frame files")
    parser.add_argument("--num-frames", type=int, default=-1, help="Override output frame count; <=0 uses poses")
    parser.add_argument(
        "--mapping-out",
        type=Path,
        default=None,
        help="Optional output json for frame mapping metadata (default: <output-dir>/mapping.json)",
    )
    return parser.parse_args()


def _parse_frame_id(path: Path) -> int | None:
    stem = path.stem
    # Typical names: frame_000123, frame_000123_world
    for part in reversed(stem.split("_")):
        if part.isdigit():
            return int(part)
    digits = "".join(ch if ch.isdigit() else " " for ch in stem).split()
    if digits:
        return int(digits[-1])
    return None


def _load_pose_map(path: Path) -> Dict[int, np.ndarray]:
    data = json.loads(path.read_text())
    pose_map: Dict[int, np.ndarray] = {}
    for k, v in data.items():
        try:
            frame = int(k)
        except Exception:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.shape != (4, 4):
            continue
        pose_map[frame] = arr
    if not pose_map:
        raise ValueError(f"No valid 4x4 poses in {path}")
    return pose_map


def _nearest_key(target: int, keys: List[int]) -> int:
    return min(keys, key=lambda x: abs(x - target))


def _mesh_from_path(path: Path) -> trimesh.Trimesh:
    # Keep original topology ordering to avoid per-frame vertex-count drift.
    mesh = trimesh.load(str(path), force="mesh", process=False, maintain_order=True)
    if isinstance(mesh, trimesh.Scene):
        geos = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geos:
            raise RuntimeError(f"No geometry in scene mesh: {path}")
        mesh = trimesh.util.concatenate(geos)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    return mesh


def _load_scale(args: argparse.Namespace) -> float:
    if args.scale is not None:
        return float(args.scale)
    if args.scale_json is None:
        return 1.0
    payload = json.loads(args.scale_json.read_text())
    return float(payload.get("scale", 1.0))


def main() -> None:
    args = parse_args()

    if not args.mesh_frames.exists():
        raise FileNotFoundError(args.mesh_frames)
    if not args.poses_world.exists():
        raise FileNotFoundError(args.poses_world)
    if args.scale_json is not None and not args.scale_json.exists():
        raise FileNotFoundError(args.scale_json)

    pose_map = _load_pose_map(args.poses_world)
    pose_ids = sorted(pose_map.keys())

    mesh_map: Dict[int, Path] = {}
    for path in sorted(args.mesh_frames.glob(args.frame_glob)):
        fid = _parse_frame_id(path)
        if fid is None:
            continue
        mesh_map[fid] = path
    if not mesh_map:
        raise FileNotFoundError(f"No mesh frames found in {args.mesh_frames} (glob={args.frame_glob})")
    mesh_ids = sorted(mesh_map.keys())

    num_frames = int(args.num_frames)
    if num_frames <= 0:
        num_frames = max(pose_ids) + 1

    scale = _load_scale(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mapping_out = args.mapping_out or (args.output_dir / "mapping.json")

    mapping: Dict[str, Dict[str, object]] = {}

    for frame in range(num_frames):
        pose_f = frame if frame in pose_map else _nearest_key(frame, pose_ids)
        mesh_f = frame if frame in mesh_map else _nearest_key(frame, mesh_ids)

        mesh = _mesh_from_path(mesh_map[mesh_f])
        verts = np.asarray(mesh.vertices, dtype=np.float32) * scale

        w_T_o = pose_map[pose_f]
        R = w_T_o[:3, :3]
        t = w_T_o[:3, 3]
        verts_world = (R @ verts.T).T + t

        out_mesh = mesh.copy()
        out_mesh.vertices = verts_world

        out_path = args.output_dir / f"frame_{frame:06d}.obj"
        out_mesh.export(out_path)

        mapping[str(frame)] = {
            "pose_frame": int(pose_f),
            "mesh_frame": int(mesh_f),
            "mesh_path": str(mesh_map[mesh_f]),
            "output": str(out_path),
        }

    payload = {
        "scale": float(scale),
        "num_frames": int(num_frames),
        "mesh_frames_dir": str(args.mesh_frames),
        "poses_world": str(args.poses_world),
        "frames": mapping,
    }
    mapping_out.write_text(json.dumps(payload, indent=2))
    print(f"[OK] Wrote world mesh sequence: {args.output_dir} ({num_frames} frames, scale={scale:.6f})")
    print(f"[OK] Mapping: {mapping_out}")


if __name__ == "__main__":
    main()
