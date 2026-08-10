#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export raw and Blender-ready camera data matching Step 18 camera placement."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Run dir, e.g. .../outputs/<scene_name>")
    parser.add_argument("--result-npz", type=Path, required=True, help="Path to run_dir/results/result.npz")
    parser.add_argument("--alignment", type=Path, default=None, help="Optional alignment_plane.json")
    parser.add_argument(
        "--coord",
        type=str,
        default="blender_zup",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help="Coordinate conversion from OpenCV world to Blender scene world",
    )
    parser.add_argument(
        "--camera-axis",
        type=str,
        default="standard",
        choices=("standard", "identity", "flip_xy", "yz_swap", "yz_swap_flipx"),
        help="Camera local-axis mapping from Blender camera to OpenCV camera",
    )
    parser.add_argument(
        "--world-conv",
        type=str,
        default="identity",
        choices=("identity", "rx90", "rxm90"),
        help="Extra conversion from OpenCV world to scene world basis",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Reference FPS for Blender scene setup")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON bundle path")
    parser.add_argument("--output-npz", type=Path, required=True, help="Output NPZ bundle path")
    return parser.parse_args()


def _load_alignment(path: Path | None) -> np.ndarray:
    if path is None:
        return np.eye(4, dtype=np.float32)
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    T = np.asarray(payload.get("T"), dtype=np.float32)
    if T.shape != (4, 4):
        raise ValueError(f"Alignment T must be 4x4, got {T.shape}")
    return T


def _cv_to_scene_matrix(coord: str) -> np.ndarray:
    if coord == "raw":
        return np.eye(4, dtype=np.float32)
    if coord == "opengl":
        return np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    if coord == "blender":
        rot_x_neg_90 = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        flip_x = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
        return flip_x @ (rot_x_neg_90 @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32))
    if coord == "blender_noflip":
        rot_x_neg_90 = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        return rot_x_neg_90 @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    if coord == "blender_zup":
        return np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    return np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)


def _world_conv_matrix(name: str) -> np.ndarray:
    if name == "identity":
        return np.eye(4, dtype=np.float32)
    if name == "rx90":
        return np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _camera_axis_matrix(name: str) -> np.ndarray:
    if name == "identity":
        return np.eye(4, dtype=np.float32)
    if name == "flip_xy":
        return np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    if name == "standard":
        return np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    if name == "yz_swap":
        return np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    return np.array(
        [
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _image_size_from_result(data: np.lib.npyio.NpzFile) -> Tuple[int, int]:
    if "video" in data:
        video_arr = data["video"]
        if video_arr.ndim == 4 and video_arr.shape[1] in (1, 3, 4):
            return int(video_arr.shape[3]), int(video_arr.shape[2])
        if video_arr.ndim == 4:
            return int(video_arr.shape[2]), int(video_arr.shape[1])
        raise ValueError(f"Invalid video shape: {video_arr.shape}")
    if "depths" in data:
        dep = data["depths"]
        if dep.ndim != 3:
            raise ValueError(f"Invalid depths shape: {dep.shape}")
        return int(dep.shape[2]), int(dep.shape[1])
    raise KeyError("result.npz missing both 'video' and 'depths'")


def _camera_params_from_intrinsics(K: np.ndarray, width: int, height: int) -> Tuple[float, float, float, float]:
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    W = max(1.0, float(width))
    H = max(1.0, float(height))

    sensor_width = 36.0
    lens = fx * sensor_width / W
    sensor_height = max(1e-6, lens * H / max(1e-6, fy))
    shift_x = -(cx - 0.5 * W) / W
    shift_y = (cy - 0.5 * H) / H
    return lens, sensor_width, sensor_height, shift_x, shift_y


def main() -> None:
    args = parse_args()

    run_dir = args.run_dir.resolve()
    result_npz = args.result_npz.resolve()
    output_json = args.output_json.resolve()
    output_npz = args.output_npz.resolve()
    alignment_path = args.alignment.resolve() if args.alignment is not None else None

    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)

    data = np.load(result_npz)
    extrinsics = np.asarray(data["extrinsics"], dtype=np.float32)
    intrinsics = np.asarray(data["intrinsics"], dtype=np.float32)
    if extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4):
        raise ValueError(f"Invalid extrinsics shape: {extrinsics.shape}")
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise ValueError(f"Invalid intrinsics shape: {intrinsics.shape}")
    if extrinsics.shape[0] != intrinsics.shape[0]:
        raise ValueError("extrinsics/intrinsics frame counts do not match")

    width, height = _image_size_from_result(data)
    num_frames = int(extrinsics.shape[0])
    frame_ids = np.arange(num_frames, dtype=np.int32)

    align_T = _load_alignment(alignment_path)
    cv_to_scene = _cv_to_scene_matrix(args.coord)
    world_conv = _world_conv_matrix(args.world_conv)
    cv_cam_to_bl_cam = _camera_axis_matrix(args.camera_axis)
    scene_from_cv_aligned = cv_to_scene @ world_conv @ align_T

    camera_to_world_cv = np.zeros_like(extrinsics, dtype=np.float32)
    blender_matrix_world = np.zeros_like(extrinsics, dtype=np.float32)
    lens_arr = np.zeros((num_frames,), dtype=np.float32)
    sensor_width_arr = np.zeros((num_frames,), dtype=np.float32)
    sensor_height_arr = np.zeros((num_frames,), dtype=np.float32)
    shift_x_arr = np.zeros((num_frames,), dtype=np.float32)
    shift_y_arr = np.zeros((num_frames,), dtype=np.float32)

    frames_payload = []
    for frame in range(num_frames):
        cam_to_world_cv = np.linalg.inv(extrinsics[frame]).astype(np.float32)
        matrix_world = (scene_from_cv_aligned @ cam_to_world_cv @ cv_cam_to_bl_cam).astype(np.float32)
        lens, sensor_width, sensor_height, shift_x, shift_y = _camera_params_from_intrinsics(
            intrinsics[frame], width, height
        )

        camera_to_world_cv[frame] = cam_to_world_cv
        blender_matrix_world[frame] = matrix_world
        lens_arr[frame] = lens
        sensor_width_arr[frame] = sensor_width
        sensor_height_arr[frame] = sensor_height
        shift_x_arr[frame] = shift_x
        shift_y_arr[frame] = shift_y

        frames_payload.append(
            {
                "frame": int(frame),
                "intrinsics": intrinsics[frame].tolist(),
                "extrinsics_world_to_camera_cv": extrinsics[frame].tolist(),
                "camera_to_world_cv": cam_to_world_cv.tolist(),
                "blender_matrix_world": matrix_world.tolist(),
                "blender_camera": {
                    "type": "PERSP",
                    "sensor_fit": "HORIZONTAL",
                    "lens": float(lens),
                    "sensor_width": float(sensor_width),
                    "sensor_height": float(sensor_height),
                    "shift_x": float(shift_x),
                    "shift_y": float(shift_y),
                    "clip_start": 1e-3,
                    "clip_end": 1e5,
                },
            }
        )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_npz.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_dir": str(run_dir),
        "result_npz": str(result_npz),
        "alignment_path": str(alignment_path) if alignment_path is not None else "",
        "coord": args.coord,
        "camera_axis": args.camera_axis,
        "world_conv": args.world_conv,
        "fps": float(args.fps),
        "frame_count": num_frames,
        "image_size": {"width": int(width), "height": int(height)},
        "alignment_T": align_T.tolist(),
        "cv_to_scene": cv_to_scene.tolist(),
        "world_conv_matrix": world_conv.tolist(),
        "cv_cam_to_bl_cam": cv_cam_to_bl_cam.tolist(),
        "scene_from_cv_aligned": scene_from_cv_aligned.tolist(),
        "frames": frames_payload,
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    np.savez_compressed(
        output_npz,
        frame_ids=frame_ids,
        intrinsics=intrinsics,
        extrinsics_world_to_camera_cv=extrinsics,
        camera_to_world_cv=camera_to_world_cv,
        blender_matrix_world=blender_matrix_world,
        lens=lens_arr,
        sensor_width=sensor_width_arr,
        sensor_height=sensor_height_arr,
        shift_x=shift_x_arr,
        shift_y=shift_y_arr,
        width=np.asarray([width], dtype=np.int32),
        height=np.asarray([height], dtype=np.int32),
        fps=np.asarray([float(args.fps)], dtype=np.float32),
        alignment_T=align_T,
        cv_to_scene=cv_to_scene,
        world_conv_matrix=world_conv,
        cv_cam_to_bl_cam=cv_cam_to_bl_cam,
        scene_from_cv_aligned=scene_from_cv_aligned,
    )

    print(f"[OK] Wrote camera bundle JSON: {output_json}")
    print(f"[OK] Wrote camera bundle NPZ: {output_npz}")


if __name__ == "__main__":
    main()
