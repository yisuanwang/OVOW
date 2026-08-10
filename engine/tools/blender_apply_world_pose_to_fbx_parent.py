#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import bpy
import numpy as np
from mathutils import Matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import Motion324 FBX, animate a parent node with world poses, and export FBX/GLB."
    )
    parser.add_argument("--input-fbx", type=Path, required=True, help="Input deform animation FBX.")
    parser.add_argument("--poses-world", type=Path, required=True, help="World pose json (frame -> 4x4).")
    parser.add_argument("--output-fbx", type=Path, required=True, help="Output FBX with parent world pose animation.")
    parser.add_argument("--output-glb", type=Path, default=None, help="Optional output GLB.")
    parser.add_argument("--output-blend", type=Path, default=None, help="Optional debug .blend.")
    parser.add_argument("--alignment", type=Path, default=None, help="Optional alignment json with 4x4 T.")
    parser.add_argument(
        "--coord",
        type=str,
        default="blender_noflip",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help="Coordinate conversion before writing parent transform.",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Timeline fps.")
    parser.add_argument(
        "--frame-offset",
        type=int,
        default=None,
        help="Pose frame offset in Blender timeline; default auto aligns to imported action start.",
    )
    parser.add_argument("--object-name", type=str, default="deform_object", help="Object prefix for parent node.")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(argv)


def _load_pose_map(path: Path) -> Dict[int, np.ndarray]:
    data = json.loads(path.read_text())
    out: Dict[int, np.ndarray] = {}
    for k, v in data.items():
        try:
            frame = int(k)
        except Exception:
            continue
        mat = np.asarray(v, dtype=np.float32)
        if mat.shape != (4, 4):
            continue
        if not np.all(np.isfinite(mat)):
            continue
        out[frame] = mat
    if not out:
        raise ValueError(f"No valid 4x4 poses in {path}")
    return out


def _load_alignment(path: Optional[Path]) -> np.ndarray:
    if path is None:
        return np.eye(4, dtype=np.float32)
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        mat = np.asarray(payload.get("T"), dtype=np.float32)
    else:
        mat = np.asarray(payload, dtype=np.float32)
    if mat.shape != (4, 4):
        raise ValueError(f"alignment matrix must be 4x4: {path}")
    return mat


def _coord_matrix(coord: str) -> np.ndarray:
    if coord == "raw":
        return np.eye(4, dtype=np.float32)
    if coord == "opengl":
        return np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    if coord == "blender":
        rot_x_neg_90 = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        flip_x = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
        return flip_x @ (rot_x_neg_90 @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32))
    if coord == "blender_noflip":
        rot_x_neg_90 = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return rot_x_neg_90 @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    if coord == "blender_zup":
        return np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    return np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)


def _gather_imported_objects(input_fbx: Path) -> List[bpy.types.Object]:
    before = {obj.name for obj in bpy.data.objects}
    bpy.ops.import_scene.fbx(filepath=str(input_fbx))
    imported = [obj for obj in bpy.data.objects if obj.name not in before]
    if not imported:
        imported = list(bpy.context.selected_objects)
    if not imported:
        raise RuntimeError(f"Failed to import FBX: {input_fbx}")
    return imported


def _top_level_objects(objects: Iterable[bpy.types.Object]) -> List[bpy.types.Object]:
    obj_set = set(objects)
    return [obj for obj in objects if (obj.parent is None or obj.parent not in obj_set)]


def _collect_action_ranges(objects: Iterable[bpy.types.Object]) -> List[Tuple[float, float]]:
    ranges: List[Tuple[float, float]] = []

    def _append_action(action) -> None:
        if action is None:
            return
        try:
            start, end = float(action.frame_range[0]), float(action.frame_range[1])
        except Exception:
            return
        if np.isfinite(start) and np.isfinite(end):
            ranges.append((start, end))

    def _append_nla(anim_data) -> None:
        if anim_data is None:
            return
        for track in anim_data.nla_tracks:
            for strip in track.strips:
                start = float(strip.frame_start)
                end = float(strip.frame_end)
                if np.isfinite(start) and np.isfinite(end):
                    ranges.append((start, end))

    for obj in objects:
        _append_action(getattr(getattr(obj, "animation_data", None), "action", None))
        _append_nla(getattr(obj, "animation_data", None))
        if obj.type == "MESH" and getattr(obj.data, "shape_keys", None) is not None:
            sk_data = obj.data.shape_keys
            _append_action(getattr(getattr(sk_data, "animation_data", None), "action", None))
            _append_nla(getattr(sk_data, "animation_data", None))

    return ranges


def _set_scene_fps(scene: bpy.types.Scene, fps: float) -> None:
    fps = max(1.0, float(fps))
    fps_int = max(1, int(round(fps)))
    scene.render.fps = fps_int
    scene.render.fps_base = fps_int / fps


def _to_blender_matrix(mat: np.ndarray) -> Matrix:
    return Matrix(tuple(tuple(float(x) for x in row) for row in mat))


def _insert_linear_keys(obj: bpy.types.Object, frame: int, mat: np.ndarray) -> None:
    bmat = _to_blender_matrix(mat)
    loc, rot, scale = bmat.decompose()
    obj.location = loc
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rot
    obj.scale = scale
    obj.keyframe_insert(data_path="location", frame=frame)
    obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    obj.keyframe_insert(data_path="scale", frame=frame)


def main() -> None:
    args = parse_args()

    if not args.input_fbx.exists():
        raise FileNotFoundError(args.input_fbx)
    if not args.poses_world.exists():
        raise FileNotFoundError(args.poses_world)
    if args.alignment is not None and not args.alignment.exists():
        raise FileNotFoundError(args.alignment)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _set_scene_fps(scene, args.fps)

    imported = _gather_imported_objects(args.input_fbx)
    roots = _top_level_objects(imported)
    if not roots:
        roots = imported

    world_root = bpy.data.objects.new(f"{args.object_name}_world_root", None)
    world_root.empty_display_type = "PLAIN_AXES"
    world_root.rotation_mode = "QUATERNION"
    scene.collection.objects.link(world_root)

    for obj in roots:
        obj.parent = world_root
        obj.matrix_parent_inverse = world_root.matrix_world.inverted()

    pose_map = _load_pose_map(args.poses_world)
    pose_ids = sorted(pose_map.keys())

    action_ranges = _collect_action_ranges(imported)
    if args.frame_offset is None:
        if action_ranges:
            anim_start = min(s for s, _ in action_ranges)
            frame_offset = int(round(anim_start)) - int(pose_ids[0])
        else:
            frame_offset = 0
    else:
        frame_offset = int(args.frame_offset)

    coord_T = _coord_matrix(args.coord)
    align_T = _load_alignment(args.alignment)

    keyed_frames: List[int] = []
    for pid in pose_ids:
        world_cv = pose_map[pid]
        world_blender = coord_T @ (align_T @ world_cv)
        if not np.all(np.isfinite(world_blender)):
            raise ValueError(f"Non-finite transform at frame {pid}")
        frame = int(pid + frame_offset)
        _insert_linear_keys(world_root, frame, world_blender)
        keyed_frames.append(frame)

    if world_root.animation_data and world_root.animation_data.action:
        for fcurve in world_root.animation_data.action.fcurves:
            for kp in fcurve.keyframe_points:
                kp.interpolation = "LINEAR"

    if keyed_frames:
        scene.frame_start = int(min(keyed_frames))
        scene.frame_end = int(max(keyed_frames))
        scene.frame_set(scene.frame_start)

    args.output_fbx.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(
        filepath=str(args.output_fbx),
        use_selection=False,
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_actions=False,
        path_mode="COPY",
        embed_textures=True,
    )

    if args.output_glb is not None:
        args.output_glb.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(args.output_glb),
            export_format="GLB",
            export_yup=True,
            export_animations=True,
            export_image_format="AUTO",
        )

    if args.output_blend is not None:
        args.output_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output_blend))

    summary = {
        "input_fbx": str(args.input_fbx.resolve()),
        "poses_world": str(args.poses_world.resolve()),
        "output_fbx": str(args.output_fbx.resolve()),
        "output_glb": str(args.output_glb.resolve()) if args.output_glb is not None else None,
        "output_blend": str(args.output_blend.resolve()) if args.output_blend is not None else None,
        "coord": args.coord,
        "alignment": str(args.alignment.resolve()) if args.alignment is not None else None,
        "fps": float(args.fps),
        "frame_offset": int(frame_offset),
        "pose_frame_min": int(min(pose_ids)),
        "pose_frame_max": int(max(pose_ids)),
        "scene_frame_start": int(scene.frame_start),
        "scene_frame_end": int(scene.frame_end),
        "num_imported_objects": int(len(imported)),
        "num_root_objects": int(len(roots)),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

