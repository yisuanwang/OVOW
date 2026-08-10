#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
import numpy as np
from mathutils import Matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render per-frame OBJ mesh sequence with camera trajectory from result.npz."
    )
    parser.add_argument("--mesh-dir", required=True, help="Directory containing frame_*.obj sequence")
    parser.add_argument("--result-npz", required=True, help="Path to run_dir/results/result.npz")
    parser.add_argument("--output-video", required=True, help="Output mp4 path")
    parser.add_argument(
        "--output-rgba-dir",
        default="",
        help="Optional output directory for transparent RGBA frame sequence (PNG).",
    )
    parser.add_argument(
        "--transparent-bg",
        action="store_true",
        help="Render with transparent background (effective with --output-rgba-dir).",
    )
    parser.add_argument("--alignment", default="", help="Optional alignment_plane.json (contains 4x4 T)")
    parser.add_argument(
        "--coord",
        default="blender_zup",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help="Coordinate conversion from OpenCV world to Blender import world",
    )
    parser.add_argument(
        "--camera-axis",
        default="standard",
        choices=("standard", "identity", "flip_xy", "yz_swap", "yz_swap_flipx"),
        help="Camera local-axis mapping from Blender camera to OpenCV camera",
    )
    parser.add_argument(
        "--world-conv",
        default="identity",
        choices=("identity", "rx90", "rxm90"),
        help="Extra conversion from OpenCV world to scene world basis",
    )
    parser.add_argument("--frame-glob", default="frame_*.obj", help="Frame filename glob under --mesh-dir")
    parser.add_argument("--fps", type=float, default=10.0, help="Render FPS")
    parser.add_argument("--engine", default="BLENDER_EEVEE_NEXT", help="Render engine")
    parser.add_argument("--resolution-scale", type=float, default=1.0, help="Output resolution scale")
    parser.add_argument("--camera-name", default="video_camera", help="Camera object name")
    parser.add_argument("--max-frames", type=int, default=-1, help="Optional max rendered frames")
    parser.add_argument("--world-strength", type=float, default=1.0, help="World background strength")
    parser.add_argument("--sun-energy", type=float, default=3.0, help="Sun light energy")
    parser.add_argument("--bg-gray", type=float, default=0.35, help="Background gray level in [0,1]")
    parser.add_argument("--white-matte", action="store_true", help="Override mesh materials to white emission")
    parser.add_argument("--white-clay", action="store_true", help="Override mesh materials to white clay")
    parser.add_argument(
        "--matte-emission-strength",
        type=float,
        default=5.0,
        help="Emission strength for --white-matte",
    )
    parser.add_argument(
        "--camera-headlight",
        action="store_true",
        help="Attach a camera-mounted light pointing along camera viewing direction.",
    )
    parser.add_argument(
        "--camera-headlight-energy",
        type=float,
        default=2500.0,
        help="Energy for --camera-headlight.",
    )
    parser.add_argument(
        "--camera-headlight-type",
        default="spot",
        choices=("spot", "point", "sun"),
        help="Light type for --camera-headlight.",
    )
    parser.add_argument(
        "--camera-headlight-angle",
        type=float,
        default=55.0,
        help="Spot cone angle in degrees for --camera-headlight.",
    )
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def _parse_frame_id(path: Path) -> int | None:
    stem = path.stem
    m = re.search(r"(\d+)$", stem)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", stem)
    if m:
        return int(m.group(1))
    return None


def _load_obj_vertices_faces(path: Path) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            toks = line.split()
            if len(toks) < 4:
                continue
            verts.append((float(toks[1]), float(toks[2]), float(toks[3])))
        elif line.startswith("f "):
            toks = line.split()[1:]
            idxs: List[int] = []
            for tok in toks:
                head = tok.split("/", 1)[0]
                if not head:
                    continue
                vi = int(head)
                if vi > 0:
                    vi = vi - 1
                else:
                    vi = len(verts) + vi
                idxs.append(vi)
            if len(idxs) < 3:
                continue
            # Fan triangulation for polygon faces.
            for i in range(1, len(idxs) - 1):
                faces.append((idxs[0], idxs[i], idxs[i + 1]))
    if not verts or not faces:
        raise RuntimeError(f"Invalid/empty OBJ mesh: {path}")
    return np.asarray(verts, dtype=np.float32), faces


def _cv_to_gltf_matrix(coord: str) -> np.ndarray:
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


def _load_alignment(path_str: str) -> np.ndarray:
    if not path_str:
        return np.eye(4, dtype=np.float32)
    path = Path(path_str).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    T = np.asarray(payload.get("T", None), dtype=np.float32)
    if T.shape != (4, 4):
        raise ValueError(f"Alignment T must be 4x4, got {T.shape}")
    return T


def _set_engine(scene: bpy.types.Scene, engine_name: str) -> None:
    enum_items = scene.render.bl_rna.properties["engine"].enum_items
    valid = {item.identifier for item in enum_items}
    if engine_name in valid:
        scene.render.engine = engine_name
        return
    if "BLENDER_EEVEE_NEXT" in valid:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        return
    if "BLENDER_EEVEE" in valid:
        scene.render.engine = "BLENDER_EEVEE"
        return


def _set_color_management(scene: bpy.types.Scene) -> None:
    try:
        view_items = scene.view_settings.bl_rna.properties["view_transform"].enum_items
        valid = {item.identifier for item in view_items}
        if "Standard" in valid:
            scene.view_settings.view_transform = "Standard"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def _set_world(scene: bpy.types.Scene, gray: float, strength: float) -> None:
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    if nt is None:
        return
    bg = nt.nodes.get("Background")
    if bg is None:
        return
    g = float(np.clip(gray, 0.0, 1.0))
    if "Color" in bg.inputs:
        bg.inputs["Color"].default_value = (g, g, g, 1.0)
    if "Strength" in bg.inputs:
        bg.inputs["Strength"].default_value = float(max(0.0, strength))


def _set_basic_lighting(scene: bpy.types.Scene, sun_energy: float) -> None:
    has_light = any(obj.type == "LIGHT" for obj in scene.objects)
    if has_light:
        return
    light_data = bpy.data.lights.new(name="Sun", type="SUN")
    light_data.energy = float(sun_energy)
    light_obj = bpy.data.objects.new(name="Sun", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.rotation_euler = (math.radians(55.0), 0.0, math.radians(25.0))


def _attach_camera_headlight(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    energy: float,
    angle_deg: float,
    light_type: str,
) -> bpy.types.Object:
    kind = str(light_type).lower()
    if kind == "spot":
        light_kind = "SPOT"
    elif kind == "sun":
        light_kind = "SUN"
    else:
        light_kind = "POINT"
    light_data = bpy.data.lights.new(name="CameraHeadlight", type=light_kind)
    light_data.energy = float(max(0.0, energy))
    if light_kind == "SPOT":
        light_data.spot_size = math.radians(float(np.clip(angle_deg, 1.0, 179.0)))
        light_data.spot_blend = 0.2
    if hasattr(light_data, "shadow_soft_size"):
        light_data.shadow_soft_size = 0.08
    light_data.use_shadow = False
    light_obj = bpy.data.objects.new(name="CameraHeadlight", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.parent = cam_obj
    light_obj.location = (0.0, 0.0, 0.0)
    light_obj.rotation_euler = (0.0, 0.0, 0.0)
    return light_obj


def _apply_white_matte(objs: List[bpy.types.Object], emission_strength: float) -> None:
    mat_name = "Codex_WhiteMatte"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    if nt is not None:
        nt.nodes.clear()
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        n_em.inputs["Strength"].default_value = float(max(0.0, emission_strength))
        nt.links.new(n_em.outputs["Emission"], n_out.inputs["Surface"])

    for obj in objs:
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            for i in range(len(obj.data.materials)):
                obj.data.materials[i] = mat


def _apply_white_clay(objs: List[bpy.types.Object]) -> None:
    mat_name = "Codex_WhiteClay"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    if nt is not None:
        nt.nodes.clear()
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")
        n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n_bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        n_bsdf.inputs["Roughness"].default_value = 0.55
        if "Specular IOR Level" in n_bsdf.inputs:
            n_bsdf.inputs["Specular IOR Level"].default_value = 0.2
        elif "Specular" in n_bsdf.inputs:
            n_bsdf.inputs["Specular"].default_value = 0.2
        nt.links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])

    for obj in objs:
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            for i in range(len(obj.data.materials)):
                obj.data.materials[i] = mat


def _apply_intrinsics_to_camera(
    cam_data: bpy.types.Camera,
    K: np.ndarray,
    width: int,
    height: int,
) -> None:
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    W = max(1.0, float(width))
    H = max(1.0, float(height))

    cam_data.type = "PERSP"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = fx * cam_data.sensor_width / W
    cam_data.sensor_height = max(1e-6, cam_data.lens * H / max(1e-6, fy))
    cam_data.shift_x = -(cx - 0.5 * W) / W
    cam_data.shift_y = (cy - 0.5 * H) / H


def _build_mesh_frame_map(mesh_dir: Path, frame_glob: str) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for p in sorted(mesh_dir.glob(frame_glob)):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        out[fid] = p
    return out


def _nearest_frame(mesh_ids: List[int], frame_id: int) -> int:
    return min(mesh_ids, key=lambda x: abs(x - frame_id))


def main() -> None:
    args = parse_args()
    mesh_dir = Path(args.mesh_dir).resolve()
    result_npz = Path(args.result_npz).resolve()
    output_video = Path(args.output_video).resolve()
    output_rgba_dir = Path(args.output_rgba_dir).resolve() if args.output_rgba_dir else None

    if not mesh_dir.exists():
        raise FileNotFoundError(mesh_dir)
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)

    data = np.load(result_npz)
    extrinsics = np.asarray(data["extrinsics"], dtype=np.float32)  # world->camera (OpenCV)
    intrinsics = np.asarray(data["intrinsics"], dtype=np.float32)
    if extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4):
        raise ValueError(f"Invalid extrinsics shape: {extrinsics.shape}")
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise ValueError(f"Invalid intrinsics shape: {intrinsics.shape}")
    num_frames = int(extrinsics.shape[0])
    if int(args.max_frames) > 0:
        num_frames = min(num_frames, int(args.max_frames))

    if "video" in data:
        video_arr = data["video"]
        if video_arr.ndim == 4 and video_arr.shape[1] in (1, 3, 4):
            height, width = int(video_arr.shape[2]), int(video_arr.shape[3])
        elif video_arr.ndim == 4:
            height, width = int(video_arr.shape[1]), int(video_arr.shape[2])
        else:
            raise ValueError(f"Invalid video shape: {video_arr.shape}")
    elif "depths" in data:
        dep = data["depths"]
        if dep.ndim != 3:
            raise ValueError(f"Invalid depths shape: {dep.shape}")
        height, width = int(dep.shape[1]), int(dep.shape[2])
    else:
        raise KeyError("result.npz missing both 'video' and 'depths'")

    mesh_map = _build_mesh_frame_map(mesh_dir, str(args.frame_glob))
    if not mesh_map:
        raise FileNotFoundError(f"No mesh frames found in {mesh_dir} (glob={args.frame_glob})")
    mesh_ids = sorted(mesh_map.keys())

    frame_to_mesh_id: List[int] = []
    for i in range(num_frames):
        if i in mesh_map:
            frame_to_mesh_id.append(i)
        else:
            frame_to_mesh_id.append(_nearest_frame(mesh_ids, i))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    fps = float(args.fps)
    if fps <= 0:
        raise ValueError("fps must be > 0")
    scene.render.fps = int(round(fps))
    scene.render.fps_base = float(scene.render.fps) / fps
    _set_engine(scene, args.engine)
    _set_color_management(scene)
    _set_world(scene, gray=float(args.bg_gray), strength=float(args.world_strength))
    scene.render.film_transparent = bool(args.transparent_bg)
    _set_basic_lighting(scene, sun_energy=float(args.sun_energy))

    align_T = _load_alignment(args.alignment)
    cv_to_gltf = _cv_to_gltf_matrix(args.coord)
    world_conv = _world_conv_matrix(args.world_conv)
    cv_cam_to_bl_cam = _camera_axis_matrix(args.camera_axis)
    obj_world_conv = cv_to_gltf @ world_conv @ align_T

    # Import all unique mesh frames as static objects; animation is done by visibility switch.
    unique_ids = sorted(set(frame_to_mesh_id))
    obj_by_id: Dict[int, bpy.types.Object] = {}
    for fid in unique_ids:
        vtx, faces = _load_obj_vertices_faces(mesh_map[fid])
        mesh_data = bpy.data.meshes.new(f"mesh_frame_{fid:06d}")
        mesh_data.from_pydata(vtx.tolist(), [], faces)
        mesh_data.update()
        if len(mesh_data.polygons) > 0:
            for poly in mesh_data.polygons:
                poly.use_smooth = True
        obj = bpy.data.objects.new(f"frame_{fid:06d}", mesh_data)
        scene.collection.objects.link(obj)
        obj.matrix_world = Matrix(obj_world_conv.tolist())
        obj_by_id[fid] = obj

    all_objs = [obj_by_id[fid] for fid in unique_ids]
    if args.white_matte and args.white_clay:
        raise ValueError("--white-matte and --white-clay are mutually exclusive")
    if args.white_matte:
        _apply_white_matte(all_objs, emission_strength=float(args.matte_emission_strength))
    if args.white_clay:
        _apply_white_clay(all_objs)

    # Visibility schedule: show one static frame object at each output frame.
    for i in range(num_frames):
        show_fid = frame_to_mesh_id[i]
        show_obj = obj_by_id[show_fid]
        for obj in all_objs:
            visible = obj == show_obj
            obj.hide_render = not visible
            obj.hide_viewport = not visible
            obj.keyframe_insert(data_path="hide_render", frame=i)
            obj.keyframe_insert(data_path="hide_viewport", frame=i)

    cam_data = bpy.data.cameras.new(args.camera_name)
    cam_obj = bpy.data.objects.new(args.camera_name, cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.rotation_mode = "QUATERNION"
    cam_data.clip_start = 1e-3
    cam_data.clip_end = 1e5
    if args.camera_headlight:
        _attach_camera_headlight(
            scene,
            cam_obj=cam_obj,
            energy=float(args.camera_headlight_energy),
            angle_deg=float(args.camera_headlight_angle),
            light_type=str(args.camera_headlight_type),
        )

    scene.render.resolution_x = int(round(width * float(args.resolution_scale)))
    scene.render.resolution_y = int(round(height * float(args.resolution_scale)))
    scene.render.resolution_percentage = 100
    scene.frame_start = 0
    scene.frame_end = max(0, num_frames - 1)

    for i in range(num_frames):
        cam_to_world_cv = np.linalg.inv(extrinsics[i]).astype(np.float32)
        world_m = obj_world_conv @ cam_to_world_cv @ cv_cam_to_bl_cam
        _apply_intrinsics_to_camera(cam_data, intrinsics[i], width, height)
        cam_obj.matrix_world = Matrix(world_m.tolist())
        cam_obj.keyframe_insert(data_path="location", frame=i)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=i)
        cam_obj.keyframe_insert(data_path="scale", frame=i)
        cam_data.keyframe_insert(data_path="lens", frame=i)
        cam_data.keyframe_insert(data_path="shift_x", frame=i)
        cam_data.keyframe_insert(data_path="shift_y", frame=i)
        cam_data.keyframe_insert(data_path="sensor_height", frame=i)

    if cam_obj.animation_data and cam_obj.animation_data.action:
        for fcurve in cam_obj.animation_data.action.fcurves:
            for kp in fcurve.keyframe_points:
                kp.interpolation = "LINEAR"
    if cam_data.animation_data and cam_data.animation_data.action:
        for fcurve in cam_data.animation_data.action.fcurves:
            for kp in fcurve.keyframe_points:
                kp.interpolation = "LINEAR"

    if output_rgba_dir is not None:
        output_rgba_dir.mkdir(parents=True, exist_ok=True)
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.filepath = str((output_rgba_dir / "frame_").resolve())
        bpy.ops.render.render(animation=True, write_still=False)
        print(f"[OK] Wrote RGBA frames: {output_rgba_dir}")
    else:
        output_video.parent.mkdir(parents=True, exist_ok=True)
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
        scene.render.ffmpeg.ffmpeg_preset = "GOOD"
        scene.render.filepath = str(output_video)

        bpy.ops.render.render(animation=True, write_still=False)
        print(f"[OK] Wrote: {output_video}")


if __name__ == "__main__":
    main()
