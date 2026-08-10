#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
import numpy as np
from mathutils import Matrix, Vector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a scene GLB from input-video camera trajectory (result.npz extrinsics/intrinsics)."
    )
    parser.add_argument("--input-glb", required=True, help="Input GLB path")
    parser.add_argument("--result-npz", required=True, help="Path to run_dir/results/result.npz")
    parser.add_argument("--output-video", required=True, help="Output mp4 path")
    parser.add_argument("--alignment", default="", help="Optional alignment_plane.json (contains 4x4 T)")
    parser.add_argument(
        "--camera-ref-glb",
        default="",
        help="Optional GLB that already contains animated camera aligned to this run; if set, use that camera directly.",
    )
    parser.add_argument(
        "--camera-ref-name",
        default="camera",
        help="Preferred camera object base-name in --camera-ref-glb",
    )
    parser.add_argument(
        "--coord",
        default="blender_zup",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help="Coordinate conversion used when exporting this GLB",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Render FPS")
    parser.add_argument("--engine", default="BLENDER_EEVEE_NEXT", help="Render engine")
    parser.add_argument("--resolution-scale", type=float, default=1.0, help="Output resolution scale")
    parser.add_argument("--camera-name", default="video_camera", help="Camera object name")
    parser.add_argument(
        "--keep-objects",
        default="",
        help="Comma-separated mesh base names to keep visible/renderable; others are hidden.",
    )
    parser.add_argument("--max-frames", type=int, default=-1, help="Optional max rendered frames")
    parser.add_argument("--world-strength", type=float, default=1.0, help="World background light strength")
    parser.add_argument("--sun-energy", type=float, default=3.0, help="Sun light energy")
    parser.add_argument(
        "--camera-headlight",
        action="store_true",
        help="Attach a camera-mounted spot light pointing along camera viewing direction.",
    )
    parser.add_argument(
        "--camera-headlight-energy",
        type=float,
        default=2500.0,
        help="Energy for --camera-headlight spot light.",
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
    parser.add_argument(
        "--ambient-rig",
        action="store_true",
        help="Add multi-point ambient light rig around scene center (useful with black background clay render).",
    )
    parser.add_argument(
        "--ambient-rig-energy",
        type=float,
        default=1200.0,
        help="Total energy distributed across ambient rig point lights.",
    )
    parser.add_argument(
        "--white-matte",
        action="store_true",
        help="Override mesh materials to constant white emission on black background.",
    )
    parser.add_argument(
        "--white-clay",
        action="store_true",
        help="Override mesh materials to white shaded clay (no texture) on black background.",
    )
    parser.add_argument(
        "--clay-keep-world",
        action="store_true",
        help="With --white-clay, keep current world background/lighting instead of forcing black background.",
    )
    parser.add_argument(
        "--matte-emission-strength",
        type=float,
        default=5.0,
        help="Emission strength for --white-matte material.",
    )
    parser.add_argument(
        "--world-flip-y",
        action="store_true",
        help="Mirror camera trajectory in world Y (fix front/back inversion for some merged GLBs).",
    )
    parser.add_argument("--run-dir", default="", help="Run dir containing objects/*/pose_result for auto calibration")
    parser.add_argument(
        "--auto-calibrate",
        action="store_true",
        help="Solve a global CV-world -> imported-GLB-world transform from object poses (recommended)",
    )
    parser.add_argument(
        "--calib-frame",
        type=int,
        default=0,
        help="Frame id used for auto calibration against imported GLB object transforms",
    )
    parser.add_argument(
        "--calib-pose-name",
        default="poses_physics.json",
        help="Preferred pose filename under pose_result for auto calibration",
    )
    parser.add_argument(
        "--calib-anchor",
        default="",
        help="Optional object name as calibration anchor; empty means robust multi-object estimation",
    )
    parser.add_argument("--camera-roll-180", action="store_true", help="Apply an extra 180deg roll to camera")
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
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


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


def _set_basic_lighting(scene: bpy.types.Scene, world_strength: float, sun_energy: float) -> None:
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    if nt is not None:
        bg = nt.nodes.get("Background")
        if bg is not None and "Strength" in bg.inputs:
            bg.inputs["Strength"].default_value = float(world_strength)

    has_light = any(obj.type == "LIGHT" for obj in scene.objects)
    if not has_light:
        light_data = bpy.data.lights.new(name="Sun", type="SUN")
        light_data.energy = float(sun_energy)
        light_obj = bpy.data.objects.new(name="Sun", object_data=light_data)
        scene.collection.objects.link(light_obj)
        light_obj.rotation_euler = (math.radians(55.0), 0.0, math.radians(25.0))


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
    # Keep local transform identity so light tracks camera pose.
    light_obj.location = (0.0, 0.0, 0.0)
    light_obj.rotation_euler = (0.0, 0.0, 0.0)
    return light_obj


def _compute_scene_center_and_extent() -> Tuple[np.ndarray, float]:
    bmin = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
    bmax = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
    has = False
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if obj.name.startswith("table_plane"):
            continue
        if obj.hide_render:
            continue
        has = True
        for c in obj.bound_box:
            pw = obj.matrix_world @ Vector((c[0], c[1], c[2]))
            p = np.asarray([pw.x, pw.y, pw.z], dtype=np.float32)
            bmin = np.minimum(bmin, p)
            bmax = np.maximum(bmax, p)
    if not has or not np.isfinite(bmin).all():
        return np.zeros(3, dtype=np.float32), 1.0
    center = ((bmin + bmax) * 0.5).astype(np.float32)
    extent = float(np.max(bmax - bmin))
    return center, max(1e-3, extent)


def _add_ambient_point_rig(scene: bpy.types.Scene, total_energy: float) -> None:
    center, extent = _compute_scene_center_and_extent()
    dist = max(0.8, min(3.0, 1.2 * extent))
    offsets = [
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (1.0, 1.0, 1.0),
        (-1.0, -1.0, 1.0),
    ]
    per_light = float(max(0.0, total_energy) / max(1, len(offsets)))
    for i, off in enumerate(offsets):
        v = Vector(off)
        v.normalize()
        loc = Vector((float(center[0]), float(center[1]), float(center[2]))) + v * dist
        light_data = bpy.data.lights.new(name=f"AmbientPoint_{i:02d}", type="POINT")
        light_data.energy = per_light
        light_data.shadow_soft_size = max(0.05, 0.25 * dist)
        light_data.use_shadow = False
        light_obj = bpy.data.objects.new(name=f"AmbientPoint_{i:02d}", object_data=light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = loc


def _apply_keep_objects(scene: bpy.types.Scene, keep_objects_arg: str) -> None:
    keep_raw = [x.strip() for x in str(keep_objects_arg).split(",") if x.strip()]
    if not keep_raw:
        return
    keep = set(keep_raw)
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        base = obj.name.split(".", 1)[0]
        visible = base in keep
        obj.hide_render = not visible
        obj.hide_viewport = not visible


def _apply_white_matte(scene: bpy.types.Scene, emission_strength: float) -> None:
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

    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        if obj.name.startswith("table_plane"):
            continue
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            for i in range(len(obj.data.materials)):
                obj.data.materials[i] = mat

    # Keep the background pure black for easy thresholding/compositing.
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    ntw = world.node_tree
    if ntw is not None:
        bg = ntw.nodes.get("Background")
        if bg is not None:
            if "Color" in bg.inputs:
                bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            if "Strength" in bg.inputs:
                bg.inputs["Strength"].default_value = 1.0


def _apply_white_clay(scene: bpy.types.Scene, keep_world: bool = False) -> None:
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

    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        if obj.name.startswith("table_plane"):
            continue
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            for i in range(len(obj.data.materials)):
                obj.data.materials[i] = mat

    if not keep_world:
        world = scene.world
        if world is None:
            world = bpy.data.worlds.new("World")
            scene.world = world
        world.use_nodes = True
        ntw = world.node_tree
        if ntw is not None:
            bg = ntw.nodes.get("Background")
            if bg is not None:
                if "Color" in bg.inputs:
                    bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
                if "Strength" in bg.inputs:
                    bg.inputs["Strength"].default_value = 1.0


def _apply_intrinsics_to_camera(
    cam_data: bpy.types.Camera,
    K: np.ndarray,
    width: int,
    height: int,
) -> None:
    # OpenCV intrinsics -> Blender camera parameters.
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


def _world_conv_matrix(name: str) -> np.ndarray:
    if name == "identity":
        return np.eye(4, dtype=np.float32)
    if name == "rx90":
        # +90 deg around X: (x, y, z)_cv -> (x, -z, y)
        return np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    # -90 deg around X: (x, y, z)_cv -> (x, z, -y)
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
        # Blender camera (x right, y up, -z forward) -> OpenCV camera (x right, y down, z forward)
        return np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    if name == "yz_swap":
        # Candidate from empirical alignment on merged GLB.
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


def _find_root_obj() -> bpy.types.Object | None:
    for name in ("root_cv2gl", "root"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            return obj
    return None


def _import_camera_from_reference_glb(ref_glb: Path, preferred_name: str) -> bpy.types.Object:
    if not ref_glb.exists():
        raise FileNotFoundError(ref_glb)
    before = {obj.name for obj in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=str(ref_glb))
    added = [obj for obj in bpy.data.objects if obj.name not in before]
    if not added:
        raise RuntimeError(f"Failed to import camera ref GLB: {ref_glb}")

    cams = [obj for obj in added if obj.type == "CAMERA"]
    if not cams:
        raise RuntimeError(f"No camera found in {ref_glb}")

    chosen = None
    if preferred_name:
        for cam in cams:
            if cam.name.split(".", 1)[0] == preferred_name:
                chosen = cam
                break
    if chosen is None:
        chosen = cams[0]

    # Keep only reference camera renderable; hide all other imported helper meshes/nodes.
    for obj in added:
        if obj is chosen:
            continue
        obj.hide_render = True
        obj.hide_viewport = True

    return chosen


def _build_world_y_flip_transform(world_seq: List[np.ndarray]) -> np.ndarray:
    if not world_seq:
        return np.eye(4, dtype=np.float32)
    x0 = float(np.mean([m[0, 3] for m in world_seq]))
    # 180deg yaw around Z with pivot (x0, 0, 0): keeps X nearly unchanged while flipping Y side.
    T = np.array(
        [
            [-1.0, 0.0, 0.0, 2.0 * x0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return T


def _load_pose_map(pose_json: Path) -> Dict[int, np.ndarray]:
    payload = json.loads(pose_json.read_text(encoding="utf-8"))
    out: Dict[int, np.ndarray] = {}
    for k, v in payload.items():
        try:
            idx = int(k)
        except Exception:
            continue
        mat = np.asarray(v, dtype=np.float32)
        if mat.shape == (4, 4):
            out[idx] = mat
    return out


def _nearest_pose(pose_map: Dict[int, np.ndarray], frame_id: int) -> Tuple[int, np.ndarray]:
    ids = sorted(pose_map.keys())
    if not ids:
        raise ValueError("Empty pose map")
    if frame_id in pose_map:
        return frame_id, pose_map[frame_id]
    nid = min(ids, key=lambda x: abs(x - frame_id))
    return nid, pose_map[nid]


def _load_category_map(run_dir: Path) -> Dict[str, str]:
    cfg_path = run_dir.parent.parent / "recon_ready" / run_dir.name / "pipeline_config.json"
    if not cfg_path.exists():
        return {}
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[str, str] = {}
    for obj in payload.get("objects", []):
        name = str(obj.get("name", "")).strip()
        if not name:
            continue
        out[name] = str(obj.get("category", "")).strip().lower()
    return out


def _pick_pose_file(obj_dir: Path, preferred_name: str, category: str) -> Optional[Path]:
    pose_dir = obj_dir / "pose_result"
    candidates: List[Path] = []
    if category == "static":
        # Match export_scene_glb_anim static branch when use-locked-static is enabled.
        candidates.extend([pose_dir / "poses_locked.json", pose_dir / "poses.json"])
        if preferred_name:
            candidates.append(pose_dir / preferred_name)
    else:
        if preferred_name:
            candidates.append(pose_dir / preferred_name)
        candidates.extend([pose_dir / "poses.json", pose_dir / "poses_physics.json", pose_dir / "poses_locked.json"])
    seen = set()
    for p in candidates:
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        if p.exists():
            return p
    return None


def _find_blender_object(name: str) -> Optional[bpy.types.Object]:
    obj = bpy.data.objects.get(name)
    if obj is not None:
        return obj
    # Blender may suffix duplicate names with ".001", etc.
    for o in bpy.data.objects:
        if o.name.split(".", 1)[0] == name:
            return o
    return None


def _rotation_projection(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0.0:
        U[:, -1] *= -1.0
        Rn = U @ Vt
    return Rn.astype(np.float32)


def _compute_scene_center_world() -> Optional[np.ndarray]:
    bmin = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
    bmax = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
    has = False
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if obj.name.startswith("table_plane"):
            continue
        has = True
        # bbox corners in local coords -> world coords
        for c in obj.bound_box:
            pw = obj.matrix_world @ Vector((c[0], c[1], c[2]))
            p = np.asarray([pw.x, pw.y, pw.z], dtype=np.float32)
            bmin = np.minimum(bmin, p)
            bmax = np.maximum(bmax, p)
    if not has or not np.isfinite(bmin).all():
        return None
    return ((bmin + bmax) * 0.5).astype(np.float32)


def _camera_face_score(
    C: np.ndarray,
    align_T: np.ndarray,
    extrinsics: np.ndarray,
    cv_cam_to_bl_cam: np.ndarray,
    scene_center: np.ndarray,
    sample_count: int = 5,
) -> float:
    n = int(extrinsics.shape[0])
    if n <= 0:
        return -1e9
    if sample_count <= 1:
        sample_ids = [0]
    else:
        sample_ids = sorted({int(round(x)) for x in np.linspace(0, n - 1, num=min(sample_count, n))})
    score = 0.0
    for fid in sample_ids:
        cam_to_world_cv = np.linalg.inv(extrinsics[fid]).astype(np.float32)
        M = C @ align_T @ cam_to_world_cv @ cv_cam_to_bl_cam
        o = M[:3, 3]
        fwd = -M[:3, 2]
        v = scene_center - o
        nf = float(np.linalg.norm(fwd))
        nv = float(np.linalg.norm(v))
        if nf < 1e-8 or nv < 1e-8:
            continue
        score += float(np.dot(fwd, v) / (nf * nv))
    return score / max(1, len(sample_ids))


def _solve_global_world_map_from_objects(
    run_dir: Path,
    align_T: np.ndarray,
    extrinsics: np.ndarray,
    cv_cam_to_bl_cam: np.ndarray,
    frame_id: int,
    preferred_pose_name: str,
    anchor_name: str,
) -> np.ndarray:
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    objects_root = run_dir / "objects"
    if not objects_root.exists():
        raise FileNotFoundError(objects_root)
    if frame_id < 0 or frame_id >= int(extrinsics.shape[0]):
        raise ValueError(f"calib-frame out of range: {frame_id}")

    cam_to_world_cv = np.linalg.inv(extrinsics[frame_id]).astype(np.float32)
    category_map = _load_category_map(run_dir)
    candidates: List[Tuple[str, np.ndarray]] = []
    for obj_dir in sorted([d for d in objects_root.iterdir() if d.is_dir()]):
        name = obj_dir.name
        if anchor_name and name != anchor_name:
            continue
        bobj = _find_blender_object(name)
        if bobj is None or bobj.type != "MESH":
            continue
        category = category_map.get(name, "")
        pose_file = _pick_pose_file(obj_dir, preferred_pose_name, category)
        if pose_file is None:
            continue
        pose_map = _load_pose_map(pose_file)
        if not pose_map:
            continue
        _, pose_cam = _nearest_pose(pose_map, frame_id)
        obj_world_cv = (align_T @ cam_to_world_cv @ pose_cam).astype(np.float32)
        obj_world_glb = np.asarray(bobj.matrix_world, dtype=np.float32)
        try:
            C_i = obj_world_glb @ np.linalg.inv(obj_world_cv)
        except np.linalg.LinAlgError:
            continue
        candidates.append((name, C_i.astype(np.float32)))

    if not candidates:
        raise RuntimeError(
            "Auto-calibration failed: no usable objects found. "
            "Check --run-dir/--calib-pose-name/--calib-anchor."
        )

    if anchor_name:
        C = candidates[0][1]
        print(f"[Info] Auto-calib anchor: {candidates[0][0]}")
        return C

    scene_center = _compute_scene_center_world()
    if scene_center is None:
        # Fallback to robust median when scene bbox is unavailable.
        mats = np.stack([m for _, m in candidates], axis=0)
        C = np.median(mats, axis=0).astype(np.float32)
        C[:3, :3] = _rotation_projection(C[:3, :3])
        C[3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        print(f"[Warn] Auto-calib: scene center unavailable, fallback to median from {len(candidates)} candidates.")
        return C

    best_name = ""
    best_C = None
    best_score = -1e9
    for name, C_i in candidates:
        score = _camera_face_score(
            C=C_i,
            align_T=align_T,
            extrinsics=extrinsics,
            cv_cam_to_bl_cam=cv_cam_to_bl_cam,
            scene_center=scene_center,
            sample_count=5,
        )
        print(f"[AutoCalib] {name}: face_score={score:.6f}")
        if score > best_score:
            best_score = score
            best_name = name
            best_C = C_i

    assert best_C is not None
    print(f"[Info] Auto-calib selected anchor={best_name}, face_score={best_score:.6f}")
    return best_C


def main() -> None:
    args = parse_args()
    input_glb = Path(args.input_glb).resolve()
    result_npz = Path(args.result_npz).resolve()
    output_video = Path(args.output_video).resolve()

    if not input_glb.exists():
        raise FileNotFoundError(input_glb)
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

    align_T = _load_alignment(args.alignment)
    cv_to_gltf = _cv_to_gltf_matrix(args.coord)
    cv_cam_to_bl_cam = _camera_axis_matrix(args.camera_axis)
    if args.camera_roll_180:
        cv_cam_to_bl_cam = cv_cam_to_bl_cam @ np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)

    fps = float(args.fps)
    if fps <= 0:
        raise ValueError("fps must be > 0")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))
    scene.render.fps_base = float(scene.render.fps) / fps
    _set_engine(scene, args.engine)
    _set_color_management(scene)

    bpy.ops.import_scene.gltf(filepath=str(input_glb))
    _apply_keep_objects(scene, args.keep_objects)
    _set_basic_lighting(scene, world_strength=args.world_strength, sun_energy=args.sun_energy)
    if args.ambient_rig:
        _add_ambient_point_rig(scene, total_energy=float(args.ambient_rig_energy))
    if args.white_matte and args.white_clay:
        raise ValueError("--white-matte and --white-clay are mutually exclusive")
    if args.white_matte:
        _apply_white_matte(scene, emission_strength=float(args.matte_emission_strength))
    if args.white_clay:
        _apply_white_clay(scene, keep_world=bool(args.clay_keep_world))
    use_ref_camera = bool(str(args.camera_ref_glb).strip())
    if use_ref_camera:
        cam_obj = _import_camera_from_reference_glb(Path(args.camera_ref_glb).resolve(), str(args.camera_ref_name))
        cam_data = cam_obj.data
    else:
        cam_data = bpy.data.cameras.new(args.camera_name)
        cam_obj = bpy.data.objects.new(args.camera_name, cam_data)
        bpy.context.scene.collection.objects.link(cam_obj)
        _apply_intrinsics_to_camera(cam_data, intrinsics[0], width, height)

    scene.render.resolution_x = int(round(width * float(args.resolution_scale)))
    scene.render.resolution_y = int(round(height * float(args.resolution_scale)))
    scene.render.resolution_percentage = 100
    scene.frame_start = 0
    scene.frame_end = max(0, num_frames - 1)
    scene.camera = cam_obj
    if args.camera_headlight:
        _attach_camera_headlight(
            scene,
            cam_obj=cam_obj,
            energy=float(args.camera_headlight_energy),
            angle_deg=float(args.camera_headlight_angle),
            light_type=str(args.camera_headlight_type),
        )
    cam_obj.rotation_mode = "QUATERNION"
    cam_data.clip_start = 1e-3
    cam_data.clip_end = 1e5

    world_conv = _world_conv_matrix(args.world_conv)
    scene.frame_set(int(np.clip(int(args.calib_frame), 0, max(0, num_frames - 1))))

    if not use_ref_camera:
        if args.auto_calibrate:
            if not args.run_dir:
                raise ValueError("--auto-calibrate requires --run-dir")
            global_world_map = _solve_global_world_map_from_objects(
                run_dir=Path(args.run_dir).resolve(),
                align_T=align_T,
                extrinsics=extrinsics,
                cv_cam_to_bl_cam=cv_cam_to_bl_cam,
                frame_id=int(np.clip(int(args.calib_frame), 0, max(0, num_frames - 1))),
                preferred_pose_name=str(args.calib_pose_name),
                anchor_name=str(args.calib_anchor).strip(),
            )
            print("[Info] Using auto-calibrated global world map.")
        else:
            # Legacy path: assumes imported GLB world equals exporter cv_to_gltf/world_conv basis.
            global_world_map = cv_to_gltf @ world_conv

        world_seq: List[np.ndarray] = []
        for i in range(num_frames):
            cam_to_world_cv = np.linalg.inv(extrinsics[i]).astype(np.float32)
            world_m = global_world_map @ align_T @ cam_to_world_cv @ cv_cam_to_bl_cam
            world_seq.append(world_m)

        if args.world_flip_y:
            Tflip = _build_world_y_flip_transform(world_seq)
            world_seq = [Tflip @ m for m in world_seq]
            print(f"[Info] Applied world-flip-y by yaw180-around-z (x pivot={Tflip[0,3] * 0.5:.6f}).")

        for i, world_m in enumerate(world_seq):
            _apply_intrinsics_to_camera(cam_data, intrinsics[i], width, height)
            m = Matrix(world_m.tolist())
            cam_obj.matrix_world = m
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
    else:
        if args.world_flip_y:
            world_seq: List[np.ndarray] = []
            for i in range(num_frames):
                scene.frame_set(i)
                world_seq.append(np.asarray(cam_obj.matrix_world, dtype=np.float32))
            Tflip = _build_world_y_flip_transform(world_seq)
            for i, world_m in enumerate(world_seq):
                m = Matrix((Tflip @ world_m).tolist())
                cam_obj.matrix_world = m
                cam_obj.keyframe_insert(data_path="location", frame=i)
                cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=i)
                cam_obj.keyframe_insert(data_path="scale", frame=i)
            print(f"[Info] Applied world-flip-y to ref camera (x pivot={Tflip[0,3] * 0.5:.6f}).")
        print(f"[Info] Using camera animation from ref GLB: {args.camera_ref_glb}")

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
