#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
import numpy as np
from mathutils import Matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render textured full-scene (rigid/static + deform) with camera trajectory from result.npz."
    )
    parser.add_argument("--run-dir", required=True, help="Run dir, e.g. .../video_pipeline_xxx/v10")
    parser.add_argument("--config", required=True, help="Pipeline config JSON (effective config preferred)")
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
        "--add-plane",
        action="store_true",
        help="Add a gray support plane for visualization in aligned scene coordinates.",
    )
    parser.add_argument("--plane-scale", type=float, default=1.25, help="Plane size scale vs scene bbox")
    parser.add_argument("--plane-gray", type=float, default=0.72, help="Plane gray value in [0,1]")
    parser.add_argument(
        "--coord",
        default="blender_zup",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help="Coordinate conversion from OpenCV world to Blender scene world",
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
    parser.add_argument("--pose-name", default="", help="Preferred pose json name under pose_result")
    parser.add_argument("--use-locked-static", action="store_true", help="Use poses_locked.json for static objects")
    parser.add_argument("--deform-root", default="", help="Motion output root, e.g. outputs/motion324_outputs")
    parser.add_argument("--deform-manifest", default="", help="Optional deform manifest.json path")
    parser.add_argument(
        "--deform-frames-dir",
        default="world_mesh_frames",
        help="Deform mesh directory name under each deform object",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Render FPS")
    parser.add_argument("--engine", default="BLENDER_EEVEE_NEXT", help="Render engine")
    parser.add_argument("--resolution-scale", type=float, default=1.0, help="Output resolution scale")
    parser.add_argument("--camera-name", default="video_camera", help="Camera object name")
    parser.add_argument("--max-frames", type=int, default=-1, help="Optional max rendered frames")
    parser.add_argument(
        "--hdr",
        default="",
        help=(
            "Optional EXR/HDR environment map for world lighting. "
            "When set, camera background stays at --bg-gray while lighting/reflections use this map."
        ),
    )
    parser.add_argument("--world-strength", type=float, default=1.0, help="World background strength")
    parser.add_argument("--sun-energy", type=float, default=2.5, help="Sun light energy")
    parser.add_argument("--bg-gray", type=float, default=0.35, help="Background gray level in [0,1]")
    parser.add_argument(
        "--camera-headlight",
        action="store_true",
        help="Attach a camera-mounted light pointing along camera viewing direction.",
    )
    parser.add_argument(
        "--camera-headlight-energy",
        type=float,
        default=8.0,
        help="Energy for --camera-headlight.",
    )
    parser.add_argument(
        "--camera-headlight-type",
        default="sun",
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
        "--dark-texture-fallback-ref",
        action="store_true",
        help=(
            "For rigid/static objects, if the detected albedo texture is too dark, "
            "prefer auto-brighten on the original UV texture and fallback to "
            "objects/<name>/mid_files/ref_img.png only when texture is missing/unreadable."
        ),
    )
    parser.add_argument(
        "--dark-texture-thresh",
        type=float,
        default=40.0,
        help="Brightness threshold (p99, [0,255]) for --dark-texture-fallback-ref.",
    )
    parser.add_argument(
        "--dark-texture-target-p99",
        type=float,
        default=110.0,
        help="Target p99 brightness ([0,255]) when auto-brightening dark textures.",
    )
    parser.add_argument(
        "--dark-texture-max-gain",
        type=float,
        default=8.0,
        help="Maximum multiplicative gain for dark texture auto-brightening.",
    )
    parser.add_argument(
        "--unlit-texture",
        action="store_true",
        help="Use unlit emission material for textured meshes (disable PBR shading).",
    )
    parser.add_argument(
        "--unlit-emission-strength",
        type=float,
        default=1.0,
        help="Emission strength for --unlit-texture.",
    )
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def _parse_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    m = re.search(r"(\d+)$", stem)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", stem)
    if m:
        return int(m.group(1))
    return None


def _nearest_key(target: int, keys: List[int]) -> int:
    return min(keys, key=lambda x: abs(x - target))


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def _resolve_obj_index(idx: int, count: int) -> int:
    return (idx - 1) if idx > 0 else (count + idx)


def _load_obj_mesh(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    verts_raw: List[Tuple[float, float, float]] = []
    vts_raw: List[Tuple[float, float]] = []
    faces_split: List[Tuple[int, int, int]] = []
    split_verts: List[Tuple[float, float, float]] = []
    split_uvs: List[Optional[Tuple[float, float]]] = []
    pair_to_split: Dict[Tuple[int, int], int] = {}

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for ln, line in enumerate(lines, start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("v "):
            toks = s.split()
            if len(toks) < 4:
                continue
            verts_raw.append((float(toks[1]), float(toks[2]), float(toks[3])))
            continue
        if s.startswith("vt "):
            toks = s.split()
            if len(toks) < 3:
                continue
            vts_raw.append((float(toks[1]), float(toks[2])))
            continue
        if not s.startswith("f "):
            continue

        corners: List[Tuple[int, int]] = []
        for tok in s.split()[1:]:
            parts = tok.split("/")
            if not parts[0]:
                continue
            vi = _resolve_obj_index(int(parts[0]), len(verts_raw))
            if vi < 0 or vi >= len(verts_raw):
                raise RuntimeError(f"Invalid vertex index in {path}:{ln}")

            vti = -1
            if len(parts) >= 2 and parts[1]:
                vti = _resolve_obj_index(int(parts[1]), len(vts_raw))
                if vti < 0 or vti >= len(vts_raw):
                    raise RuntimeError(f"Invalid texcoord index in {path}:{ln}")
            corners.append((vi, vti))

        if len(corners) < 3:
            continue
        for i in range(1, len(corners) - 1):
            tri = (corners[0], corners[i], corners[i + 1])
            tri_split: List[int] = []
            for vi, vti in tri:
                key = (vi, vti)
                split_idx = pair_to_split.get(key)
                if split_idx is None:
                    split_idx = len(split_verts)
                    pair_to_split[key] = split_idx
                    split_verts.append(verts_raw[vi])
                    split_uvs.append(vts_raw[vti] if vti >= 0 else None)
                tri_split.append(split_idx)
            faces_split.append((tri_split[0], tri_split[1], tri_split[2]))

    if not split_verts or not faces_split:
        raise RuntimeError(f"Invalid/empty OBJ mesh: {path}")

    verts = np.asarray(split_verts, dtype=np.float32)
    faces = np.asarray(faces_split, dtype=np.int64)
    if any(uv is not None for uv in split_uvs):
        uv_arr = np.zeros((len(split_uvs), 2), dtype=np.float32)
        for i, uv in enumerate(split_uvs):
            if uv is not None:
                uv_arr[i, 0] = float(uv[0])
                uv_arr[i, 1] = float(uv[1])
        return verts, faces, uv_arr
    return verts, faces, None


def _pick_mesh_path(obj_dir: Path) -> Path:
    candidates: List[Path] = []
    candidates.append(obj_dir / "mid_files" / "scaled_mesh.obj")
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"No mesh found in {obj_dir}")


def _pick_pose_json(obj_dir: Path, category: str, pose_name: str, use_locked_static: bool) -> Path:
    pose_dir = obj_dir / "pose_result"
    if pose_name:
        preferred = pose_dir / pose_name
        if preferred.exists():
            return preferred
    if use_locked_static and category == "static":
        locked = pose_dir / "poses_locked.json"
        if locked.exists():
            return locked
    default = pose_dir / "poses.json"
    if default.exists():
        return default
    locked = pose_dir / "poses_locked.json"
    if locked.exists():
        return locked
    raise FileNotFoundError(f"No pose json found under {pose_dir}")


def _load_pose_map(path: Path) -> Dict[int, np.ndarray]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[int, np.ndarray] = {}
    for k, v in payload.items():
        try:
            fid = int(k)
        except Exception:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.shape != (4, 4):
            continue
        out[fid] = arr
    if not out:
        raise ValueError(f"No valid poses in {path}")
    return out


def _load_alignment(path_str: str) -> np.ndarray:
    if not path_str:
        return np.eye(4, dtype=np.float32)
    path = Path(path_str).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    T = np.asarray(payload.get("T"), dtype=np.float32)
    if T.shape != (4, 4):
        raise ValueError(f"Alignment T must be 4x4, got {T.shape}")
    return T


def _find_obj_texture(mesh_path: Path) -> Optional[Path]:
    try:
        lines = mesh_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None

    mtl_files: List[Path] = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("mtllib "):
            rel = s.split(None, 1)[1].strip()
            p = (mesh_path.parent / rel).resolve()
            if p.exists():
                mtl_files.append(p)

    for mtl in mtl_files:
        try:
            mtl_lines = mtl.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        for line in mtl_lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not s.lower().startswith("map_kd "):
                continue
            try:
                toks = shlex.split(s, comments=False, posix=True)
            except Exception:
                toks = s.split()
            if len(toks) < 2:
                continue
            tex = (mtl.parent / toks[-1]).resolve()
            if tex.exists():
                return tex
    return None


def _resolve_hunyuan_dir(obj_payload: dict) -> Optional[Path]:
    processed_dir = str(obj_payload.get("processed_dir", "")).strip()
    if processed_dir:
        p = Path(processed_dir).resolve() / "Hunyuan_Gen_Input"
        if p.exists():
            return p

    ref_mesh = str(obj_payload.get("ref_mesh", "")).strip()
    if ref_mesh:
        p = Path(ref_mesh).resolve().parent
        if p.exists():
            return p
    return None


def _pick_deform_uv_template_from_source(obj_payload: dict) -> Optional[Path]:
    hdir = _resolve_hunyuan_dir(obj_payload)
    if hdir is None:
        return None
    candidates = [
        hdir / "000000_hunyuan_original_wo_remap_converted.obj",
        hdir / "000000_hunyuan_original_wo_remap.obj",
        hdir / "000000_hunyuan_original_watertight.obj",
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    converted = sorted(hdir.glob("*converted.obj"))
    if converted:
        return converted[0].resolve()
    any_objs = sorted(hdir.glob("*.obj"))
    if any_objs:
        return any_objs[0].resolve()
    return None


def _pick_deform_texture_from_source(obj_payload: dict) -> Optional[Path]:
    hdir = _resolve_hunyuan_dir(obj_payload)
    if hdir is None:
        return None
    for p in [hdir / "material_0.png", hdir / "material.png"]:
        if p.exists():
            return p.resolve()
    return None


def _load_rgb_255(path: Path) -> Optional[np.ndarray]:
    try:
        from PIL import Image  # type: ignore
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    except Exception:
        pass

    # Fallback when Pillow is unavailable in Blender env.
    try:
        img = bpy.data.images.load(str(path), check_existing=True)
        px = np.asarray(img.pixels[:], dtype=np.float32)
        if px.size < 4:
            return None
        rgba = px.reshape(-1, 4)
        return rgba[:, :3] * 255.0
    except Exception:
        return None


def _texture_luma_p99(path: Path) -> Optional[float]:
    rgb255 = _load_rgb_255(path)
    if rgb255 is None or rgb255.size == 0:
        return None
    lum = 0.2126 * rgb255[..., 0] + 0.7152 * rgb255[..., 1] + 0.0722 * rgb255[..., 2]
    return float(np.percentile(lum, 99.0))


def _texture_is_too_dark(path: Path, p99_thresh: float) -> bool:
    p99 = _texture_luma_p99(path)
    return p99 is not None and p99 < float(p99_thresh)


def _texture_dark_gain(path: Path, p99_thresh: float, target_p99: float, max_gain: float) -> Tuple[Optional[float], float]:
    p99 = _texture_luma_p99(path)
    if p99 is None:
        return None, 1.0
    if p99 >= float(p99_thresh):
        return p99, 1.0
    safe_p99 = max(1.0, float(p99))
    gain = float(target_p99) / safe_p99
    gain = float(np.clip(gain, 1.0, float(max_gain)))
    return p99, gain


def _load_obj_uv_split_template(
    template_obj: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    lines = template_obj.read_text(encoding="utf-8", errors="ignore").splitlines()

    vt_list: List[Tuple[float, float]] = []
    num_v = 0
    pair_to_split: Dict[Tuple[int, int], int] = {}
    split_to_orig_v: List[int] = []
    uv_split: List[Tuple[float, float]] = []
    faces_split: List[List[int]] = []
    faces_orig_v: List[List[int]] = []

    for ln, line in enumerate(lines, start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("v "):
            num_v += 1
            continue
        if s.startswith("vt "):
            toks = s.split()
            if len(toks) < 3:
                raise RuntimeError(f"Invalid vt line at {template_obj}:{ln}")
            u = float(toks[1])
            v = float(toks[2])
            vt_list.append((u, v))
            continue
        if not s.startswith("f "):
            continue

        corners: List[Tuple[int, int]] = []
        for tok in s.split()[1:]:
            parts = tok.split("/")
            if len(parts) < 2 or not parts[0] or not parts[1]:
                raise RuntimeError(f"Template OBJ must contain v/vt faces: {template_obj}:{ln}")
            v_idx = _resolve_obj_index(int(parts[0]), num_v)
            vt_idx = _resolve_obj_index(int(parts[1]), len(vt_list))
            if v_idx < 0 or v_idx >= num_v:
                raise RuntimeError(f"Invalid vertex index at {template_obj}:{ln}")
            if vt_idx < 0 or vt_idx >= len(vt_list):
                raise RuntimeError(f"Invalid texcoord index at {template_obj}:{ln}")
            corners.append((v_idx, vt_idx))

        if len(corners) < 3:
            continue
        for i in range(1, len(corners) - 1):
            tri = (corners[0], corners[i], corners[i + 1])
            tri_split: List[int] = []
            tri_orig: List[int] = []
            for v_idx, vt_idx in tri:
                key = (v_idx, vt_idx)
                split_idx = pair_to_split.get(key)
                if split_idx is None:
                    split_idx = len(split_to_orig_v)
                    pair_to_split[key] = split_idx
                    split_to_orig_v.append(v_idx)
                    uv_split.append(vt_list[vt_idx])
                tri_split.append(split_idx)
                tri_orig.append(v_idx)
            faces_split.append(tri_split)
            faces_orig_v.append(tri_orig)

    if not faces_split or not split_to_orig_v:
        raise RuntimeError(f"Failed to build UV split template from {template_obj}")

    # Blender uses OBJ-style UV orientation; keep V unchanged here.
    uv_split_arr = np.asarray(uv_split, dtype=np.float32)
    return (
        np.asarray(faces_split, dtype=np.int64),
        uv_split_arr,
        np.asarray(split_to_orig_v, dtype=np.int64),
        np.asarray(faces_orig_v, dtype=np.int64),
        int(num_v),
    )


def _load_obj_vertices_and_faces_only(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for ln, line in enumerate(lines, start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("v "):
            toks = s.split()
            if len(toks) < 4:
                continue
            verts.append((float(toks[1]), float(toks[2]), float(toks[3])))
            continue
        if not s.startswith("f "):
            continue
        corners: List[int] = []
        for tok in s.split()[1:]:
            parts = tok.split("/")
            if not parts[0]:
                continue
            vi = _resolve_obj_index(int(parts[0]), len(verts))
            if vi < 0 or vi >= len(verts):
                raise RuntimeError(f"Invalid vertex index in {path}:{ln}")
            corners.append(vi)
        if len(corners) < 3:
            continue
        for i in range(1, len(corners) - 1):
            faces.append((corners[0], corners[i], corners[i + 1]))
    if not verts or not faces:
        raise RuntimeError(f"Invalid/empty OBJ mesh: {path}")
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64)


def _load_deform_mesh_map(mesh_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for p in sorted(mesh_dir.glob("frame_*.obj")):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        out[fid] = p
    return out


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


def _set_world(scene: bpy.types.Scene, gray: float, strength: float, hdr_path: Optional[Path] = None) -> None:
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    if nt is None:
        return
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    g = float(np.clip(gray, 0.0, 1.0))
    strength = float(max(0.0, strength))

    if hdr_path is not None:
        light_path = nodes.new("ShaderNodeLightPath")
        env_tex = nodes.new("ShaderNodeTexEnvironment")
        bg_env = nodes.new("ShaderNodeBackground")
        bg_cam = nodes.new("ShaderNodeBackground")
        mix_shader = nodes.new("ShaderNodeMixShader")
        world_out = nodes.new("ShaderNodeOutputWorld")

        light_path.location = (-820.0, -140.0)
        env_tex.location = (-820.0, 120.0)
        bg_env.location = (-520.0, 120.0)
        bg_cam.location = (-520.0, -120.0)
        mix_shader.location = (-240.0, 0.0)
        world_out.location = (40.0, 0.0)

        env_tex.image = bpy.data.images.load(str(hdr_path), check_existing=True)
        bg_env.inputs["Strength"].default_value = strength
        bg_cam.inputs["Color"].default_value = (g, g, g, 1.0)
        bg_cam.inputs["Strength"].default_value = strength

        links.new(env_tex.outputs["Color"], bg_env.inputs["Color"])
        links.new(light_path.outputs["Is Camera Ray"], mix_shader.inputs["Fac"])
        links.new(bg_env.outputs["Background"], mix_shader.inputs[1])
        links.new(bg_cam.outputs["Background"], mix_shader.inputs[2])
        links.new(mix_shader.outputs["Shader"], world_out.inputs["Surface"])
        return

    bg = nodes.new("ShaderNodeBackground")
    world_out = nodes.new("ShaderNodeOutputWorld")
    bg.location = (-240.0, 0.0)
    world_out.location = (40.0, 0.0)
    bg.inputs["Color"].default_value = (g, g, g, 1.0)
    bg.inputs["Strength"].default_value = strength
    links.new(bg.outputs["Background"], world_out.inputs["Surface"])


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


def _build_textured_material(
    texture_path: Path,
    mat_cache: Dict[str, bpy.types.Material],
    color_gain: float = 1.0,
    use_unlit: bool = False,
    emission_strength: float = 1.0,
) -> bpy.types.Material:
    gain = max(1.0, float(color_gain))
    key = (
        f"{texture_path.resolve()}|gain={gain:.3f}|"
        f"unlit={int(bool(use_unlit))}|emit={float(emission_strength):.3f}"
    )
    mat = mat_cache.get(key)
    if mat is not None:
        return mat

    # Use path-derived unique material name so different objects with
    # same filename (e.g. many "material_0.png") don't overwrite each other.
    tex_id = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    mat_name = f"Tex_{_safe_name(texture_path.stem)}_{tex_id}"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    if nt is None:
        mat_cache[key] = mat
        return mat
    nt.nodes.clear()
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(texture_path), check_existing=True)
    n_tex.image = img
    color_socket = n_tex.outputs["Color"]
    if gain > 1.001:
        n_hsv = nt.nodes.new("ShaderNodeHueSaturation")
        n_hsv.inputs["Value"].default_value = gain
        nt.links.new(n_tex.outputs["Color"], n_hsv.inputs["Color"])
        color_socket = n_hsv.outputs["Color"]
    if use_unlit:
        n_em = nt.nodes.new("ShaderNodeEmission")
        n_em.inputs["Strength"].default_value = float(max(0.0, emission_strength))
        nt.links.new(color_socket, n_em.inputs["Color"])
        nt.links.new(n_em.outputs["Emission"], n_out.inputs["Surface"])
    else:
        n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(color_socket, n_bsdf.inputs["Base Color"])
        nt.links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
    mat_cache[key] = mat
    return mat


def _build_mesh_object(
    name: str,
    verts: np.ndarray,
    faces: np.ndarray,
    uv_arr: Optional[np.ndarray],
    texture_path: Optional[Path],
    texture_gain: float,
    mat_cache: Dict[str, bpy.types.Material],
    use_unlit: bool,
    emission_strength: float,
) -> bpy.types.Object:
    mesh_data = bpy.data.meshes.new(_safe_name(name))
    mesh_data.from_pydata(verts.tolist(), [], faces.tolist())
    mesh_data.update()
    if len(mesh_data.polygons) > 0:
        for poly in mesh_data.polygons:
            poly.use_smooth = True

    if uv_arr is not None and uv_arr.ndim == 2 and uv_arr.shape[0] == verts.shape[0] and uv_arr.shape[1] >= 2:
        uv_layer = mesh_data.uv_layers.new(name="UVMap")
        for li, loop in enumerate(mesh_data.loops):
            vi = int(loop.vertex_index)
            uv_layer.data[li].uv = (float(uv_arr[vi, 0]), float(uv_arr[vi, 1]))

    obj = bpy.data.objects.new(_safe_name(name), mesh_data)
    if texture_path is not None and texture_path.exists():
        mat = _build_textured_material(
            texture_path,
            mat_cache=mat_cache,
            color_gain=float(texture_gain),
            use_unlit=bool(use_unlit),
            emission_strength=float(emission_strength),
        )
        if len(mesh_data.materials) == 0:
            mesh_data.materials.append(mat)
        else:
            for i in range(len(mesh_data.materials)):
                mesh_data.materials[i] = mat
    return obj


def _transform_points(T: np.ndarray, verts: np.ndarray) -> np.ndarray:
    ones = np.ones((verts.shape[0], 1), dtype=np.float32)
    verts_h = np.concatenate([verts, ones], axis=1)
    return (T @ verts_h.T).T[:, :3]


def _update_bbox(bbox_min: np.ndarray, bbox_max: np.ndarray, verts: np.ndarray) -> None:
    if verts.size <= 0:
        return
    bbox_min[:] = np.minimum(bbox_min, np.min(verts, axis=0))
    bbox_max[:] = np.maximum(bbox_max, np.max(verts, axis=0))


def _build_flat_material(
    mat_cache: Dict[str, bpy.types.Material],
    gray: float,
) -> bpy.types.Material:
    g = float(np.clip(gray, 0.0, 1.0))
    key = f"flat_gray|{g:.3f}"
    mat = mat_cache.get(key)
    if mat is not None:
        return mat

    mat_name = f"FlatGray_{int(round(g * 1000.0)):03d}"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    if nt is None:
        mat_cache[key] = mat
        return mat
    nt.nodes.clear()
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    n_bsdf.inputs["Base Color"].default_value = (g, g, g, 1.0)
    n_bsdf.inputs["Roughness"].default_value = 0.95
    if "Specular IOR Level" in n_bsdf.inputs:
        n_bsdf.inputs["Specular IOR Level"].default_value = 0.0
    elif "Specular" in n_bsdf.inputs:
        n_bsdf.inputs["Specular"].default_value = 0.0
    nt.links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
    mat_cache[key] = mat
    return mat


def _add_visual_plane(
    scene: bpy.types.Scene,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    mat_cache: Dict[str, bpy.types.Material],
    plane_scale: float,
    plane_gray: float,
) -> None:
    if not np.isfinite(bbox_min).all() or not np.isfinite(bbox_max).all():
        return
    extent = bbox_max - bbox_min
    max_extent = float(max(extent[0], extent[1], 1.0e-2))
    half = max_extent * max(float(plane_scale), 0.2) * 0.5
    cx = float(0.5 * (bbox_min[0] + bbox_max[0]))
    cy = float(0.5 * (bbox_min[1] + bbox_max[1]))
    # Sink the visual plane slightly below z=0 to avoid z-fighting at contact.
    plane_z = float(-max(1.0e-4, 1.0e-3 * max_extent))
    verts = np.asarray(
        [
            [cx - half, cy - half, plane_z],
            [cx + half, cy - half, plane_z],
            [cx + half, cy + half, plane_z],
            [cx - half, cy + half, plane_z],
        ],
        dtype=np.float32,
    )
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    mesh_data = bpy.data.meshes.new("table_plane")
    mesh_data.from_pydata(verts.tolist(), [], faces.tolist())
    mesh_data.update()
    mat = _build_flat_material(mat_cache, gray=plane_gray)
    mesh_data.materials.append(mat)
    obj = bpy.data.objects.new("table_plane", mesh_data)
    scene.collection.objects.link(obj)


def main() -> None:
    args = parse_args()

    run_dir = Path(args.run_dir).resolve()
    config_path = Path(args.config).resolve()
    result_npz = Path(args.result_npz).resolve()
    output_video = Path(args.output_video).resolve()
    output_rgba_dir = Path(args.output_rgba_dir).resolve() if args.output_rgba_dir else None
    deform_root = Path(args.deform_root).resolve() if args.deform_root else None
    deform_manifest = Path(args.deform_manifest).resolve() if args.deform_manifest else None

    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    categories = {o["name"]: str(o.get("category", "")).lower() for o in cfg.get("objects", [])}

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

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    fps = float(args.fps)
    if fps <= 0:
        raise ValueError("fps must be > 0")
    scene.render.fps = int(round(fps))
    scene.render.fps_base = float(scene.render.fps) / fps
    _set_engine(scene, args.engine)
    _set_color_management(scene)
    hdr_path = None
    if str(args.hdr).strip():
        hdr_path = Path(str(args.hdr)).expanduser().resolve()
        if not hdr_path.exists():
            raise FileNotFoundError(hdr_path)
    _set_world(scene, gray=float(args.bg_gray), strength=float(args.world_strength), hdr_path=hdr_path)
    scene.render.film_transparent = bool(args.transparent_bg)
    _set_basic_lighting(scene, sun_energy=float(args.sun_energy))

    align_T = _load_alignment(args.alignment)
    cv_to_scene = _cv_to_scene_matrix(args.coord)
    world_conv = _world_conv_matrix(args.world_conv)
    cv_cam_to_bl_cam = _camera_axis_matrix(args.camera_axis)
    scene_from_cv_aligned = cv_to_scene @ world_conv @ align_T

    mat_cache: Dict[str, bpy.types.Material] = {}
    bbox_min_scene = np.full(3, np.inf, dtype=np.float32)
    bbox_max_scene = np.full(3, -np.inf, dtype=np.float32)

    rigid_objects: List[Dict[str, object]] = []
    objects_root = run_dir / "objects"
    if objects_root.exists():
        for obj_dir in sorted([d for d in objects_root.iterdir() if d.is_dir()]):
            name = obj_dir.name
            category = categories.get(name, "")
            if category == "deform":
                continue
            try:
                mesh_path = _pick_mesh_path(obj_dir)
                pose_json = _pick_pose_json(
                    obj_dir,
                    category=category,
                    pose_name=str(args.pose_name),
                    use_locked_static=bool(args.use_locked_static),
                )
            except Exception as exc:
                print(f"[Warn] Skip rigid/static {name}: {exc}")
                continue

            try:
                verts, faces, uv_arr = _load_obj_mesh(mesh_path)
            except Exception as exc:
                print(f"[Warn] Skip rigid/static {name}: mesh parse failed: {exc}")
                continue
            tex_path = _find_obj_texture(mesh_path)
            tex_gain = 1.0
            if args.dark_texture_fallback_ref:
                ref_img = obj_dir / "mid_files" / "ref_img.png"
                if tex_path is not None and tex_path.exists():
                    p99, gain = _texture_dark_gain(
                        tex_path,
                        p99_thresh=float(args.dark_texture_thresh),
                        target_p99=float(args.dark_texture_target_p99),
                        max_gain=float(args.dark_texture_max_gain),
                    )
                    if gain > 1.001:
                        tex_gain = gain
                        p99_str = f"{p99:.2f}" if p99 is not None else "n/a"
                        print(f"[Info] rigid/static {name}: dark texture p99={p99_str}, apply gain x{gain:.2f} on {tex_path}")
                elif ref_img.exists():
                    prev = str(tex_path) if tex_path is not None else "<none>"
                    tex_path = ref_img.resolve()
                    print(f"[Info] rigid/static {name}: fallback missing texture {prev} -> {tex_path}")
            obj = _build_mesh_object(
                name=name,
                verts=verts,
                faces=faces,
                uv_arr=uv_arr,
                texture_path=tex_path,
                texture_gain=tex_gain,
                mat_cache=mat_cache,
                use_unlit=bool(args.unlit_texture),
                emission_strength=float(args.unlit_emission_strength),
            )
            scene.collection.objects.link(obj)
            obj.rotation_mode = "QUATERNION"

            pose_map = _load_pose_map(pose_json)
            pose_ids = sorted(pose_map.keys())
            if pose_ids:
                pf0 = 0 if 0 in pose_map else _nearest_key(0, pose_ids)
                c_T_o0 = pose_map[pf0]
                w_T_o0 = np.linalg.inv(extrinsics[0]).astype(np.float32) @ c_T_o0
                scene_T_o0 = scene_from_cv_aligned @ w_T_o0
                _update_bbox(bbox_min_scene, bbox_max_scene, _transform_points(scene_T_o0, verts))
            rigid_objects.append(
                {
                    "name": name,
                    "obj": obj,
                    "pose_map": pose_map,
                    "pose_ids": pose_ids,
                }
            )

    deform_objects: List[Dict[str, object]] = []
    manifest_path: Optional[Path] = None
    if deform_root is not None:
        if deform_manifest is not None:
            manifest_path = deform_manifest
        else:
            manifest_path = deform_root / run_dir.name / "manifest.json"
    if manifest_path is not None and manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        for obj_payload in payload.get("objects", []):
            name = str(obj_payload.get("name", "")).strip()
            if not name:
                continue
            if deform_root is None:
                continue
            frames_dir = deform_root / run_dir.name / name / str(args.deform_frames_dir)
            fallback_dir = deform_root / run_dir.name / name / "world_mesh_frames"
            if not frames_dir.exists():
                if str(args.deform_frames_dir) == "world_mesh_frames_physics" and fallback_dir.exists():
                    print(
                        f"[Warn] Deform {name}: missing physics frames {frames_dir}, "
                        f"fallback to {fallback_dir}"
                    )
                    frames_dir = fallback_dir
                else:
                    print(f"[Warn] Skip deform {name}: missing {frames_dir}")
                    continue
            mesh_map = _load_deform_mesh_map(frames_dir)
            if not mesh_map:
                if (
                    str(args.deform_frames_dir) == "world_mesh_frames_physics"
                    and frames_dir != fallback_dir
                    and fallback_dir.exists()
                ):
                    print(
                        f"[Warn] Deform {name}: empty physics frames in {frames_dir}, "
                        f"fallback to {fallback_dir}"
                    )
                    frames_dir = fallback_dir
                    mesh_map = _load_deform_mesh_map(frames_dir)
                if not mesh_map:
                    print(f"[Warn] Skip deform {name}: empty frames in {frames_dir}")
                    continue
            tex_override = _pick_deform_texture_from_source(obj_payload)
            uv_template_obj = _pick_deform_uv_template_from_source(obj_payload)
            template_faces_split: Optional[np.ndarray] = None
            template_uv_split: Optional[np.ndarray] = None
            template_split_to_orig_v: Optional[np.ndarray] = None
            template_faces_orig_v: Optional[np.ndarray] = None
            template_orig_v_count: Optional[int] = None
            if uv_template_obj is not None:
                try:
                    (
                        template_faces_split,
                        template_uv_split,
                        template_split_to_orig_v,
                        template_faces_orig_v,
                        template_orig_v_count,
                    ) = _load_obj_uv_split_template(uv_template_obj)
                    print(
                        f"[Info] Deform {name}: use UV split template {uv_template_obj} "
                        f"(orig_v={template_orig_v_count}, split_v={template_uv_split.shape[0]})"
                    )
                except Exception as exc:
                    print(f"[Warn] Deform {name}: UV template parse failed, fallback to frame UVs: {exc}")
                    template_faces_split = None
                    template_uv_split = None
                    template_split_to_orig_v = None
                    template_faces_orig_v = None
                    template_orig_v_count = None
            obj_by_fid: Dict[int, bpy.types.Object] = {}
            for fid in sorted(mesh_map.keys()):
                mesh_path = mesh_map[fid]
                try:
                    if (
                        template_faces_split is not None
                        and template_uv_split is not None
                        and template_split_to_orig_v is not None
                        and template_faces_orig_v is not None
                        and template_orig_v_count is not None
                    ):
                        verts_raw, faces_raw = _load_obj_vertices_and_faces_only(mesh_path)
                        if verts_raw.shape[0] != template_orig_v_count:
                            raise RuntimeError(
                                f"vertex count mismatch: frame={verts_raw.shape[0]} template={template_orig_v_count}"
                            )
                        if (
                            faces_raw.shape != template_faces_orig_v.shape
                            or not np.array_equal(faces_raw, template_faces_orig_v)
                        ):
                            raise RuntimeError("face topology mismatch with UV template")
                        verts = verts_raw[template_split_to_orig_v]
                        faces = template_faces_split
                        uv_arr = template_uv_split
                    else:
                        verts, faces, uv_arr = _load_obj_mesh(mesh_path)
                except Exception as exc:
                    print(f"[Warn] Skip deform frame {name}:{fid}: {exc}")
                    continue
                tex_path = tex_override if tex_override is not None else _find_obj_texture(mesh_path)
                obj = _build_mesh_object(
                    name=f"{name}_frame_{fid:06d}",
                    verts=verts,
                    faces=faces,
                    uv_arr=uv_arr,
                    texture_path=tex_path,
                    texture_gain=1.0,
                    mat_cache=mat_cache,
                    use_unlit=bool(args.unlit_texture),
                    emission_strength=float(args.unlit_emission_strength),
                )
                scene.collection.objects.link(obj)
                obj.matrix_world = Matrix(scene_from_cv_aligned.tolist())
                if fid == min(mesh_map.keys()):
                    _update_bbox(bbox_min_scene, bbox_max_scene, _transform_points(scene_from_cv_aligned, verts))
                obj_by_fid[fid] = obj
            if not obj_by_fid:
                print(f"[Warn] Skip deform {name}: no valid frames after OBJ parse.")
                continue
            deform_objects.append(
                {
                    "name": name,
                    "mesh_map": mesh_map,
                    "mesh_ids": sorted(mesh_map.keys()),
                    "obj_by_fid": obj_by_fid,
                }
            )
            print(f"[Info] Deform {name}: frames={len(mesh_map)}, texture={tex_override}")
    elif manifest_path is not None:
        print(f"[Warn] Deform manifest not found: {manifest_path}. Render rigid/static only.")

    if args.add_plane:
        _add_visual_plane(
            scene,
            bbox_min=bbox_min_scene,
            bbox_max=bbox_max_scene,
            mat_cache=mat_cache,
            plane_scale=float(args.plane_scale),
            plane_gray=float(args.plane_gray),
        )

    # Animate rigid/static transforms.
    for frame in range(num_frames):
        cam_to_world_cv = np.linalg.inv(extrinsics[frame]).astype(np.float32)
        for robj in rigid_objects:
            pose_map = robj["pose_map"]
            pose_ids = robj["pose_ids"]
            pf = frame if frame in pose_map else _nearest_key(frame, pose_ids)
            c_T_o = pose_map[pf]
            w_T_o = cam_to_world_cv @ c_T_o
            world_m = scene_from_cv_aligned @ w_T_o
            obj = robj["obj"]
            obj.matrix_world = Matrix(world_m.tolist())
            obj.keyframe_insert(data_path="location", frame=frame)
            obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            obj.keyframe_insert(data_path="scale", frame=frame)

    # Visibility schedule for deform per-frame meshes.
    for frame in range(num_frames):
        for dobj in deform_objects:
            mesh_map = dobj["mesh_map"]
            mesh_ids = dobj["mesh_ids"]
            show_fid = frame if frame in mesh_map else _nearest_key(frame, mesh_ids)
            obj_by_fid = dobj["obj_by_fid"]
            for fid, obj in obj_by_fid.items():
                visible = int(fid) == int(show_fid)
                obj.hide_render = not visible
                obj.hide_viewport = not visible
                obj.keyframe_insert(data_path="hide_render", frame=frame)
                obj.keyframe_insert(data_path="hide_viewport", frame=frame)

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

    for frame in range(num_frames):
        cam_to_world_cv = np.linalg.inv(extrinsics[frame]).astype(np.float32)
        world_m = scene_from_cv_aligned @ cam_to_world_cv @ cv_cam_to_bl_cam
        _apply_intrinsics_to_camera(cam_data, intrinsics[frame], width, height)
        cam_obj.matrix_world = Matrix(world_m.tolist())
        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        cam_obj.keyframe_insert(data_path="scale", frame=frame)
        cam_data.keyframe_insert(data_path="lens", frame=frame)
        cam_data.keyframe_insert(data_path="shift_x", frame=frame)
        cam_data.keyframe_insert(data_path="shift_y", frame=frame)
        cam_data.keyframe_insert(data_path="sensor_height", frame=frame)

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
