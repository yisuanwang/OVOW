#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shlex
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import trimesh
from pygltflib import (
    Accessor,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Asset,
    Buffer,
    BufferView,
    Camera,
    GLTF2,
    Image,
    Material,
    Mesh,
    Node,
    PbrMetallicRoughness,
    Primitive,
    Scene,
    Texture,
    TextureInfo,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export animated GLB for OnePoseviaGen results.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Run dir, e.g. .../video_pipeline_xxx/V1")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON used for categories")
    parser.add_argument("--output", type=Path, required=True, help="Output .glb path")
    parser.add_argument(
        "--alignment",
        type=Path,
        default=None,
        help="Optional alignment JSON with 4x4 transform matrix 'T' to apply in world coordinates",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Frames per second for animation timeline")
    parser.add_argument("--use-locked-static", action="store_true", help="Use poses_locked.json if exists for static objects")
    parser.add_argument(
        "--pose-name",
        type=str,
        default="",
        help="Override pose json filename under pose_result (e.g., poses_physics.json)",
    )
    parser.add_argument("--animate-camera", action="store_true", help="Export animated camera from result.npz")
    parser.add_argument("--add-plane", action="store_true", help="Add a static plane at Z=0 for visualization")
    parser.add_argument("--plane-scale", type=float, default=1.2, help="Plane size scale vs scene bbox")
    parser.add_argument(
        "--plane-z",
        type=str,
        default="zero",
        choices=("zero", "minz", "static_minz"),
        help="Plane Z position: zero=Z=0, minz=use scene minimum Z, static_minz=use static objects minimum Z",
    )
    parser.add_argument(
        "--coord",
        type=str,
        default="gltf",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help=(
            "Coordinate conversion from OpenCV world: gltf=flipY, opengl=flipY+flipZ, "
            "blender=旧版带flip_x, blender_noflip=推荐(不翻转X), blender_zup=Z-up, raw=no change"
        ),
    )
    return parser.parse_args()


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def _pick_mesh_path(obj_dir: Path) -> Path:
    candidates: List[Path] = []
    candidates.append(obj_dir / "mid_files" / "scaled_mesh.obj")
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"No mesh found in {obj_dir}")


def _find_obj_texture(mesh_path: Path) -> Path | None:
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
            # OBJ/MTL options can be present; the last token is usually the texture path.
            tex_rel = toks[-1]
            tex = (mtl.parent / tex_rel).resolve()
            if tex.exists():
                return tex
    return None


def _load_pose_json(obj_dir: Path, use_locked: bool, pose_name: str = "") -> Path:
    pose_dir = obj_dir / "pose_result"
    if pose_name:
        custom = pose_dir / pose_name
        if custom.exists():
            return custom
    locked = pose_dir / "poses_locked.json"
    default = pose_dir / "poses.json"
    if use_locked and locked.exists():
        return locked
    if default.exists():
        return default
    raise FileNotFoundError(f"No poses.json under {pose_dir}")


def _load_pose_sequence(pose_json: Path, num_frames: int) -> List[np.ndarray]:
    with pose_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    pose_map: Dict[int, np.ndarray] = {}
    for k, v in data.items():
        try:
            idx = int(k)
        except Exception:
            continue
        pose_map[idx] = np.asarray(v, dtype=np.float32)
    if not pose_map:
        raise ValueError(f"No valid poses in {pose_json}")
    available = sorted(pose_map.keys())
    seq: List[np.ndarray] = []
    for i in range(num_frames):
        if i in pose_map:
            seq.append(pose_map[i])
        else:
            nearest = min(available, key=lambda x: abs(x - i))
            seq.append(pose_map[nearest])
    return seq


def _parse_frame_id(path: Path) -> int | None:
    stem = path.stem
    if stem.startswith("frame_"):
        stem = stem[len("frame_") :]
    try:
        return int(stem)
    except Exception:
        return None


def _load_visible_mask_frames(mask_dir: Path) -> set[int] | None:
    if not mask_dir.exists():
        return None
    visible: set[int] = set()
    found = False
    for path in sorted(mask_dir.glob("*.png")):
        frame_id = _parse_frame_id(path)
        if frame_id is None:
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        found = True
        if int(np.count_nonzero(mask)) > 0:
            visible.add(frame_id)
    return visible if found else None


def _matrix_to_quat(m: np.ndarray) -> np.ndarray:
    # returns (x, y, z, w)
    r = m[:3, :3]
    trace = np.trace(r)
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    else:
        if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
    quat = np.array([x, y, z, w], dtype=np.float32)
    # normalize
    quat = quat / np.linalg.norm(quat)
    return quat


def _load_alignment(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "T" not in data:
        raise KeyError(f"'T' not found in alignment file: {path}")
    T = np.asarray(data["T"], dtype=np.float32)
    if T.shape != (4, 4):
        raise ValueError(f"Alignment 'T' must be 4x4, got {T.shape}")
    return T


class BufferBuilder:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.bufferViews: List[BufferView] = []
        self.accessors: List[Accessor] = []

    def _align(self, alignment: int = 4) -> None:
        padding = (-len(self.buffer)) % alignment
        if padding:
            self.buffer.extend(b"\x00" * padding)

    def add_array(self, arr: np.ndarray, accessor_type: str, component_type: int, normalized: bool = False) -> int:
        arr = np.asarray(arr)
        self._align(4)
        byte_offset = len(self.buffer)
        data = arr.tobytes()
        self.buffer.extend(data)
        view = BufferView(buffer=0, byteOffset=byte_offset, byteLength=len(data))
        view_index = len(self.bufferViews)
        self.bufferViews.append(view)

        count = arr.shape[0]
        accessor = Accessor(
            bufferView=view_index,
            byteOffset=0,
            componentType=component_type,
            count=count,
            type=accessor_type,
            normalized=normalized,
        )
        if accessor_type == "VEC3" and component_type == 5126:
            accessor.min = arr.min(axis=0).tolist()
            accessor.max = arr.max(axis=0).tolist()
        if accessor_type == "SCALAR" and component_type == 5126:
            accessor.min = [float(arr.min())]
            accessor.max = [float(arr.max())]

        accessor_index = len(self.accessors)
        self.accessors.append(accessor)
        return accessor_index


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    output_path = args.output.resolve()

    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    # Load config categories
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    categories = {o["name"]: str(o.get("category", "")).lower() for o in cfg.get("objects", [])}

    # Load camera extrinsics
    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)
    data = np.load(result_npz)
    extrinsics = data["extrinsics"]  # world->camera
    intrinsics = data["intrinsics"]
    num_frames = extrinsics.shape[0]

    align_T = _load_alignment(args.alignment)

    fps = float(args.fps)
    times = np.arange(num_frames, dtype=np.float32) / max(1e-6, fps)

    # Root transform: OpenCV (x right, y down, z forward)
    if args.coord == "raw":
        cv_to_gltf = np.eye(4, dtype=np.float32)
    elif args.coord == "opengl":
        # right-handed rotation (flip Y and Z)
        cv_to_gltf = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    elif args.coord == "blender":
        # 旧版: 带 flip_x（可能导致左右反）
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
        cv_to_gltf = flip_x @ (rot_x_neg_90 @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32))
    elif args.coord == "blender_noflip":
        # 推荐: 不翻转 X，避免左右镜像
        rot_x_neg_90 = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        cv_to_gltf = rot_x_neg_90 @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    elif args.coord == "blender_zup":
        # Non-standard glTF: keep plane on +Z for Blender when Y-up conversion is disabled
        cv_to_gltf = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    else:
        # default glTF: flip Y only
        cv_to_gltf = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)

    builder = BufferBuilder()
    gltf = GLTF2(asset=Asset(version="2.0"))
    gltf.images = []
    gltf.textures = []
    gltf.materials = [
        Material(
            name="default",
            pbrMetallicRoughness=PbrMetallicRoughness(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                metallicFactor=0.0,
                roughnessFactor=1.0,
            ),
        )
    ]
    texture_mat_cache: Dict[str, int] = {}

    def _material_for_texture_path(tex_path: Path | None, has_uv: bool) -> int:
        if tex_path is None or not has_uv:
            return 0
        key = str(tex_path.resolve())
        if key in texture_mat_cache:
            return texture_mat_cache[key]
        img_index = len(gltf.images)
        gltf.images.append(Image(uri=key))
        tex_index = len(gltf.textures)
        gltf.textures.append(Texture(source=img_index))
        mat = Material(
            name=f"tex_{tex_path.stem}",
            pbrMetallicRoughness=PbrMetallicRoughness(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                metallicFactor=0.0,
                roughnessFactor=1.0,
                baseColorTexture=TextureInfo(index=tex_index),
            ),
        )
        mat_index = len(gltf.materials)
        gltf.materials.append(mat)
        texture_mat_cache[key] = mat_index
        return mat_index

    nodes: List[Node] = []
    meshes: List[Mesh] = []

    # Root node
    root = Node(name="root_cv2gl", matrix=cv_to_gltf.T.flatten().tolist())
    root_index = 0
    nodes.append(root)

    animation_channels: List[AnimationChannel] = []
    animation_samplers: List[AnimationSampler] = []

    def _append_visibility_scale_animation(node_index: int, node: Node, visible_frames: set[int] | None) -> None:
        if visible_frames is None:
            return
        bounded_visible = {idx for idx in visible_frames if 0 <= idx < num_frames}
        if len(bounded_visible) >= num_frames:
            return
        scales = np.asarray(
            [[1.0, 1.0, 1.0] if i in bounded_visible else [0.0, 0.0, 0.0] for i in range(num_frames)],
            dtype=np.float32,
        )
        if 0 not in bounded_visible:
            node.scale = [0.0, 0.0, 0.0]
        time_acc = builder.add_array(times, "SCALAR", 5126)
        scale_acc = builder.add_array(scales, "VEC3", 5126)
        scale_sampler = AnimationSampler(input=time_acc, output=scale_acc, interpolation="STEP")
        scale_sampler_index = len(animation_samplers)
        animation_samplers.append(scale_sampler)
        animation_channels.append(
            AnimationChannel(
                sampler=scale_sampler_index,
                target=AnimationChannelTarget(node=node_index, path="scale"),
            )
        )

    # Build meshes + nodes
    objects_root = run_dir / "objects"
    bbox_min = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
    bbox_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
    bbox_min_static = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
    for obj_dir in sorted([d for d in objects_root.iterdir() if d.is_dir()]):
        name = obj_dir.name
        if name not in categories:
            # Ignore helper folders (e.g. objects/fluxoutput) that are not real scene objects.
            print(f"[Warn] Skip unknown object dir not in config: {name}")
            continue
        category = categories.get(name, "")
        visible_frames = _load_visible_mask_frames(obj_dir / "masks")
        if visible_frames is not None and len(visible_frames) < num_frames:
            print(f"[Info] {name}: visible in {len(visible_frames)}/{num_frames} frames from masks")

        try:
            pose_path = _load_pose_json(
                obj_dir, use_locked=(args.use_locked_static and category == "static"), pose_name=args.pose_name
            )
            pose_seq = _load_pose_sequence(pose_path, num_frames)
        except Exception as exc:
            print(f"[Warn] Skip {name}: pose load failed: {exc}")
            continue

        # Mesh
        try:
            mesh_path = _pick_mesh_path(obj_dir)
            mesh = trimesh.load(mesh_path, force="mesh")
        except Exception as exc:
            print(f"[Warn] Skip {name}: mesh load failed: {exc}")
            continue
        if mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
            mesh.rezero()
            mesh = mesh.copy()
            mesh.vertex_normals = mesh.vertex_normals

        positions = np.asarray(mesh.vertices, dtype=np.float32)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        indices = np.asarray(mesh.faces, dtype=np.uint32).reshape(-1)

        pos_acc = builder.add_array(positions, "VEC3", 5126)
        nrm_acc = builder.add_array(normals, "VEC3", 5126)
        idx_acc = builder.add_array(indices, "SCALAR", 5125)

        attrs = {"POSITION": pos_acc, "NORMAL": nrm_acc}
        uv = getattr(mesh.visual, "uv", None)
        has_uv = False
        if uv is not None:
            uv_arr = np.asarray(uv, dtype=np.float32)
            if uv_arr.ndim == 2 and uv_arr.shape[0] == positions.shape[0] and uv_arr.shape[1] >= 2:
                # OBJ UV convention differs from glTF; flip V for correct glTF sampling.
                uv_gltf = uv_arr[:, :2].copy()
                uv_gltf[:, 1] = 1.0 - uv_gltf[:, 1]
                uv_acc = builder.add_array(uv_gltf, "VEC2", 5126)
                attrs["TEXCOORD_0"] = uv_acc
                has_uv = True

        if getattr(mesh.visual, "vertex_colors", None) is not None:
            colors = np.asarray(mesh.visual.vertex_colors, dtype=np.uint8)
            if colors.shape[1] == 3:
                alpha = np.full((colors.shape[0], 1), 255, dtype=np.uint8)
                colors = np.concatenate([colors, alpha], axis=1)
            col_acc = builder.add_array(colors, "VEC4", 5121, normalized=True)
            attrs["COLOR_0"] = col_acc

        texture_path = _find_obj_texture(mesh_path)
        material_index = _material_for_texture_path(texture_path, has_uv=has_uv)
        primitive = Primitive(attributes=attrs, indices=idx_acc, material=material_index)
        mesh_gltf = Mesh(primitives=[primitive], name=_safe_name(name))
        mesh_index = len(meshes)
        meshes.append(mesh_gltf)

        # Node
        node = Node(name=name, mesh=mesh_index)
        node_index = len(nodes)
        nodes.append(node)

        # Attach to root
        root.children = (root.children or []) + [node_index]

        # Build animation for rigid objects; static objects keep constant if locked
        if category == "static" and args.use_locked_static:
            # Use the first visible frame transform for sparse objects; otherwise frame 0.
            ref_frame = min(visible_frames) if visible_frames else 0
            ref_frame = int(np.clip(ref_frame, 0, num_frames - 1))
            w_T_o = np.linalg.inv(extrinsics[ref_frame]) @ pose_seq[ref_frame]
            if align_T is not None:
                w_T_o = align_T @ w_T_o
            if visible_frames is None or visible_frames:
                verts_h = np.concatenate(
                    [positions.astype(np.float32), np.ones((positions.shape[0], 1), dtype=np.float32)], axis=1
                )
                verts_w = (w_T_o @ verts_h.T).T[:, :3]
                bbox_min = np.minimum(bbox_min, verts_w.min(axis=0))
                bbox_max = np.maximum(bbox_max, verts_w.max(axis=0))
                bbox_min_static = np.minimum(bbox_min_static, verts_w.min(axis=0))
            t = w_T_o[:3, 3]
            q = _matrix_to_quat(w_T_o)
            node.translation = t.tolist()
            node.rotation = q.tolist()
            _append_visibility_scale_animation(node_index, node, visible_frames)
            continue

        # Animated object
        translations: List[List[float]] = []
        rotations: List[List[float]] = []
        bbox_recorded = False
        for i in range(num_frames):
            w_T_o = np.linalg.inv(extrinsics[i]) @ pose_seq[i]
            if align_T is not None:
                w_T_o = align_T @ w_T_o
            translations.append(w_T_o[:3, 3].astype(np.float32).tolist())
            rotations.append(_matrix_to_quat(w_T_o).tolist())
            visible = visible_frames is None or i in visible_frames
            if visible and not bbox_recorded:
                verts_h = np.concatenate(
                    [positions.astype(np.float32), np.ones((positions.shape[0], 1), dtype=np.float32)], axis=1
                )
                verts_w = (w_T_o @ verts_h.T).T[:, :3]
                bbox_min = np.minimum(bbox_min, verts_w.min(axis=0))
                bbox_max = np.maximum(bbox_max, verts_w.max(axis=0))
                if category == "static":
                    bbox_min_static = np.minimum(bbox_min_static, verts_w.min(axis=0))
                bbox_recorded = True

        time_acc = builder.add_array(times, "SCALAR", 5126)
        trans_acc = builder.add_array(np.asarray(translations, dtype=np.float32), "VEC3", 5126)
        rot_acc = builder.add_array(np.asarray(rotations, dtype=np.float32), "VEC4", 5126)

        trans_sampler = AnimationSampler(input=time_acc, output=trans_acc, interpolation="LINEAR")
        rot_sampler = AnimationSampler(input=time_acc, output=rot_acc, interpolation="LINEAR")

        trans_sampler_index = len(animation_samplers)
        animation_samplers.append(trans_sampler)
        rot_sampler_index = len(animation_samplers)
        animation_samplers.append(rot_sampler)

        animation_channels.append(
            AnimationChannel(
                sampler=trans_sampler_index,
                target=AnimationChannelTarget(node=node_index, path="translation"),
            )
        )
        animation_channels.append(
            AnimationChannel(
                sampler=rot_sampler_index,
                target=AnimationChannelTarget(node=node_index, path="rotation"),
            )
        )
        _append_visibility_scale_animation(node_index, node, visible_frames)

    # Optional camera animation
    if args.animate_camera:
        # build a simple perspective camera
        K0 = intrinsics[0]
        height = int(data["video"].shape[2]) if "video" in data else int(data["depths"].shape[1])
        width = int(data["video"].shape[3]) if "video" in data else int(data["depths"].shape[2])
        fy = float(K0[1, 1])
        yfov = 2.0 * math.atan(0.5 * height / max(1e-6, fy))
        aspect = float(width) / float(height)

        gltf.cameras = [Camera(type="perspective", perspective={"yfov": yfov, "aspectRatio": aspect, "znear": 0.01})]
        cam_node = Node(name="camera", camera=0)
        cam_node_index = len(nodes)
        nodes.append(cam_node)
        root.children = (root.children or []) + [cam_node_index]

        cam_translations: List[List[float]] = []
        cam_rotations: List[List[float]] = []
        for i in range(num_frames):
            cam_to_world = np.linalg.inv(extrinsics[i])
            if align_T is not None:
                cam_to_world = align_T @ cam_to_world
            cam_translations.append(cam_to_world[:3, 3].astype(np.float32).tolist())
            cam_rotations.append(_matrix_to_quat(cam_to_world).tolist())

        time_acc = builder.add_array(times, "SCALAR", 5126)
        trans_acc = builder.add_array(np.asarray(cam_translations, dtype=np.float32), "VEC3", 5126)
        rot_acc = builder.add_array(np.asarray(cam_rotations, dtype=np.float32), "VEC4", 5126)

        trans_sampler = AnimationSampler(input=time_acc, output=trans_acc, interpolation="LINEAR")
        rot_sampler = AnimationSampler(input=time_acc, output=rot_acc, interpolation="LINEAR")
        trans_sampler_index = len(animation_samplers)
        animation_samplers.append(trans_sampler)
        rot_sampler_index = len(animation_samplers)
        animation_samplers.append(rot_sampler)

        animation_channels.append(
            AnimationChannel(
                sampler=trans_sampler_index,
                target=AnimationChannelTarget(node=cam_node_index, path="translation"),
            )
        )
        animation_channels.append(
            AnimationChannel(
                sampler=rot_sampler_index,
                target=AnimationChannelTarget(node=cam_node_index, path="rotation"),
            )
        )

    # Finalize glTF
    if args.add_plane and np.isfinite(bbox_min).all():
        center = (bbox_min + bbox_max) * 0.5
        extent = bbox_max - bbox_min
        max_extent = float(np.max(extent))
        half = args.plane_scale * max_extent * 0.5
        z0 = 0.0
        if args.plane_z == "minz":
            z0 = float(bbox_min[2])
        elif args.plane_z == "static_minz":
            if np.isfinite(bbox_min_static).all():
                z0 = float(bbox_min_static[2])
            else:
                z0 = float(bbox_min[2])
        plane_verts = np.array(
            [
                [center[0] + half, center[1] + half, z0],
                [center[0] - half, center[1] + half, z0],
                [center[0] - half, center[1] - half, z0],
                [center[0] + half, center[1] - half, z0],
            ],
            dtype=np.float32,
        )
        plane_faces = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        plane_colors = np.tile(np.array([200, 200, 200, 255], dtype=np.uint8), (4, 1))

        plane_pos_acc = builder.add_array(plane_verts, "VEC3", 5126)
        # Flat plane normals in +Z of aligned OpenCV coordinates
        plane_normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
        plane_nrm_acc = builder.add_array(plane_normals, "VEC3", 5126)
        plane_idx_acc = builder.add_array(plane_faces, "SCALAR", 5125)
        plane_col_acc = builder.add_array(plane_colors, "VEC4", 5121, normalized=True)

        plane_attrs = {"POSITION": plane_pos_acc, "NORMAL": plane_nrm_acc, "COLOR_0": plane_col_acc}
        plane_primitive = Primitive(attributes=plane_attrs, indices=plane_idx_acc, material=0)
        plane_mesh = Mesh(primitives=[plane_primitive], name="table_plane")
        plane_mesh_index = len(meshes)
        meshes.append(plane_mesh)
        plane_node = Node(name="table_plane", mesh=plane_mesh_index)
        plane_node_index = len(nodes)
        nodes.append(plane_node)
        root.children = (root.children or []) + [plane_node_index]

    gltf.meshes = meshes
    gltf.nodes = nodes
    gltf.scenes = [Scene(nodes=[root_index])]
    gltf.scene = 0

    if animation_channels:
        gltf.animations = [Animation(samplers=animation_samplers, channels=animation_channels)]

    gltf.bufferViews = builder.bufferViews
    gltf.accessors = builder.accessors
    gltf.buffers = [Buffer(byteLength=len(builder.buffer))]
    gltf.set_binary_blob(bytes(builder.buffer))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(output_path)
    print(f"[OK] Wrote: {output_path}")


if __name__ == "__main__":
    main()
