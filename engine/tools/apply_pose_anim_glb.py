#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from pygltflib import (
    Accessor,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Buffer,
    BufferView,
    GLTF2,
    Node,
)

# -----------------------------------------------------------------------------
# 核心修复 1: 强力数据清洗函数
# -----------------------------------------------------------------------------
def sanitize_float_array(arr: np.ndarray) -> np.ndarray:
    """
    将数组中的 NaN, Inf, -Inf 全部替换为 0.0。
    这是防止 Blender 导入失败的第一道防线。
    """
    if not np.all(np.isfinite(arr)):
        print(f"[Warning] Found NaN/Inf in animation data. Cleaning...")
        # 使用 nan_to_num 将非法值替换为 0
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply pose animation to a GLB.")
    parser.add_argument("--input-glb", type=Path, required=True)
    parser.add_argument("--poses-world", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--alignment", type=Path, default=None)
    parser.add_argument(
        "--coord",
        type=str,
        default="blender_noflip",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help="坐标系转换：gltf/opengl/blender(带flip_x)/blender_noflip(不翻转)/blender_zup/raw",
    )
    parser.add_argument(
        "--merge-animations",
        action="store_true",
        help="将已有动画(形变)与位姿动画合并为一个动画，避免只播放其中一个",
    )
    parser.add_argument(
        "--mesh-align",
        type=str,
        default="none",
        choices=("none", "procrustes", "procrustes_reflect"),
        help="对动画网格做局部坐标对齐（anim->ref），用于修正形变物体侧躺问题",
    )
    parser.add_argument(
        "--mesh-align-ref",
        type=Path,
        default=None,
        help="对齐参考网格（scaled_ref_mesh.obj），与 Motion324 动画的基准帧对齐",
    )
    parser.add_argument(
        "--mesh-align-target",
        type=Path,
        default=None,
        help="对齐目标网格（如 mesh_frames/frame_000040.obj），优先于 input-glb",
    )
    parser.add_argument(
        "--mesh-align-samples",
        type=int,
        default=4000,
        help="对齐时采样点数",
    )
    parser.add_argument("--mesh-rot-x", type=float, default=0.0, help="额外网格旋转（度，绕X）")
    parser.add_argument("--mesh-rot-y", type=float, default=0.0, help="额外网格旋转（度，绕Y）")
    parser.add_argument("--mesh-rot-z", type=float, default=0.0, help="额外网格旋转（度，绕Z）")
    parser.add_argument(
        "--strip-anim-trs",
        action="store_true",
        help="移除输入动画中的平移/旋转/缩放通道，仅保留形变权重",
    )
    parser.add_argument(
        "--strip-anim-tr",
        action="store_true",
        help="移除输入动画中的平移/旋转通道，保留缩放与形变权重",
    )
    parser.add_argument(
        "--mesh-offset-ref",
        type=Path,
        default=None,
        help="用参考网格修正动画网格局部平移（仅沿 Z 方向对齐底部）",
    )
    parser.add_argument(
        "--mesh-offset-eps",
        type=float,
        default=0.0,
        help="局部平移时额外抬升量（>0 会略微悬空）",
    )
    parser.add_argument(
        "--project-plane",
        action="store_true",
        help="逐帧将形变物体投影到对齐平面（z=0），用于让物体落在桌面上",
    )
    parser.add_argument(
        "--project-plane-eps",
        type=float,
        default=0.0,
        help="投影到平面时的抬升量（>0 会略微悬空）",
    )
    parser.add_argument(
        "--project-bottom-percent",
        type=float,
        default=0.03,
        help="投影时使用底部百分位（避免异常点抬高物体）",
    )
    parser.add_argument(
        "--project-use-ref",
        action="store_true",
        help="使用参考网格(scaled_ref_mesh)来估计接触高度，作为形变物体的代理",
    )
    parser.add_argument(
        "--project-samples",
        type=int,
        default=5000,
        help="投影时用于估计底部的最大采样点数",
    )
    return parser.parse_args()

def _matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """将旋转矩阵转换为四元数，增加鲁棒性保护"""
    r = m[:3, :3]
    trace = np.trace(r)
    
    # 使用 max(0, ...) 防止浮点误差导致的负数开根号
    if trace > 0.0:
        s = math.sqrt(max(0.0, trace + 1.0)) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    else:
        if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(max(0.0, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = math.sqrt(max(0.0, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
    
    quat = np.array([x, y, z, w], dtype=np.float32)
    norm = np.linalg.norm(quat)
    # 防止零向量归一化导致 NaN
    if norm < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return quat / norm

def _load_alignment(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None: return None
    if not path.exists(): raise FileNotFoundError(path)
    data = json.loads(path.read_text())
    return np.asarray(data.get("T"), dtype=np.float32)

def _load_poses(path: Path) -> Dict[int, np.ndarray]:
    data = json.loads(path.read_text())
    poses = {}
    for k, v in data.items():
        try: poses[int(k)] = np.asarray(v, dtype=np.float32)
        except: continue
    return poses

def _mesh_from_path(path: Path) -> trimesh.Trimesh:
    # Load as scene to preserve node transforms (GLB/GLTF often store transforms on nodes).
    mesh = trimesh.load(str(path), force="scene")
    if isinstance(mesh, trimesh.Scene):
        try:
            mesh = mesh.dump(concatenate=True)
        except Exception:
            geos = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
            mesh = trimesh.util.concatenate(geos)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    if mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.rezero()
        mesh.compute_vertex_normals()
    return mesh


def _dtype_from_component(comp: int):
    if comp == 5126:
        return np.float32
    if comp == 5123:
        return np.uint16
    if comp == 5121:
        return np.uint8
    raise ValueError(f"Unsupported componentType: {comp}")


def _components_for_type(t: str) -> int:
    return {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[t]


def _read_accessor(gltf: GLTF2, acc_idx: int) -> np.ndarray:
    acc = gltf.accessors[acc_idx]
    bv = gltf.bufferViews[acc.bufferView]
    blob = gltf.binary_blob()
    dtype = _dtype_from_component(acc.componentType)
    comps = _components_for_type(acc.type)
    count = acc.count
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = bv.byteStride or (np.dtype(dtype).itemsize * comps)
    data = np.zeros((count, comps), dtype=dtype)
    for i in range(count):
        start = offset + i * stride
        data[i] = np.frombuffer(blob, dtype=dtype, count=comps, offset=start)
    return data


def _first_primitive_with_positions(gltf: GLTF2):
    for mesh in gltf.meshes or []:
        for prim in mesh.primitives or []:
            if prim.attributes and prim.attributes.POSITION is not None:
                return prim
    return None


def _compute_mesh_offset_z(
    anim_glb: Path,
    ref_mesh: Path,
    mesh_local_T: np.ndarray,
    max_samples: int,
) -> float:
    """Compute local Z offset so anim bottom matches ref bottom after mesh_local_T."""
    # anim mesh points
    gltf = GLTF2().load(anim_glb)
    prim = _first_primitive_with_positions(gltf)
    if prim is None:
        raise RuntimeError("No mesh primitive found for mesh-offset")
    base = _read_accessor(gltf, prim.attributes.POSITION).astype(np.float32)
    if base.ndim != 2 or base.shape[1] != 3:
        raise RuntimeError("Invalid POSITION accessor shape")
    if base.shape[0] > max_samples:
        rng = np.random.default_rng(0)
        idx = rng.choice(base.shape[0], size=max_samples, replace=False)
        base = base[idx]

    # ref mesh points
    ref = _mesh_from_path(ref_mesh)
    ref_pts = np.asarray(ref.vertices, dtype=np.float32)
    if ref_pts.shape[0] > max_samples:
        rng = np.random.default_rng(1)
        idx = rng.choice(ref_pts.shape[0], size=max_samples, replace=False)
        ref_pts = ref_pts[idx]

    Rm = mesh_local_T[:3, :3]
    tm = mesh_local_T[:3, 3]
    base_aligned = (Rm @ base.T).T + tm
    ref_aligned = (Rm @ ref_pts.T).T + tm

    anim_min_z = float(np.min(base_aligned[:, 2]))
    ref_min_z = float(np.min(ref_aligned[:, 2]))
    return (ref_min_z - anim_min_z)


def _load_weight_animation(gltf: GLTF2, num_targets: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (times, weights[K, M]) if weights animation exists."""
    for anim in gltf.animations or []:
        if not anim.channels or not anim.samplers:
            continue
        for ch in anim.channels:
            if ch.target and ch.target.path == "weights":
                sampler = anim.samplers[ch.sampler]
                t = _read_accessor(gltf, sampler.input).reshape(-1)
                w = _read_accessor(gltf, sampler.output).reshape(-1)
                if num_targets <= 0 or w.size < num_targets:
                    continue
                k = w.size // num_targets
                w = w[: k * num_targets].reshape(k, num_targets)
                return t.astype(np.float32), w.astype(np.float32)
    return None, None


def _sample_weights(times_key: np.ndarray, weights_key: np.ndarray, times_query: np.ndarray) -> np.ndarray:
    """Linear interpolation of weights per target."""
    if times_key.size == 1:
        return np.repeat(weights_key[:1], repeats=len(times_query), axis=0)
    out = np.zeros((len(times_query), weights_key.shape[1]), dtype=np.float32)
    for j in range(weights_key.shape[1]):
        out[:, j] = np.interp(times_query, times_key, weights_key[:, j]).astype(np.float32)
    return out


def _compute_mesh_align(anim_mesh: Path, ref_mesh: Path, samples: int, reflection: bool = False) -> np.ndarray:
    """Compute rigid transform anim->ref using Procrustes (no scale)."""
    anim_mesh = _mesh_from_path(anim_mesh)
    ref = _mesh_from_path(ref_mesh)
    n = int(max(1000, min(samples, 20000)))
    anim_pts = anim_mesh.sample(n)
    ref_pts = ref.sample(n)
    T, _, cost = trimesh.registration.procrustes(anim_pts, ref_pts, reflection=reflection, scale=False)
    det = np.linalg.det(T[:3, :3])
    mode = "reflect" if reflection else "rigid"
    print(f"[MeshAlign] Procrustes ({mode}) cost={cost:.6f}, det={det:.6f}")
    return T.astype(np.float32)


def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Build rotation matrix from degrees (XYZ order)."""
    rx, ry, rz = np.deg2rad([rx, ry, rz])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _strip_trs_animations(gltf: GLTF2, keep_scale: bool) -> None:
    """Remove translation/rotation (and optionally scale), keep weights."""
    if not gltf.animations:
        return
    new_anims: List[Animation] = []
    for anim in gltf.animations:
        if not anim.channels or not anim.samplers:
            continue
        keep_channels = []
        keep_sampler_indices = []
        for ch in anim.channels:
            if ch.target and ch.target.path in ("weights", "scale"):
                if ch.target.path == "scale" and not keep_scale:
                    continue
                keep_channels.append(deepcopy(ch))
                keep_sampler_indices.append(ch.sampler)
        if not keep_channels:
            continue
        # unique samplers
        unique = []
        for idx in keep_sampler_indices:
            if idx not in unique:
                unique.append(idx)
        new_samplers = [anim.samplers[i] for i in unique]
        remap = {old: new for new, old in enumerate(unique)}
        for ch in keep_channels:
            ch.sampler = remap[ch.sampler]
        new_anims.append(Animation(samplers=new_samplers, channels=keep_channels))
    gltf.animations = new_anims

class BufferAppender:
    def __init__(self, gltf: GLTF2) -> None:
        self.gltf = gltf
        if not gltf.buffers:
            gltf.buffers = [Buffer(byteLength=0)]
        
        # 强制读取当前的二进制数据
        current_blob = gltf.binary_blob()
        self.buffer = bytearray(current_blob if current_blob is not None else b"")
        
        if gltf.bufferViews is None: gltf.bufferViews = []
        if gltf.accessors is None: gltf.accessors = []

    def _align(self, alignment: int = 4) -> None:
        padding = (-len(self.buffer)) % alignment
        if padding:
            self.buffer.extend(b"\x00" * padding)

    def add_array(self, arr: np.ndarray, accessor_type: str, component_type: int, normalized: bool = False) -> int:
        # 1. 清洗数据
        arr = sanitize_float_array(np.asarray(arr))
        
        # 2. 对齐并写入二进制
        self._align(4)
        byte_offset = len(self.buffer)
        data = arr.tobytes()
        self.buffer.extend(data)

        # 3. 创建 BufferView
        bv = BufferView(
            buffer=0,
            byteOffset=byte_offset,
            byteLength=len(data),
            # 对于紧密排列的 float 数据，byteStride 通常不需要，加上反而可能导致 Blender 警告
            # byteStride=None 
        )
        bv_index = len(self.gltf.bufferViews)
        self.gltf.bufferViews.append(bv)

        # ---------------------------------------------------------------------
        # 核心修复 2: 彻底移除 min/max
        # Blender 报错的根源通常是这里写入了 NaN，或者写入了非列表格式。
        # 对于 Animation 来说，min/max 是可选的。我们直接设为 None，避开检查。
        # ---------------------------------------------------------------------
        min_val = None
        max_val = None

        acc = Accessor(
            bufferView=bv_index,
            byteOffset=0,
            componentType=component_type,
            count=len(arr),
            type=accessor_type,
            min=min_val, # 设置为 None
            max=max_val, # 设置为 None
            normalized=normalized,
        )
        acc_index = len(self.gltf.accessors)
        self.gltf.accessors.append(acc)
        return acc_index

    def finalize(self) -> None:
        # 确保整个文件结尾也是对齐的（虽然 GLB 规范只要求 Chunk 对齐，但保持对齐更安全）
        self._align(4)
        self.gltf.buffers[0].byteLength = len(self.buffer)
        self.gltf.set_binary_blob(bytes(self.buffer))


def main() -> None:
    args = parse_args()
    if not args.input_glb.exists():
        print(f"Error: Input file {args.input_glb} does not exist.")
        return

    gltf = GLTF2().load(args.input_glb)

    # 可选：移除输入动画中的 TRS（只保留形变权重）
    if args.strip_anim_tr or args.strip_anim_trs:
        _strip_trs_animations(gltf, keep_scale=bool(args.strip_anim_tr and not args.strip_anim_trs))

    if args.summary and args.summary.exists():
        summary = json.loads(args.summary.read_text())
        args.fps = float(summary.get("fps", args.fps))

    align_T = _load_alignment(args.alignment)
    
    # 坐标系转换矩阵构建（与 export_scene_glb_anim 保持一致）
    if args.coord == "raw":
        cv_to_gltf = np.eye(4, dtype=np.float32)
    elif args.coord == "opengl":
        cv_to_gltf = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    elif args.coord == "blender":
        # 旧版: 带 flip_x（可能导致左右反）
        rot_x_neg_90 = np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]], dtype=np.float32)
        flip_x = np.diag([-1, 1, 1, 1]).astype(np.float32)
        cv_to_gltf = flip_x @ (rot_x_neg_90 @ np.diag([1, -1, 1, 1]).astype(np.float32))
    elif args.coord == "blender_noflip":
        # 推荐: 不翻转 X，避免左右镜像
        rot_x_neg_90 = np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]], dtype=np.float32)
        cv_to_gltf = rot_x_neg_90 @ np.diag([1, -1, 1, 1]).astype(np.float32)
    elif args.coord == "blender_zup":
        # 非标准 glTF：保持 Z-up 便于 Blender 对齐
        cv_to_gltf = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    else:
        cv_to_gltf = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)

    poses = _load_poses(args.poses_world)
    if not poses:
        raise RuntimeError("No poses found")

    num_frames = max(poses.keys()) + 1
    times = np.arange(num_frames, dtype=np.float32) / max(1e-6, args.fps)

    # --- 可选：动画网格局部对齐（修正形变物体侧躺） ---
    mesh_align_T: Optional[np.ndarray] = None
    if args.mesh_align != "none":
        if args.mesh_align_ref is None:
            raise RuntimeError("--mesh-align-ref is required when --mesh-align != none")
        if not args.mesh_align_ref.exists():
            raise FileNotFoundError(args.mesh_align_ref)
        align_src = args.mesh_align_target if args.mesh_align_target is not None else args.input_glb
        if not align_src.exists():
            raise FileNotFoundError(align_src)
        reflect = args.mesh_align == "procrustes_reflect"
        mesh_align_T = _compute_mesh_align(align_src, args.mesh_align_ref, args.mesh_align_samples, reflection=reflect)
    mesh_rot_T = None
    if abs(args.mesh_rot_x) > 1e-6 or abs(args.mesh_rot_y) > 1e-6 or abs(args.mesh_rot_z) > 1e-6:
        mesh_rot_T = _rot_xyz(args.mesh_rot_x, args.mesh_rot_y, args.mesh_rot_z)

    # mesh 局部变换（用于投影）
    mesh_local_T = np.eye(4, dtype=np.float32)
    if mesh_rot_T is not None:
        mesh_local_T = mesh_rot_T @ mesh_local_T
    if mesh_align_T is not None:
        mesh_local_T = mesh_align_T @ mesh_local_T

    # --- 可选：动画网格局部平移修正（对齐参考网格底部） ---
    mesh_offset_T = None
    if args.mesh_offset_ref is not None:
        if not args.mesh_offset_ref.exists():
            raise FileNotFoundError(args.mesh_offset_ref)
        dz = _compute_mesh_offset_z(args.input_glb, args.mesh_offset_ref, mesh_local_T, max_samples=5000)
        dz = float(dz + args.mesh_offset_eps)
        mesh_offset_T = np.eye(4, dtype=np.float32)
        mesh_offset_T[2, 3] = dz
        mesh_local_T = mesh_offset_T @ mesh_local_T

    # --- 可选：逐帧投影到对齐平面（z=0） ---
    proj_base = None
    proj_deltas = None
    proj_weights = None
    if args.project_plane:
        if align_T is None:
            raise RuntimeError("--project-plane requires --alignment")
        prim = _first_primitive_with_positions(gltf)
        if prim is None:
            raise RuntimeError("No mesh primitive found for projection")
        base_full = _read_accessor(gltf, prim.attributes.POSITION).astype(np.float32)
        if base_full.ndim != 2 or base_full.shape[1] != 3:
            raise RuntimeError("Invalid POSITION accessor shape")
        max_samples = max(100, int(args.project_samples))
        if base_full.shape[0] > max_samples:
            rng = np.random.default_rng(0)
            idx = rng.choice(base_full.shape[0], size=max_samples, replace=False)
            proj_base = base_full[idx]
        else:
            idx = None
            proj_base = base_full
        if prim.targets:
            deltas = []
            for target in prim.targets:
                if "POSITION" in target:
                    dpos = _read_accessor(gltf, target["POSITION"]).astype(np.float32)
                    if idx is not None:
                        dpos = dpos[idx]
                    deltas.append(dpos)
            if deltas:
                proj_deltas = np.stack(deltas, axis=0)  # (M, S, 3)
                t_key, w_key = _load_weight_animation(gltf, proj_deltas.shape[0])
                if t_key is not None and w_key is not None:
                    proj_weights = _sample_weights(t_key, w_key, times)
                else:
                    proj_weights = np.zeros((len(times), proj_deltas.shape[0]), dtype=np.float32)

    translations = []
    rotations = []
    w_T_o0 = None

    for f in range(num_frames):
        pose = poses.get(f)
        if pose is None:
            # 简单的补帧策略：复用最后一帧
            if len(poses) > 0:
                pose = poses[max(poses.keys())]
            else:
                pose = np.eye(4)
        
        # 确保数据是 clean 的 float32
        w_T_o = sanitize_float_array(pose.astype(np.float32))
        
        if align_T is not None:
            w_T_o = align_T @ w_T_o
        if f == 0:
            w_T_o0 = w_T_o.copy()
        
        t = w_T_o[:3, 3]
        q = _matrix_to_quat(w_T_o)

        # 逐帧投影：将底部点移动到 z=0 平面
        if args.project_plane and proj_base is not None:
            if args.project_use_ref and args.mesh_offset_ref is not None and args.mesh_offset_ref.exists():
                ref_mesh = _mesh_from_path(args.mesh_offset_ref)
                v_local = np.asarray(ref_mesh.vertices, dtype=np.float32)
                if v_local.shape[0] > args.project_samples:
                    rng = np.random.default_rng(0)
                    idx = rng.choice(v_local.shape[0], size=args.project_samples, replace=False)
                    v_local = v_local[idx]
            else:
                if proj_deltas is not None and proj_weights is not None:
                    w = proj_weights[min(f, proj_weights.shape[0] - 1)]
                    v_local = proj_base + np.tensordot(w, proj_deltas, axes=(0, 0))
                else:
                    v_local = proj_base
            # 应用 mesh_local_T，再应用当前帧位姿
            Rm = mesh_local_T[:3, :3]
            tm = mesh_local_T[:3, 3]
            v_local = (Rm @ v_local.T).T + tm
            Rw = w_T_o[:3, :3]
            tw = w_T_o[:3, 3]
            v_world = (Rw @ v_local.T).T + tw
            z_vals = v_world[:, 2]
            if z_vals.size == 0:
                min_z = 0.0
            else:
                k = max(1, int(len(z_vals) * max(1e-6, min(args.project_bottom_percent, 0.5))))
                min_z = float(np.partition(z_vals, k - 1)[k - 1])
            delta = -(min_z - float(args.project_plane_eps))
            # 如果仍然“浮空”，再向下补偿到接触（避免浮在平面上）
            min_after = float(np.min(z_vals)) + delta
            if min_after > 0.0:
                delta -= min_after
            t = t + np.array([0.0, 0.0, delta], dtype=np.float32)

        translations.append(t.tolist())
        rotations.append(q.tolist())

    # --- 额外校正：以 glTF Y 轴为参考，确保不会“浮空” ---
    if args.project_plane and proj_base is not None and w_T_o0 is not None:
        if proj_deltas is not None and proj_weights is not None:
            w0 = proj_weights[0]
            v_local = proj_base + np.tensordot(w0, proj_deltas, axes=(0, 0))
        else:
            v_local = proj_base
        Rm = mesh_local_T[:3, :3]
        tm = mesh_local_T[:3, 3]
        v_local = (Rm @ v_local.T).T + tm
        v_world = (w_T_o0[:3, :3] @ v_local.T).T + w_T_o0[:3, 3]
        v_gltf = (cv_to_gltf[:3, :3] @ v_world.T).T + cv_to_gltf[:3, 3]
        min_y = float(np.min(v_gltf[:, 1])) if v_gltf.size > 0 else 0.0
        if min_y > 0.0:
            inv_cv = np.linalg.inv(cv_to_gltf)
            delta_vec = inv_cv @ np.array([0.0, -min_y, 0.0, 0.0], dtype=np.float32)
            delta_xyz = delta_vec[:3]
            translations = [(np.asarray(t) + delta_xyz).tolist() for t in translations]

    # --- 场景图节点构建 ---
    if gltf.nodes is None: gltf.nodes = []
    
    # 安全获取旧场景节点
    old_scene_nodes = []
    if gltf.scene is not None and gltf.scenes:
        if gltf.scenes[gltf.scene].nodes:
            old_scene_nodes = list(gltf.scenes[gltf.scene].nodes)
    
    root_cv = Node(name="root_cv2gl", matrix=cv_to_gltf.T.flatten().tolist())
    root_cv_index = len(gltf.nodes)
    gltf.nodes.append(root_cv)

    pose_root = Node(name="pose_root")
    pose_root_index = len(gltf.nodes)
    gltf.nodes.append(pose_root)

    # 重新链接节点关系
    gltf.nodes[root_cv_index].children = [pose_root_index]
    if mesh_align_T is not None or mesh_rot_T is not None or mesh_offset_T is not None:
        # 按顺序：mesh_rot -> mesh_align -> pose_root
        parent_idx = pose_root_index
        if mesh_align_T is not None:
            mesh_align = Node(name="mesh_align", matrix=mesh_align_T.T.flatten().tolist())
            mesh_align_index = len(gltf.nodes)
            gltf.nodes.append(mesh_align)
            gltf.nodes[parent_idx].children = [mesh_align_index]
            parent_idx = mesh_align_index
        if mesh_rot_T is not None:
            mesh_rot = Node(name="mesh_rot", matrix=mesh_rot_T.T.flatten().tolist())
            mesh_rot_index = len(gltf.nodes)
            gltf.nodes.append(mesh_rot)
            gltf.nodes[parent_idx].children = [mesh_rot_index]
            parent_idx = mesh_rot_index
        if mesh_offset_T is not None:
            mesh_offset = Node(name="mesh_offset", matrix=mesh_offset_T.T.flatten().tolist())
            mesh_offset_index = len(gltf.nodes)
            gltf.nodes.append(mesh_offset)
            gltf.nodes[parent_idx].children = [mesh_offset_index]
            parent_idx = mesh_offset_index
        gltf.nodes[parent_idx].children = old_scene_nodes
    else:
        gltf.nodes[pose_root_index].children = old_scene_nodes

    if gltf.scene is not None and gltf.scenes:
        gltf.scenes[gltf.scene].nodes = [root_cv_index]

    # --- 动画写入 ---
    builder = BufferAppender(gltf)
    
    # 注意 componentType 5126 = FLOAT
    time_acc = builder.add_array(times, "SCALAR", 5126)
    trans_acc = builder.add_array(np.asarray(translations, dtype=np.float32), "VEC3", 5126)
    rot_acc = builder.add_array(np.asarray(rotations, dtype=np.float32), "VEC4", 5126)

    sampler_t = AnimationSampler(input=time_acc, output=trans_acc, interpolation="LINEAR")
    sampler_r = AnimationSampler(input=time_acc, output=rot_acc, interpolation="LINEAR")

    channel_t = AnimationChannel(sampler=0, target=AnimationChannelTarget(node=pose_root_index, path="translation"))
    channel_r = AnimationChannel(sampler=1, target=AnimationChannelTarget(node=pose_root_index, path="rotation"))

    anim = Animation(samplers=[sampler_t, sampler_r], channels=[channel_t, channel_r])

    if gltf.animations is None:
        gltf.animations = []

    if args.merge_animations and len(gltf.animations) > 0:
        # 将已有动画(形变)与位姿动画合并到一个 Animation 中
        merged_samplers = []
        merged_channels = []
        for a in gltf.animations:
            base = len(merged_samplers)
            if a.samplers:
                merged_samplers.extend(a.samplers)
            if a.channels:
                for ch in a.channels:
                    ch_new = deepcopy(ch)
                    ch_new.sampler = ch_new.sampler + base
                    merged_channels.append(ch_new)

        # 追加位姿动画的 sampler/channel
        base = len(merged_samplers)
        merged_samplers.append(sampler_t)
        merged_samplers.append(sampler_r)
        channel_t.sampler = base + 0
        channel_r.sampler = base + 1
        merged_channels.append(channel_t)
        merged_channels.append(channel_r)

        gltf.animations = [Animation(samplers=merged_samplers, channels=merged_channels)]
    else:
        gltf.animations.append(anim)

    builder.finalize()
    
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gltf.save(args.output)
    print(f"[OK] Wrote: {args.output}")

if __name__ == "__main__":
    main()
