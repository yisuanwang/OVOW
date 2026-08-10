#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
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

# --- 1. 增加 NaN/Inf 清洗工具 ---
def sanitize_float_array(arr: np.ndarray) -> np.ndarray:
    """将数组中的 NaN 和 Inf 替换为 0，防止 Blender 崩溃"""
    if not np.all(np.isfinite(arr)):
        print(f"[Warning] Detected NaN/Inf in animation data. Replacing with 0.0 to prevent GLB corruption.")
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply pose animation to a GLB.")
    parser.add_argument("--input-glb", type=Path, required=True)
    parser.add_argument("--poses-world", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--alignment", type=Path, default=None)
    parser.add_argument("--coord", type=str, default="blender")
    return parser.parse_args()

def _matrix_to_quat(m: np.ndarray) -> np.ndarray:
    r = m[:3, :3]
    trace = np.trace(r)
    # 保护：防止 sqrt 负数
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    else:
        if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            val = 1.0 + r[0, 0] - r[1, 1] - r[2, 2]
            s = math.sqrt(max(0.0, val)) * 2.0 # 保护
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            val = 1.0 + r[1, 1] - r[0, 0] - r[2, 2]
            s = math.sqrt(max(0.0, val)) * 2.0 # 保护
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            val = 1.0 + r[2, 2] - r[0, 0] - r[1, 1]
            s = math.sqrt(max(0.0, val)) * 2.0 # 保护
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
    
    quat = np.array([x, y, z, w], dtype=np.float32)
    # 保护：防止除以 0
    norm = np.linalg.norm(quat)
    if norm < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32) # 返回默认单位四元数
    return quat / norm

# ... (省略 _load_alignment, _coord_matrix, _load_poses，保持原样即可) ...
# 为了代码完整性，请确保保留原有的辅助函数

def _load_alignment(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None: return None
    if not path.exists(): raise FileNotFoundError(path)
    data = json.loads(path.read_text())
    return np.asarray(data.get("T"), dtype=np.float32)

def _coord_matrix(coord: str) -> np.ndarray:
    if coord == "raw": return np.eye(4, dtype=np.float32)
    if coord == "opengl": return np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    # ... (其他 case 保持原样)
    return np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)

def _load_poses(path: Path) -> Dict[int, np.ndarray]:
    data = json.loads(path.read_text())
    poses = {}
    for k, v in data.items():
        try: poses[int(k)] = np.asarray(v, dtype=np.float32)
        except: continue
    return poses

class BufferAppender:
    def __init__(self, gltf: GLTF2) -> None:
        self.gltf = gltf
        if not gltf.buffers:
            gltf.buffers = [Buffer(byteLength=0)]
        
        # 强制获取现有的二进制数据，如果为 None 则初始化为空
        current_blob = gltf.binary_blob()
        self.buffer = bytearray(current_blob if current_blob is not None else b"")
        
        if gltf.bufferViews is None: gltf.bufferViews = []
        if gltf.accessors is None: gltf.accessors = []

    def _align(self, alignment: int = 4) -> None:
        padding = (-len(self.buffer)) % alignment
        if padding:
            self.buffer.extend(b"\x00" * padding)

    def add_array(self, arr: np.ndarray, accessor_type: str, component_type: int, normalized: bool = False) -> int:
        # --- 修复 1: 强制清洗数据 ---
        arr = sanitize_float_array(np.asarray(arr))
        
        self._align(4)
        byte_offset = len(self.buffer)
        data = arr.tobytes()
        self.buffer.extend(data)

        bv = BufferView(
            buffer=0,
            byteOffset=byte_offset,
            byteLength=len(data),
        )
        bv_index = len(self.gltf.bufferViews)
        self.gltf.bufferViews.append(bv)

        # --- 修复 2: 安全计算 Min/Max ---
        # 如果数组为空，min/max 设为 None，不要让它报错
        if arr.size > 0:
            min_val = arr.min(axis=0).tolist()
            max_val = arr.max(axis=0).tolist()
        else:
            min_val, max_val = None, None

        acc = Accessor(
            bufferView=bv_index,
            byteOffset=0,
            componentType=component_type,
            count=len(arr),
            type=accessor_type,
            min=min_val,
            max=max_val,
            normalized=normalized,
        )
        acc_index = len(self.gltf.accessors)
        self.gltf.accessors.append(acc)
        return acc_index

    def finalize(self) -> None:
        self.gltf.buffers[0].byteLength = len(self.buffer)
        self.gltf.set_binary_blob(bytes(self.buffer))


def main() -> None:
    args = parse_args()
    
    # 增加文件存在性检查
    if not args.input_glb.exists():
        print(f"Error: Input file {args.input_glb} does not exist.")
        return

    gltf = GLTF2().load(args.input_glb)

    # ... (FPS 读取保持原样) ...
    if args.summary and args.summary.exists():
        summary = json.loads(args.summary.read_text())
        args.fps = float(summary.get("fps", args.fps))

    align_T = _load_alignment(args.alignment)
    
    # 注意：这里需要把完整的 _coord_matrix 逻辑放进去，上面为了节省篇幅省略了
    # 建议直接 copy 你的原函数 _coord_matrix
    cv_to_gltf = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32) 
    if args.coord == "blender":
         # Blender 坐标系转换矩阵 (X, -Z, Y)
         rot_x_neg_90 = np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]], dtype=np.float32)
         flip_x = np.diag([-1, 1, 1, 1]).astype(np.float32)
         cv_to_gltf = flip_x @ (rot_x_neg_90 @ np.diag([1, -1, 1, 1]).astype(np.float32))

    poses = _load_poses(args.poses_world)
    if not poses:
        raise RuntimeError("No poses found")

    num_frames = max(poses.keys()) + 1
    times = np.arange(num_frames, dtype=np.float32) / max(1e-6, args.fps)

    translations = []
    rotations = []

    for f in range(num_frames):
        pose = poses.get(f)
        if pose is None:
            pose = poses[max(poses.keys())]
        
        # 确保 Pose 也是合法的 float32
        w_T_o = sanitize_float_array(pose.astype(np.float32))
        
        if align_T is not None:
            w_T_o = align_T @ w_T_o
        
        t = w_T_o[:3, 3]
        q = _matrix_to_quat(w_T_o)
        
        translations.append(t.tolist())
        rotations.append(q.tolist())

    # ... (Node 构建保持原样) ...
    if gltf.nodes is None: gltf.nodes = []
    old_scene_nodes = list(gltf.scenes[gltf.scene].nodes or [])

    root_cv = Node(name="root_cv2gl", matrix=cv_to_gltf.T.flatten().tolist())
    root_cv_index = len(gltf.nodes)
    gltf.nodes.append(root_cv)

    pose_root = Node(name="pose_root")
    pose_root_index = len(gltf.nodes)
    gltf.nodes.append(pose_root)

    gltf.nodes[root_cv_index].children = [pose_root_index]
    gltf.nodes[pose_root_index].children = old_scene_nodes
    gltf.scenes[gltf.scene].nodes = [root_cv_index]

    # ... (Animation 构建保持原样) ...
    builder = BufferAppender(gltf)
    time_acc = builder.add_array(times, "SCALAR", 5126)
    trans_acc = builder.add_array(np.asarray(translations, dtype=np.float32), "VEC3", 5126)
    rot_acc = builder.add_array(np.asarray(rotations, dtype=np.float32), "VEC4", 5126)

    sampler_t = AnimationSampler(input=time_acc, output=trans_acc, interpolation="LINEAR")
    sampler_r = AnimationSampler(input=time_acc, output=rot_acc, interpolation="LINEAR")

    channel_t = AnimationChannel(sampler=0, target=AnimationChannelTarget(node=pose_root_index, path="translation"))
    channel_r = AnimationChannel(sampler=1, target=AnimationChannelTarget(node=pose_root_index, path="rotation"))

    anim = Animation(samplers=[sampler_t, sampler_r], channels=[channel_t, channel_r])

    if gltf.animations is None: gltf.animations = []
    gltf.animations.append(anim)

    builder.finalize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gltf.save(args.output)
    print(f"[OK] Wrote: {args.output}")

if __name__ == "__main__":
    main()