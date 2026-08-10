#!/usr/bin/env python3
"""
批量运行 OnePoseviaGen 主流程的离线脚本（RAP 版本）。

设计要点：
1. 仅在启动时加载一次配置与模型（直接复用 app.py 中已初始化的全局模型）。
2. 用户只需通过 --scenes 传入要处理的场景范围（如 "1-3,5"），其余参数来自配置文件。
3. 场景输入目录结构（示例 scene_01）：
      scene_01/
        scene.json            # 场景元数据，见下
        image.png             # 单张 RGB 图（与 scene.json 中路径一致）
        masks/
          mug.png
          dog.png
   scene.json 格式：
      {
        "image": "image.png",
        "objects": [
          {"name": "mug", "mask": "masks/mug.png", "is_occluded": false, "seed": 123},
          {"name": "dog", "mask": "masks/dog.png", "is_occluded": true}
        ]
      }

4. 脚本使用 tools/image_to_looped_video.py 将单图按配置生成短视频，再由 pipeline_core 构建会话目录和缓存。
5. 位姿估计阶段不再使用 FoundationPose，而是：
   - 使用 DA3 / tracker 输出的深度与 mask 构建物体点云；
   - 用 RAP 进行多视角点云配准；
   - 由 RAP 输出的变换还原每帧物体位姿。
6. 所有可调参数（如 image_to_video、tracker、rap、生成超参）均在配置文件中定义。
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import os

import cv2
import numpy as np
import trimesh
from PIL import Image

from tools import image_to_looped_video
from tools import export_combined_pointcloud as combined_tools

from pipeline_core import (
    VIDEO_FPS,
    SessionState,
    convert_video_to_mp4,
    generate_3d,
    generate_3d_viaT2,
    generate_final_mask,
    get_seed,
    mask_image,
    prepare_session_from_video,
    recover_true_scale,
    estimate_depth_intrinsic,
)
from oneposeviagen.scripts.render_normals import render_high_model_to_normal_video  # type: ignore


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class ImageToVideoConfig:
    seconds: float = 7.0
    fps: float = 1.0
    min_side: int = 512
    codec: str = "libx264"


@dataclass
class TrackerConfig:
    sample_stride: int = 3
    grid_size: int = 50
    vo_points: int = 756
    processing_mode: str = "da3"
    da3_model_path: str = "depth-anything/DA3NESTED-GIANT-LARGE"
    da3_process_res: int = 518
    da3_use_ray_pose: bool = False
    da3_debug_depth: bool = False
    single_frame_mode: bool = False
    export_raw_scene_cloud: bool = False


@dataclass
class GenerationConfig:
    ss_guidance: float = 7.5
    ss_steps: int = 12
    slat_guidance: float = 3.0
    slat_steps: int = 12
    default_seed: int = 0
    randomize_seed: bool = True
    depth_scene_step: int = 4
    scene_frame: int = -1
    export_scene_point_cloud: bool = True
    object_mesh_samples: int = 15000

    # 3D 生成后端选择：默认 TRELLIS.2（generate_3d_viaT2），可切换为 legacy(generate_3d)
    model_type: str = "trellis2"

    # --- TRELLIS.2 ---
    trellis2_ckpt_path: str = "checkpoints/OnePoseViaGen/TRELLIS.2-4B"
    trellis2_pipeline_type: str = "1024"
    trellis2_preview_resolution: int = 1024
    trellis2_preview_frames: int = 120
    trellis2_preview_mode: str = "shaded"  # shaded | pbr_grid | off
    trellis2_envmap_path: str = ""  # 为空则使用 pipeline_core 内置默认 forest.exr
    trellis2_simplify_target: int = 1000000
    trellis2_preprocess_image: bool = True
    trellis2_max_num_tokens: int = 49152


@dataclass
class ScaleConfig:
    """
    控制 mesh 尺度恢复方式。

    - legacy：完全沿用 pipeline_core.recover_true_scale()（默认，不影响旧流程）
    """

    mode: str = "legacy"
    anchor_frame: int = 0

    # --- Orientation (DINO) ---
    dino_topk: int = 0  # 0 => 全候选（更贴近 Orientation）
    dino_batch_size: int = 16
    dino_model_name: str = "dinov2_vitl14_reg"
    crop_ratio: float = 1.8
    render_size: int = 160
    est_refine_iter: int = 5

    # DINO hub repo 根目录（应包含 pose_selection/facebookresearch_dinov2_main/hubconf.py）
    # 为空时使用 OnePoseviaGen/oneposeviagen/Orientation/ckpt
    dino_ckpt_root: str = ""

    # pose 阶段是否对输入 RGB/Depth 做 mask（None 表示：新模式默认 True，legacy 默认 False）
    pose_mask_inputs: Optional[bool] = None

    # 可微渲染 scale 精修（仅 match_lbgfs 使用）
    refine_scale_render: bool = False
    refine_iters: int = 30
    refine_lr: float = 1e-2
    refine_w_depth: float = 1.0
    refine_w_mask: float = 0.1
    refine_bounds_min: float = 1e-4
    refine_bounds_max: float = 100.0

    # match-lbgfs 超参
    match_min_correspondences: int = 30
    match_threshold: float = 0.01
    keypoint_threshold: float = 0.001
    max_keypoints: int = 1024
    match_num_samples: int = 8
    match_num_ups: int = 1
    match_radius_scale: float = 2.0


@dataclass
class RAPConfig:
    enable: bool = True
    rap_root: str = "../RAP"
    model: Optional[str] = "rap_12"
    flow_model_checkpoint: str = "weights/rap_model_12.ckpt"
    feature_extraction_checkpoint: str = "weights/mini_spinnet_t.pth"
    voxel_size: float = 0.25
    voxel_ratio: float = 0.05
    des_r: float = 5.0
    allocation_method: str = "voxel_adaptive"
    min_points_per_part: int = 200
    max_points_per_part: int = 20000
    remove_outliers: bool = True
    outlier_nb_neighbors: int = 20
    outlier_std_ratio: float = 2.5
    is_aligned_to_global_z: bool = False
    use_random_downsample: bool = False
    target_points_per_scan: Optional[int] = None
    inference_sampling_steps: int = 10
    n_generations: int = 1
    rigidity_forcing: bool = True
    generation: str = "generation_selected"
    keep_rap_temp: bool = False
    frame_stride: int = 1
    max_frames: int = -1
    point_stride: int = 2
    max_points_per_frame: int = 20000
    mesh_samples: int = 30000


@dataclass
class BatchConfig:
    input_root: Path
    scene_pattern: str = "scene_{:02d}"
    metadata_filename: str = "scene.json"
    keep_intermediate_video: bool = False
    image_to_video: ImageToVideoConfig = field(default_factory=ImageToVideoConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    scale: ScaleConfig = field(default_factory=ScaleConfig)
    rap: RAPConfig = field(default_factory=RAPConfig)


@dataclass
class SceneObject:
    name: str
    mask_path: Path
    is_occluded: bool = False
    seed: Optional[int] = None


@dataclass
class SceneDefinition:
    index: int
    scene_dir: Path
    image_path: Path
    objects: List[SceneObject]


@dataclass
class ObjectResult:
    name: str
    object_dir: Path
    scaled_mesh: Path
    high_mesh: Path
    pose_json: Path
    pose_video: Path


@dataclass
class SceneResult:
    index: int
    session_dir: Path
    point_cloud: Optional[Path]
    combined_cloud: Optional[Path]
    objects: List[ObjectResult]
    failed_objects: List[Tuple[str, str]]


def _cuda_synchronize_if_available() -> None:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        return


_FOUNDATIONPOSE_REGISTER_ORIG: Optional[Any] = None
_FOUNDATIONPOSE_TIMER_CONTEXT: Optional[Dict[str, Any]] = None


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        return


@contextmanager
def _foundationpose_timing_context(ctx: Dict[str, Any]):
    global _FOUNDATIONPOSE_TIMER_CONTEXT
    prev = _FOUNDATIONPOSE_TIMER_CONTEXT
    _FOUNDATIONPOSE_TIMER_CONTEXT = ctx
    try:
        yield
    finally:
        _FOUNDATIONPOSE_TIMER_CONTEXT = prev


def _install_foundationpose_register_timer() -> None:
    global _FOUNDATIONPOSE_REGISTER_ORIG
    if _FOUNDATIONPOSE_REGISTER_ORIG is not None:
        return
    try:
        from fpose.estimater import FoundationPose  # type: ignore
    except Exception as exc:
        print(f"⚠️ FoundationPose 计时器未启用（导入失败）：{exc}")
        return

    _FOUNDATIONPOSE_REGISTER_ORIG = FoundationPose.register

    def _timed_register(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        ctx = _FOUNDATIONPOSE_TIMER_CONTEXT
        if ctx is None:
            return _FOUNDATIONPOSE_REGISTER_ORIG(self, *args, **kwargs)

        log_path = ctx.get("log_path")
        if not log_path:
            return _FOUNDATIONPOSE_REGISTER_ORIG(self, *args, **kwargs)

        call_index = int(ctx.get("call_index", 0)) + 1
        ctx["call_index"] = call_index

        started_at = datetime.now().isoformat()
        t0 = time.perf_counter()
        error: Optional[str] = None
        try:
            return _FOUNDATIONPOSE_REGISTER_ORIG(self, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            raise
        finally:
            elapsed_sec = time.perf_counter() - t0
            finished_at = datetime.now().isoformat()

            record: Dict[str, Any] = {
                "tool": "FoundationPose",
                "method": "register",
                "stage": ctx.get("stage"),
                "object": ctx.get("object"),
                "scene_dir": ctx.get("scene_dir"),
                "session_dir": ctx.get("session_dir"),
                "started_at": started_at,
                "finished_at": finished_at,
                "elapsed_sec": float(elapsed_sec),
                "call_index": int(call_index),
                "success": error is None,
                "error": error,
                "iteration": kwargs.get("iteration"),
            }

            frame_id = call_index - 1
            rgb_list = ctx.get("frame_rgb_paths")
            depth_list = ctx.get("frame_depth_paths")
            mask_list = ctx.get("frame_mask_paths")
            if isinstance(rgb_list, list) and 0 <= frame_id < len(rgb_list):
                record["frame_id"] = int(frame_id)
                record["rgb_path"] = str(rgb_list[frame_id])
            if isinstance(depth_list, list) and 0 <= frame_id < len(depth_list):
                record["depth_path"] = str(depth_list[frame_id])
            if isinstance(mask_list, list) and 0 <= frame_id < len(mask_list):
                record["mask_path"] = str(mask_list[frame_id])

            _append_jsonl(Path(str(log_path)), record)

    FoundationPose.register = _timed_register  # type: ignore[assignment]


COLOR_PALETTE = np.array(
    [
        [255, 99, 71],
        [72, 209, 204],
        [255, 215, 0],
        [147, 112, 219],
        [60, 179, 113],
        [255, 140, 0],
        [70, 130, 180],
        [199, 21, 133],
    ],
    dtype=np.uint8,
)


# ---------------------------------------------------------------------------
# 配置与输入解析
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch runner for OnePoseviaGen scenes.")
    parser.add_argument("--config", type=Path, required=True, help="全局配置 JSON 路径")
    parser.add_argument(
        "--scenes",
        type=str,
        required=True,
        help='要处理的场景范围，如 "1-3,5,8-10"',
    )
    parser.add_argument(
        "--reuse-run-root",
        type=Path,
        help="复用已有 batch_run 目录，重跑指定物体（不会重新生成会话/深度）",
    )
    parser.add_argument(
        "--objects",
        type=str,
        help="仅处理指定物体名称（逗号分隔），如 \"mug,dog\"",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="覆盖 generation.default_seed（配合 --ignore-object-seed 使用）",
    )
    parser.add_argument(
        "--randomize-seed",
        action="store_true",
        help="强制 generation.randomize_seed=True",
    )
    parser.add_argument(
        "--no-randomize-seed",
        action="store_true",
        help="强制 generation.randomize_seed=False",
    )
    parser.add_argument(
        "--ignore-object-seed",
        action="store_true",
        help="忽略 scene.json 中每个 object 的 seed",
    )
    return parser.parse_args()


def parse_scene_spec(spec: str) -> List[int]:
    indices: List[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_str, end_str = chunk.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            if end < start:
                raise ValueError(f"场景区间 {chunk} 不合法")
            indices.extend(range(start, end + 1))
        else:
            indices.append(int(chunk))
    deduped = sorted(set(indices))
    if not deduped:
        raise ValueError("未解析到任何场景索引")
    return deduped


def parse_object_spec(spec: Optional[str]) -> Optional[set[str]]:
    if spec is None:
        return None
    names = [item.strip() for item in spec.split(",") if item.strip()]
    if not names:
        raise ValueError("未解析到任何物体名称")
    return set(names)


def load_video_name(session_dir: Path) -> str:
    meta_path = session_dir / "frame_meta.json"
    if meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            video_name = meta.get("video_name")
            if isinstance(video_name, str) and video_name:
                return video_name
        except Exception:
            pass
    mp4_files = sorted(session_dir.glob("*.mp4"))
    if mp4_files:
        return mp4_files[0].stem
    return session_dir.name


def pick_scene_cloud(session_dir: Path, gen_cfg: GenerationConfig) -> Optional[Path]:
    if gen_cfg.scene_frame >= 0:
        target = session_dir / f"scene_point_cloud_frame_{gen_cfg.scene_frame}.ply"
        if target.exists():
            return target
    else:
        target = session_dir / "scene_point_cloud_frame_all.ply"
        if target.exists():
            return target
    candidates = sorted(session_dir.glob("scene_point_cloud_frame_*.ply"))
    return candidates[0] if candidates else None


def load_batch_config(path: Path) -> BatchConfig:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "input_root" not in data:
        raise KeyError("配置文件缺少 input_root")

    image_cfg = ImageToVideoConfig(**data.get("image_to_video", {}))
    tracker_cfg = TrackerConfig(**data.get("tracker", {}))
    generation_cfg = GenerationConfig(**data.get("generation", {}))
    rap_cfg = RAPConfig(**data.get("rap", {}))
    scale_raw = data.get("scale", {})
    # 兼容旧字段命名
    def _rn(d, old, new):
        if old in d and new not in d:
            d[new] = d.pop(old)
    _rn(scale_raw, "min_correspondences", "match_min_correspondences")
    _rn(scale_raw, "num_samples", "match_num_samples")
    _rn(scale_raw, "num_ups", "match_num_ups")
    _rn(scale_raw, "radius_scale", "match_radius_scale")
    scale_cfg = ScaleConfig(**scale_raw)
    return BatchConfig(
        input_root=Path(data["input_root"]).resolve(),
        scene_pattern=data.get("scene_pattern", "scene_{:02d}"),
        metadata_filename=data.get("metadata_filename", "scene.json"),
        keep_intermediate_video=data.get("keep_intermediate_video", False),
        image_to_video=image_cfg,
        tracker=tracker_cfg,
        generation=generation_cfg,
        scale=scale_cfg,
        rap=rap_cfg,
    )


def format_scene_folder(cfg: BatchConfig, index: int) -> str:
    try:
        return cfg.scene_pattern.format(index)
    except Exception:
        return cfg.scene_pattern.format(index=index)


def format_scene_dir(cfg: BatchConfig, index: int) -> Path:
    folder_name = format_scene_folder(cfg, index)
    return cfg.input_root / folder_name


def load_scene_definition(cfg: BatchConfig, index: int) -> SceneDefinition:
    scene_dir = format_scene_dir(cfg, index)
    if not scene_dir.exists():
        raise FileNotFoundError(f"场景目录不存在: {scene_dir}")
    meta_path = scene_dir / cfg.metadata_filename
    if not meta_path.exists():
        raise FileNotFoundError(f"场景缺少元数据文件: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    image_rel = meta.get("image", "image.png")
    image_path = (scene_dir / image_rel).resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"场景图像不存在: {image_path}")

    objects_raw = meta.get("objects", [])
    if not objects_raw:
        raise ValueError(f"{scene_dir} 中 objects 列表为空")

    objects: List[SceneObject] = []
    for entry in objects_raw:
        name = entry.get("name")
        mask_rel = entry.get("mask")
        if not name or not mask_rel:
            raise ValueError(f"{scene_dir} 中 object 配置缺少 name/mask")
        mask_path = (scene_dir / mask_rel).resolve()
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask 文件不存在: {mask_path}")
        objects.append(
            SceneObject(
                name=name,
                mask_path=mask_path,
                is_occluded=bool(entry.get("is_occluded", False)),
                seed=entry.get("seed"),
            )
        )

    return SceneDefinition(index=index, scene_dir=scene_dir, image_path=image_path, objects=objects)


# ---------------------------------------------------------------------------
# 核心流程
# ---------------------------------------------------------------------------


def convert_image_to_video(image_path: Path, video_cfg: ImageToVideoConfig) -> Tuple[Path, Path]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="onepose_scene_"))
    video_path = tmp_dir / f"{image_path.stem}_loop.mp4"
    args = SimpleNamespace(
        image=image_path,
        output=video_path,
        fps=video_cfg.fps,
        seconds=video_cfg.seconds,
        min_side=video_cfg.min_side,
        codec=video_cfg.codec,
    )
    image_to_looped_video.run_ffmpeg(args)
    return video_path, tmp_dir


def prepare_union_and_object_masks(
    scene: SceneDefinition, session_dir: Path, video_name: str
) -> Dict[str, np.ndarray]:
    rgb0 = session_dir / "rgb" / "000000.jpg"
    frame = cv2.imread(str(rgb0))
    if frame is None:
        raise FileNotFoundError(f"无法读取参考帧: {rgb0}")
    h, w = frame.shape[:2]
    union_mask = np.zeros((h, w), dtype=np.uint8)
    object_masks: Dict[str, np.ndarray] = {}

    for obj in scene.objects:
        mask = cv2.imread(str(obj.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"无法读取 {obj.mask_path}")
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        binary = np.zeros_like(mask, dtype=np.uint8)
        binary[mask > 0] = 255
        object_masks[obj.name] = binary
        union_mask = np.maximum(union_mask, binary)

    union_path = session_dir / f"{video_name}.png"
    cv2.imwrite(str(union_path), union_mask)
    return object_masks


def list_ordered_frames(folder: Path, suffix: str) -> List[Path]:
    files = sorted(folder.glob(f"*.{suffix}"))
    if not files:
        raise FileNotFoundError(f"{folder} 中没有后缀为 {suffix} 的文件")
    return files


def write_mask_sequence(mask: np.ndarray, num_frames: int, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for idx in range(num_frames):
        path = out_dir / f"{idx:06d}.png"
        cv2.imwrite(str(path), mask)
        paths.append(path)
    return paths


def run_tracker_if_needed(state: SessionState, cfg: BatchConfig) -> None:
    depth_video = estimate_depth_intrinsic(
        state,
        cfg.tracker.grid_size,
        cfg.tracker.vo_points,
        cfg.tracker.sample_stride,
        cfg.tracker.processing_mode,
        tracker_cfg=cfg.tracker.__dict__,
    )
    if depth_video is None:
        raise RuntimeError("深度估计失败，未生成深度视频")


def load_session_sequences(session_dir: Path) -> Tuple[List[Path], List[Path], List[List[float]]]:
    rgb_paths = list_ordered_frames(session_dir / "rgb", "jpg")
    depth_paths = list_ordered_frames(session_dir / "depth", "png")
    intr_path = session_dir / "intrinsics.json"
    if not intr_path.exists():
        raise FileNotFoundError(f"缺少 intrinsics.json: {intr_path}")
    with intr_path.open("r", encoding="utf-8") as f:
        intr_dict = json.load(f)
    intrinsics: List[List[float]] = []
    for i in range(len(rgb_paths)):
        key = str(i)
        if key not in intr_dict:
            raise KeyError(f"intrinsics.json 缺少索引 {key}")
        intrinsics.append(intr_dict[key])
    return rgb_paths, depth_paths, intrinsics


def _slugify_name(name: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z_-]+", "_", name).strip("_")
    return slug[:48] or "rap_sample"


def _depth_mask_to_points(
    depth_path: Path,
    mask_path: Path,
    intrinsic: Sequence[float],
    stride: int = 2,
    max_points: int = 20000,
) -> np.ndarray:
    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(depth_path)
    depth_m = depth_raw.astype(np.float32) / 1000.0

    mask_img = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask_img is None:
        raise FileNotFoundError(mask_path)
    if mask_img.ndim == 3:
        mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    mask_bool = mask_img > 0

    H, W = depth_m.shape
    stride = max(1, int(stride))
    ys = np.arange(0, H, stride, dtype=np.int32)
    xs = np.arange(0, W, stride, dtype=np.int32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    sampled_depth = depth_m[grid_y, grid_x]
    sampled_mask = mask_bool[grid_y, grid_x]
    valid = (sampled_depth > 1e-4) & sampled_mask & np.isfinite(sampled_depth)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)

    z = sampled_depth[valid].astype(np.float32)
    xx = grid_x[valid].astype(np.float32)
    yy = grid_y[valid].astype(np.float32)

    K = np.array(intrinsic, dtype=np.float32).reshape(3, 3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (xx - cx) * z / fx
    y = (yy - cy) * z / fy
    pts = np.stack([x, y, z], axis=1)

    if max_points > 0 and len(pts) > max_points:
        sel = np.random.choice(len(pts), int(max_points), replace=False)
        pts = pts[sel]
    return pts.astype(np.float32)


def _write_points_ply(points: np.ndarray, out_path: Path) -> None:
    if points.size == 0:
        raise ValueError(f"Empty point cloud for {out_path}")
    cloud = trimesh.points.PointCloud(points)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cloud.export(out_path)


def _prepare_rap_inputs(
    scaled_mesh_path: str,
    rgb_paths: Sequence[Path],
    depth_paths: Sequence[Path],
    mask_sequence: Sequence[Path],
    intrinsics: Sequence[List[float]],
    rap_cfg: RAPConfig,
    gen_cfg: GenerationConfig,
    out_dir: Path,
) -> Tuple[List[int], List[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(scaled_mesh_path, force="mesh")
    mesh_samples = (
        int(rap_cfg.mesh_samples)
        if int(rap_cfg.mesh_samples) > 0
        else int(gen_cfg.object_mesh_samples)
    )
    mesh_samples = max(1, mesh_samples)
    mesh_pts, _ = trimesh.sample.sample_surface_even(mesh, mesh_samples)
    mesh_path = out_dir / "part00_mesh.ply"
    _write_points_ply(mesh_pts, mesh_path)

    num_frames = len(rgb_paths)
    frame_stride = max(1, int(rap_cfg.frame_stride))
    frame_ids = list(range(0, num_frames, frame_stride))
    if int(rap_cfg.max_frames) > 0:
        frame_ids = frame_ids[: int(rap_cfg.max_frames)]

    part_paths: List[Path] = [mesh_path]
    used_frames: List[int] = []
    part_idx = 1
    for fid in frame_ids:
        mask_path = mask_sequence[min(fid, len(mask_sequence) - 1)]
        pts = _depth_mask_to_points(
            depth_paths[fid],
            mask_path,
            intrinsics[fid],
            stride=int(rap_cfg.point_stride),
            max_points=int(rap_cfg.max_points_per_frame),
        )
        if len(pts) < int(rap_cfg.min_points_per_part):
            continue
        part_path = out_dir / f"part{part_idx:02d}_frame{fid:06d}.ply"
        _write_points_ply(pts, part_path)
        part_paths.append(part_path)
        used_frames.append(fid)
        part_idx += 1

    if len(part_paths) < 2:
        raise RuntimeError("RAP 输入点云不足（至少需要 mesh + 1 帧）")
    return used_frames, part_paths


def _run_rap_inference(
    rap_cfg: RAPConfig,
    input_dir: Path,
    output_dir: Path,
    log_dir: Path,
    dataset_name: str,
) -> Path:
    rap_root = Path(rap_cfg.rap_root).expanduser().resolve()
    demo_path = rap_root / "demo.py"
    if not demo_path.exists():
        raise FileNotFoundError(f"RAP demo.py 不存在: {demo_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    flow_ckpt = Path(rap_cfg.flow_model_checkpoint)
    if not flow_ckpt.is_absolute():
        flow_ckpt = rap_root / flow_ckpt
    feature_ckpt = Path(rap_cfg.feature_extraction_checkpoint)
    if not feature_ckpt.is_absolute():
        feature_ckpt = rap_root / feature_ckpt

    cmd = [
        sys.executable,
        str(demo_path),
        "--input",
        str(input_dir),
        "--output",
        str(output_dir),
        "--log_dir",
        str(log_dir),
        "--dataset_name",
        dataset_name,
        "--flow_model_checkpoint",
        str(flow_ckpt),
        "--feature_extraction_checkpoint",
        str(feature_ckpt),
        "--voxel_size",
        str(rap_cfg.voxel_size),
        "--voxel_ratio",
        str(rap_cfg.voxel_ratio),
        "--des_r",
        str(rap_cfg.des_r),
        "--allocation_method",
        str(rap_cfg.allocation_method),
        "--min_points_per_part",
        str(rap_cfg.min_points_per_part),
        "--max_points_per_part",
        str(rap_cfg.max_points_per_part),
        "--inference_sampling_steps",
        str(rap_cfg.inference_sampling_steps),
        "--n_generations",
        str(rap_cfg.n_generations),
    ]
    if rap_cfg.model:
        cmd += ["--model", str(rap_cfg.model)]
    if not rap_cfg.rigidity_forcing:
        cmd += ["--no_rigidity_forcing"]
    if rap_cfg.remove_outliers:
        cmd += [
            "--outlier_nb_neighbors",
            str(rap_cfg.outlier_nb_neighbors),
            "--outlier_std_ratio",
            str(rap_cfg.outlier_std_ratio),
        ]
    else:
        cmd += ["--no_remove_outliers"]
    if rap_cfg.is_aligned_to_global_z:
        cmd += ["--is_aligned_to_global_z"]
    else:
        cmd += ["--no_is_aligned_to_global_z"]
    if rap_cfg.use_random_downsample:
        cmd += ["--use_random_downsample"]
    if rap_cfg.target_points_per_scan is not None:
        cmd += ["--target_points_per_scan", str(rap_cfg.target_points_per_scan)]
    if rap_cfg.keep_rap_temp:
        cmd += ["--no_cleanup"]

    subprocess.run(cmd, cwd=str(rap_root), check=True)
    return log_dir


def _find_rap_result_dir(log_dir: Path, dataset_name: str) -> Path:
    results_root = log_dir / "results" / dataset_name
    if not results_root.exists():
        raise FileNotFoundError(f"RAP 结果目录不存在: {results_root}")
    for root, _, files in os.walk(results_root):
        if any(f.endswith("_transform.txt") for f in files):
            return Path(root)
    raise FileNotFoundError(f"未找到 RAP transform 文件: {results_root}")


def _load_rap_transforms(
    result_dir: Path, num_parts: int, generation: str
) -> List[np.ndarray]:
    transforms: List[np.ndarray] = []
    for part_idx in range(num_parts):
        patterns = [
            f"*{generation}*part{part_idx:02d}_transform.txt",
            f"*generation00*part{part_idx:02d}_transform.txt",
            f"*part{part_idx:02d}_transform.txt",
        ]
        match: Optional[str] = None
        for pattern in patterns:
            candidates = sorted(glob.glob(str(result_dir / pattern)))
            if candidates:
                match = candidates[0]
                break
        if match is None:
            raise FileNotFoundError(
                f"未找到 part{part_idx:02d} 的变换文件 (dir={result_dir})"
            )
        T = np.loadtxt(match).astype(np.float32)
        if T.shape != (4, 4):
            raise ValueError(f"无效变换矩阵: {match}")
        transforms.append(T)
    return transforms


def _fill_missing_poses(poses: List[Optional[np.ndarray]]) -> List[np.ndarray]:
    if not poses:
        return []
    first = next((p for p in poses if p is not None), None)
    if first is None:
        eye = np.eye(4, dtype=np.float32)
        return [eye for _ in poses]
    # forward fill
    last = first
    for i, p in enumerate(poses):
        if p is None:
            poses[i] = last
        else:
            last = p
    # backward fill for leading None
    last = None
    for i in range(len(poses) - 1, -1, -1):
        if poses[i] is None and last is not None:
            poses[i] = last
        elif poses[i] is not None:
            last = poses[i]
    return [p.astype(np.float32) if p is not None else np.eye(4, dtype=np.float32) for p in poses]


def export_scene_point_cloud(session_dir: Path, gen_cfg: GenerationConfig) -> Optional[Path]:
    result_npz = session_dir / "results" / "result.npz"
    if not gen_cfg.export_scene_point_cloud or not result_npz.exists():
        return None
    with np.load(result_npz) as data:
        depths = data["depths"]
        intrs = data["intrinsics"]
        extrs = data["extrinsics"]

    rgb_dir = session_dir / "rgb"
    rgb_paths = sorted(rgb_dir.glob("*.jpg"))

    def _depth_to_points_and_pixels(depth, intrinsic, stride):
        h, w = depth.shape
        ys = np.arange(0, h, stride, dtype=np.int32)
        xs = np.arange(0, w, stride, dtype=np.int32)
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
        sampled_depth = depth[grid_y, grid_x]
        valid = sampled_depth > 1e-6
        if not np.any(valid):
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.int32)
        fx = intrinsic[0, 0]
        fy = intrinsic[1, 1]
        cx = intrinsic[0, 2]
        cy = intrinsic[1, 2]
        grid_x_float = grid_x.astype(np.float32)
        grid_y_float = grid_y.astype(np.float32)
        pix = np.stack([grid_y, grid_x], axis=-1)
        sampled_depth = sampled_depth.astype(np.float32)
        x = (grid_x_float - cx) / fx * sampled_depth
        y = (grid_y_float - cy) / fy * sampled_depth
        pts = np.stack([x, y, sampled_depth], axis=-1)
        pix = pix[valid].reshape(-1, 2).astype(np.int32)
        return pts[valid].reshape(-1, 3), pix

    all_points: List[np.ndarray] = []
    all_colors: List[np.ndarray] = []

    total_frames = len(depths)
    if gen_cfg.scene_frame >= 0 and gen_cfg.scene_frame < total_frames:
        frame_ids = [gen_cfg.scene_frame]
    else:
        frame_ids = list(range(total_frames))

    for fid in frame_ids:
        depth = depths[fid]
        intrinsic = intrs[fid]
        pts_cam, pix = _depth_to_points_and_pixels(depth, intrinsic, gen_cfg.depth_scene_step)
        if len(pts_cam) == 0:
            continue
        cam_to_world = np.linalg.inv(extrs[fid])
        ones = np.ones((len(pts_cam), 1), dtype=pts_cam.dtype)
        pts_world = np.hstack([pts_cam, ones]) @ cam_to_world.T
        pts_world = pts_world[:, :3]

        if fid < len(rgb_paths):
            rgb = cv2.imread(str(rgb_paths[fid]))
            if rgb is None:
                rgb = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
            else:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
                if rgb.shape[:2] != depth.shape:
                    rgb = cv2.resize(rgb, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
            colors = rgb[pix[:, 0], pix[:, 1]]
        else:
            colors = np.tile(np.array([[140, 140, 140]], dtype=np.uint8), (len(pts_world), 1))

        all_points.append(pts_world)
        all_colors.append(colors.astype(np.uint8))

    if not all_points:
        return None

    pts = np.vstack(all_points)
    cols = np.vstack(all_colors)
    cloud = trimesh.points.PointCloud(pts, colors=cols)
    output = session_dir / f"scene_point_cloud_frame_{gen_cfg.scene_frame if gen_cfg.scene_frame >=0 else 'all'}.ply"
    cloud.export(output)
    return output


def export_scene_objects_combined(
    session_dir: Path,
    scene_cloud_path: Optional[Path],
    objects: List[ObjectResult],
    gen_cfg: GenerationConfig,
) -> Optional[Path]:
    result_npz = session_dir / "results" / "result.npz"
    if scene_cloud_path is None or not Path(scene_cloud_path).exists():
        return None
    if not result_npz.exists():
        return None

    frame_id = gen_cfg.scene_frame if gen_cfg.scene_frame >= 0 else 0

    def _points_and_colors(pc: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray]:
        if hasattr(pc, "vertices"):
            pts = np.asarray(pc.vertices)
        else:
            pts = np.asarray(pc.points)
        cols = None
        if hasattr(pc, "colors") and pc.colors is not None and len(pc.colors) == len(pts):
            cols = np.asarray(pc.colors)[:, :3]
        elif hasattr(pc, "visual") and pc.visual.vertex_colors is not None:
            cols = pc.visual.vertex_colors[:, :3]
        return pts, cols

    combined_pts: List[np.ndarray] = []
    combined_cols: List[np.ndarray] = []

    scene_pc = trimesh.load(scene_cloud_path)
    pts, cols = _points_and_colors(scene_pc)
    if cols is None or len(cols) != len(pts):
        cols = np.tile(np.array([[150, 150, 150]], dtype=np.uint8), (len(pts), 1))
    combined_pts.append(pts)
    combined_cols.append(cols.astype(np.uint8))

    with np.load(result_npz) as data:
        extrinsics = data["extrinsics"]
    if frame_id >= len(extrinsics):
        frame_id = 0
    cam_to_world = np.linalg.inv(extrinsics[frame_id])

    for idx, obj in enumerate(objects):
        if not obj.pose_json.exists():
            continue
        with obj.pose_json.open("r", encoding="utf-8") as f:
            poses_dict = json.load(f)
        key = str(frame_id)
        if key not in poses_dict:
            continue
        pose_cam_obj = np.array(poses_dict[key], dtype=np.float32)
        world_transform = cam_to_world @ pose_cam_obj

        mesh = trimesh.load(obj.high_mesh, process=False)
        if mesh.is_empty:
            continue
        mesh_world = mesh.copy()
        mesh_world.apply_transform(world_transform)

        sample_n = max(1, gen_cfg.object_mesh_samples)
        sampled_pts, _ = trimesh.sample.sample_surface_even(mesh_world, sample_n)
        color = COLOR_PALETTE[idx % len(COLOR_PALETTE)]
        sampled_cols = np.repeat(color[None, :], len(sampled_pts), axis=0)
        combined_pts.append(sampled_pts)
        combined_cols.append(sampled_cols)

    if len(combined_pts) == 1:
        return scene_cloud_path

    pts = np.vstack(combined_pts)
    cols = np.vstack(combined_cols)
    combined_pc = trimesh.points.PointCloud(pts, colors=cols)
    out_path = session_dir / "combined_scene_objects.ply"
    combined_pc.export(out_path)
    return out_path


def run_object_generation(
    rgb_image: Image.Image,
    final_mask: Image.Image,
    object_dir: Path,
    seed_val: int,
    gen_cfg: GenerationConfig,
    is_occluded: bool,
):
    backend = (gen_cfg.model_type or "trellis2").lower()
    object_dir_str = str(object_dir)

    if backend in {"trellis2", "t2", "viat2"}:
        ckpt_path = os.path.expandvars(os.path.expanduser(gen_cfg.trellis2_ckpt_path))
        envmap_path = gen_cfg.trellis2_envmap_path.strip()
        if envmap_path:
            envmap_path = os.path.expandvars(os.path.expanduser(envmap_path))
        return generate_3d_viaT2(
            rgb_image,
            final_mask,
            object_dir_str,
            "obj",
            seed=seed_val,
            checkpoint_path=ckpt_path,
            pipeline_type=gen_cfg.trellis2_pipeline_type,
            preview_resolution=gen_cfg.trellis2_preview_resolution,
            preview_frames=gen_cfg.trellis2_preview_frames,
            preview_mode=gen_cfg.trellis2_preview_mode,
            envmap_path=envmap_path,
            simplify_target=gen_cfg.trellis2_simplify_target,
            preprocess_image=gen_cfg.trellis2_preprocess_image,
            max_num_tokens=gen_cfg.trellis2_max_num_tokens,
        )

    if backend not in {"legacy", "default", "generate_3d"}:
        raise ValueError(f"不支持的 generation.model_type: {gen_cfg.model_type}")

    return generate_3d(
        rgb_image,
        final_mask,
        object_dir_str,
        "obj",
        seed=seed_val,
        ss_guidance_strength=gen_cfg.ss_guidance,
        ss_sampling_steps=gen_cfg.ss_steps,
        slat_guidance_strength=gen_cfg.slat_guidance,
        slat_sampling_steps=gen_cfg.slat_steps,
        is_occluded=is_occluded,
    )

def process_object(
    obj: SceneObject,
    mask_array: Union[np.ndarray, Sequence[Path]],
    scene_dir: Path,
    session_dir: Path,
    rgb_paths: Sequence[Path],
    depth_paths: Sequence[Path],
    intrinsics: Sequence[List[float]],
    gen_cfg: GenerationConfig,
    scale_cfg: ScaleConfig,
    rap_cfg: RAPConfig,
    ignore_object_seed: bool = False,
) -> ObjectResult:
    object_dir = session_dir / "objects" / obj.name
    mask_dir = object_dir / "masks"
    object_dir.mkdir(parents=True, exist_ok=True)

    num_frames = len(rgb_paths)
    mask_sequence: List[Path]
    mask_areas: Optional[List[int]] = None
    if isinstance(mask_array, np.ndarray):
        mask_sequence = write_mask_sequence(mask_array, num_frames, mask_dir)
    else:
        src_paths = list(mask_array)
        if not src_paths:
            raise ValueError(f"{obj.name} mask 序列为空")

        ref = cv2.imread(str(rgb_paths[0]))
        if ref is None:
            raise FileNotFoundError(f"无法读取参考帧: {rgb_paths[0]}")
        h, w = ref.shape[:2]

        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_sequence = []
        mask_areas = []
        for idx in range(num_frames):
            src = Path(src_paths[min(idx, len(src_paths) - 1)])
            mask = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"无法读取 mask: {src}")
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            binary = np.zeros((h, w), dtype=np.uint8)
            binary[mask > 0] = 255
            out_path = mask_dir / f"{idx:06d}.png"
            cv2.imwrite(str(out_path), binary)
            mask_sequence.append(out_path)
            mask_areas.append(int(np.count_nonzero(binary)))

    anchor_idx = int(np.clip(scale_cfg.anchor_frame, 0, num_frames - 1))
    if mask_areas is not None and mask_areas[anchor_idx] <= 0:
        best = int(np.argmax(np.asarray(mask_areas)))
        if mask_areas[best] <= 0:
            raise ValueError(f"{obj.name} 的 mask 序列全部为空，无法选择 anchor frame")
        anchor_idx = best
    anchor_rgb = str(rgb_paths[anchor_idx])
    anchor_depth = str(depth_paths[anchor_idx])
    anchor_mask = str(mask_sequence[anchor_idx])

    backend = (gen_cfg.model_type or "trellis2").lower()
    use_t2 = backend in {"trellis2", "t2", "viat2"}

    if obj.is_occluded:
        final_mask = generate_final_mask(anchor_mask, anchor_depth, str(object_dir))
    else:
        mask_img = cv2.imread(anchor_mask, cv2.IMREAD_GRAYSCALE)
        final_mask_arr = np.ones_like(mask_img, dtype=np.uint8) * 255
        final_mask_arr[mask_img > 127] = 188
        final_mask = Image.fromarray(final_mask_arr)

    if use_t2:
        rgb_image = Image.open(anchor_rgb)
    else:
        rgb_image = Image.open(anchor_rgb) if obj.is_occluded else mask_image(anchor_rgb, anchor_mask)

    final_mask_path = object_dir / "final_mask.png"
    final_mask.save(final_mask_path)

    if ignore_object_seed:
        seed_val = gen_cfg.default_seed
    else:
        seed_val = obj.seed if obj.seed is not None else gen_cfg.default_seed
    seed_val = get_seed(gen_cfg.randomize_seed, seed_val)

    preview_path, mesh_path, high_mesh_path = run_object_generation(
        rgb_image, final_mask, object_dir, seed_val, gen_cfg, obj.is_occluded
    )

    if scale_cfg.mode == "legacy":
        scaled_mesh_path, scale, _ = recover_true_scale(
            mesh_path,
            anchor_depth,
            intrinsics[anchor_idx],
            anchor_rgb,
            anchor_mask,
            str(object_dir),
        )
    else:
        raise ValueError(f"Unknown scale.mode: {scale_cfg.mode}")

    high_mesh = trimesh.load(high_mesh_path)
    high_mesh.vertices *= scale
    high_mesh.export(high_mesh_path)

    pose_dir = object_dir / "pose_result"
    debug_dir = object_dir / "pose_debug"
    pose_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    if not rap_cfg.enable:
        raise RuntimeError("RAP 已禁用，请在配置中开启 rap.enable")

    rap_root_dir = object_dir / "rap"
    rap_input_dir = rap_root_dir / "input"
    rap_output_dir = rap_root_dir / "output"
    rap_log_dir = rap_root_dir / "logs"

    dataset_name = _slugify_name(f"{scene_dir.name}_{obj.name}")
    rap_timing_json = pose_dir / "rap_timing.json"

    started_at = datetime.now().isoformat()
    t0 = time.perf_counter()

    used_frames, part_paths = _prepare_rap_inputs(
        scaled_mesh_path,
        rgb_paths,
        depth_paths,
        mask_sequence,
        intrinsics,
        rap_cfg,
        gen_cfg,
        rap_input_dir,
    )
    log_dir = _run_rap_inference(
        rap_cfg=rap_cfg,
        input_dir=rap_input_dir,
        output_dir=rap_output_dir,
        log_dir=rap_log_dir,
        dataset_name=dataset_name,
    )
    result_dir = _find_rap_result_dir(log_dir, dataset_name)
    transforms = _load_rap_transforms(
        result_dir,
        num_parts=len(part_paths),
        generation=str(rap_cfg.generation),
    )

    T_mesh = transforms[0]
    poses_raw: List[Optional[np.ndarray]] = [None for _ in range(len(rgb_paths))]
    for idx, frame_id in enumerate(used_frames):
        T_frame = transforms[idx + 1]
        pose_cam_obj = np.linalg.inv(T_frame) @ T_mesh
        poses_raw[frame_id] = pose_cam_obj.astype(np.float32)

    poses = _fill_missing_poses(poses_raw)

    elapsed_sec = time.perf_counter() - t0
    finished_at = datetime.now().isoformat()
    timing_record = {
        "tool": "RAP",
        "stage": "estimate_poses",
        "object": obj.name,
        "scene_dir": str(scene_dir),
        "session_dir": str(session_dir),
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_sec": float(elapsed_sec),
        "num_frames": int(len(rgb_paths)),
        "num_used_frames": int(len(used_frames)),
        "rap_input_dir": str(rap_input_dir),
        "rap_output_dir": str(rap_output_dir),
        "rap_log_dir": str(rap_log_dir),
        "rap_result_dir": str(result_dir),
        "mesh_part": str(part_paths[0]),
    }
    try:
        with rap_timing_json.open("w", encoding="utf-8") as f:
            json.dump(timing_record, f, indent=2)
    except Exception:
        pass
    print(
        f"   ⏱️ ✅ RAP 耗时: {elapsed_sec:.3f}s "
        f"(log: {rap_timing_json})"
    )

    intr_list = [intrinsics[i] for i in range(len(rgb_paths))]

    pose_json = pose_dir / "poses.json"
    with pose_json.open("w", encoding="utf-8") as f:
        json.dump({str(i): poses[i].tolist() for i in range(len(poses))}, f, indent=2)

    normal_video_path = pose_dir / "normal_video.mp4"
    render_high_model_to_normal_video(
        poses,
        [str(p) for p in rgb_paths],
        intr_list,
        high_mesh_path,
        str(normal_video_path),
        fps=VIDEO_FPS,
        device="cuda",
    )
    normal_video_converted = pose_dir / "normal_video_converted.mp4"
    convert_video_to_mp4(str(normal_video_path), str(normal_video_converted))
    normal_video_path.unlink(missing_ok=True)

    return ObjectResult(
        name=obj.name,
        object_dir=object_dir.resolve(),
        scaled_mesh=Path(scaled_mesh_path).resolve(),
        high_mesh=Path(high_mesh_path).resolve(),
        pose_json=pose_json.resolve(),
        pose_video=normal_video_converted.resolve(),
    )


def process_scene(
    scene: SceneDefinition,
    cfg: BatchConfig,
    run_root: Path,
    object_filter: Optional[set[str]] = None,
    ignore_object_seed: bool = False,
) -> SceneResult:
    print(f"\n🚀 开始处理场景 {scene.index} ({scene.scene_dir})")
    video_path, tmp_dir = convert_image_to_video(scene.image_path, cfg.image_to_video)

    try:
        state = prepare_session_from_video(str(video_path), cfg.tracker.sample_stride)
    finally:
        if not cfg.keep_intermediate_video:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    session_dir = Path(state.temp_dir).resolve()
    scene_folder_rel = Path(format_scene_folder(cfg, scene.index))
    final_session_dir = (run_root / scene_folder_rel).resolve()
    if final_session_dir.exists():
        shutil.rmtree(final_session_dir)
    final_session_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(session_dir), str(final_session_dir))
    session_dir = final_session_dir
    state.temp_dir = str(session_dir)
    video_name = state.video_name

    mask_arrays = prepare_union_and_object_masks(scene, session_dir, video_name)
    run_tracker_if_needed(state, cfg)
    rgb_paths, depth_paths, intrinsics = load_session_sequences(session_dir)

    object_results: List[ObjectResult] = []
    object_errors: List[Tuple[str, str]] = []

    seen_names = {obj.name for obj in scene.objects}
    if object_filter:
        missing = sorted(object_filter - seen_names)
        if missing:
            print(f"   ⚠️ 未在 scene.json 中找到物体: {', '.join(missing)}")

    for obj in scene.objects:
        if object_filter and obj.name not in object_filter:
            continue
        mask_arr = mask_arrays[obj.name]
        try:
            result = process_object(
                obj,
                mask_arr,
                scene.scene_dir,
                session_dir,
                rgb_paths,
                depth_paths,
                intrinsics,
                cfg.generation,
                cfg.scale,
                cfg.rap,
                ignore_object_seed=ignore_object_seed,
            )
            object_results.append(result)
            print(f"   ✅ 物体 {obj.name} 完成，结果目录：{result.object_dir}")
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            object_errors.append((obj.name, err_msg))
            print(f"   ❌ 物体 {obj.name} 失败：{err_msg}")

    point_cloud = export_scene_point_cloud(session_dir, cfg.generation)
    if point_cloud:
        print(f"   📁 场景点云导出：{point_cloud}")
    combined_cloud = export_scene_objects_combined(
        session_dir, point_cloud, object_results, cfg.generation
    )
    if combined_cloud:
        print(f"   🌈 场景与物体合成点云：{combined_cloud}")

    if object_errors:
        print("   ⚠️ 以下物体失败：")
        for name, msg in object_errors:
            print(f"      - {name}: {msg}")

    return SceneResult(
        index=scene.index,
        session_dir=session_dir,
        point_cloud=point_cloud,
        combined_cloud=combined_cloud,
        objects=object_results,
        failed_objects=object_errors,
    )


def process_scene_rerun(
    scene: SceneDefinition,
    cfg: BatchConfig,
    run_root: Path,
    object_filter: Optional[set[str]] = None,
    ignore_object_seed: bool = False,
) -> SceneResult:
    scene_folder_rel = Path(format_scene_folder(cfg, scene.index))
    session_dir = (run_root / scene_folder_rel).resolve()
    if not session_dir.exists():
        raise FileNotFoundError(f"未找到已有场景目录: {session_dir}")

    print(f"\n🔁 重跑场景 {scene.index} ({scene.scene_dir}) -> {session_dir}")
    video_name = load_video_name(session_dir)

    mask_arrays = prepare_union_and_object_masks(scene, session_dir, video_name)
    rgb_paths, depth_paths, intrinsics = load_session_sequences(session_dir)

    object_results: List[ObjectResult] = []
    object_errors: List[Tuple[str, str]] = []

    seen_names = {obj.name for obj in scene.objects}
    if object_filter:
        missing = sorted(object_filter - seen_names)
        if missing:
            print(f"   ⚠️ 未在 scene.json 中找到物体: {', '.join(missing)}")

    for obj in scene.objects:
        if object_filter and obj.name not in object_filter:
            continue
        mask_arr = mask_arrays[obj.name]
        object_dir = session_dir / "objects" / obj.name
        if object_dir.exists():
            shutil.rmtree(object_dir, ignore_errors=True)
        try:
            result = process_object(
                obj,
                mask_arr,
                scene.scene_dir,
                session_dir,
                rgb_paths,
                depth_paths,
                intrinsics,
                cfg.generation,
                cfg.scale,
                cfg.rap,
                ignore_object_seed=ignore_object_seed,
            )
            object_results.append(result)
            print(f"   ✅ 物体 {obj.name} 重跑完成，结果目录：{result.object_dir}")
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            object_errors.append((obj.name, err_msg))
            print(f"   ❌ 物体 {obj.name} 失败：{err_msg}")

    scene_cloud = pick_scene_cloud(session_dir, cfg.generation)
    if scene_cloud is None:
        scene_cloud = export_scene_point_cloud(session_dir, cfg.generation)
        if scene_cloud:
            print(f"   📁 场景点云导出：{scene_cloud}")
    combined_cloud = None
    if scene_cloud and object_results:
        combined_cloud = export_scene_objects_combined(
            session_dir, scene_cloud, object_results, cfg.generation
        )
        if combined_cloud:
            print(f"   🌈 场景与物体合成点云：{combined_cloud}")

    return SceneResult(
        index=scene.index,
        session_dir=session_dir,
        point_cloud=scene_cloud,
        combined_cloud=combined_cloud,
        objects=object_results,
        failed_objects=object_errors,
    )


# ---------------------------------------------------------------------------
# 程序入口
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    cfg = load_batch_config(args.config)
    scene_indices = parse_scene_spec(args.scenes)
    object_filter = parse_object_spec(args.objects)
    if args.seed is not None:
        cfg.generation.default_seed = int(args.seed)
    if args.randomize_seed and args.no_randomize_seed:
        raise SystemExit("--randomize-seed 与 --no-randomize-seed 不能同时使用")
    if args.randomize_seed:
        cfg.generation.randomize_seed = True
    if args.no_randomize_seed:
        cfg.generation.randomize_seed = False

    if args.reuse_run_root:
        run_root = args.reuse_run_root.expanduser().resolve()
        if not run_root.exists():
            raise FileNotFoundError(f"复用目录不存在: {run_root}")
        print(f"📁 复用批处理目录: {run_root}")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_root = Path("temp_local") / f"batch_run_{timestamp}"
        run_root.mkdir(parents=True, exist_ok=True)
        print(f"📁 批处理输出目录: {run_root}")

    results: List[SceneResult] = []
    for idx in scene_indices:
        try:
            scene = load_scene_definition(cfg, idx)
            if args.reuse_run_root:
                result = process_scene_rerun(
                    scene,
                    cfg,
                    run_root,
                    object_filter,
                    ignore_object_seed=bool(args.ignore_object_seed),
                )
            else:
                result = process_scene(
                    scene,
                    cfg,
                    run_root,
                    object_filter,
                    ignore_object_seed=bool(args.ignore_object_seed),
                )
            results.append(result)
        except Exception as exc:  # noqa: BLE001
            print(f"❌ 场景 {idx} 失败：{exc}")

    if not results:
        raise SystemExit("所有场景均执行失败")

    print("\n================ 汇总 ================")
    print(f"批处理目录: {run_root}")
    for res in results:
        print(f"场景 {res.index}: session={res.session_dir}")
        if res.point_cloud:
            print(f"  scene cloud -> {res.point_cloud}")
        if res.combined_cloud:
            print(f"  combined cloud -> {res.combined_cloud}")
        if res.failed_objects:
            print("  失败物体:")
            for name, msg in res.failed_objects:
                print(f"    - {name}: {msg}")
        for obj in res.objects:
            print(f"  物体 {obj.name}: mesh={obj.scaled_mesh}, pose={obj.pose_json}, video={obj.pose_video}")


if __name__ == "__main__":
    main()
