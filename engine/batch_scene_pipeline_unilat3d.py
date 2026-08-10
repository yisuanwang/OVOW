#!/usr/bin/env python3
"""
批量运行 OnePoseviaGen 主流程的离线脚本（可在配置中选择 Hi3DGen 或 UniLat3D 生成器）。

设计要点：
1. 不改动现有 batch_scene_pipeline.py，本脚本独立维护。
2. 配置文件新增 generation.model_type（"hi3dgen" 或 "unilat3d"）以及 UniLat3D 相关参数。
3. 其余目录结构、scene.json、mask 管理方式与原脚本保持一致，方便直接复用数据集。
4. 仍然通过 tools/image_to_looped_video.py 将单图转短视频，再走 pipeline_core 的 tracker、配准、真尺度等步骤。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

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
    generate_3d_unilat,
    generate_final_mask,
    get_seed,
    mask_image,
    prepare_session_from_video,
    recover_true_scale,
    estimate_depth_intrinsic,
)
from oneposeviagen.scripts.estimate_poses import estimate_poses  # type: ignore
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
    processing_mode: str = "offline"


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
    model_type: str = "hi3dgen"
    unilat_pipeline_path: Optional[str] = "SmallGuanjun/UniLat3D"
    unilat_steps: int = 50
    unilat_cfg: float = 5.0
    unilat_preview_resolution: int = 1024
    unilat_preview_frames: int = 120
    unilat_texture_size: int = 1024
    unilat_simplify: float = 0.95


@dataclass
class BatchConfig:
    input_root: Path
    scene_pattern: str = "scene_{:02d}"
    metadata_filename: str = "scene.json"
    keep_intermediate_video: bool = False
    image_to_video: ImageToVideoConfig = field(default_factory=ImageToVideoConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)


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


def load_batch_config(path: Path) -> BatchConfig:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "input_root" not in data:
        raise KeyError("配置文件缺少 input_root")

    image_cfg = ImageToVideoConfig(**data.get("image_to_video", {}))
    tracker_cfg = TrackerConfig(**data.get("tracker", {}))
    generation_cfg = GenerationConfig(**data.get("generation", {}))

    return BatchConfig(
        input_root=Path(data["input_root"]).resolve(),
        scene_pattern=data.get("scene_pattern", "scene_{:02d}"),
        metadata_filename=data.get("metadata_filename", "scene.json"),
        keep_intermediate_video=data.get("keep_intermediate_video", False),
        image_to_video=image_cfg,
        tracker=tracker_cfg,
        generation=generation_cfg,
    )


def format_scene_dir(cfg: BatchConfig, index: int) -> Path:
    try:
        folder_name = cfg.scene_pattern.format(index)
    except Exception:
        folder_name = cfg.scene_pattern.format(index=index)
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
    backend = gen_cfg.model_type.lower()
    object_dir_str = str(object_dir)
    if backend == "unilat3d":
        pipeline_path = gen_cfg.unilat_pipeline_path
        if not pipeline_path:
            raise ValueError("generation.unilat_pipeline_path 不能为空")
        pipeline_path = os.path.expandvars(os.path.expanduser(pipeline_path))
        return generate_3d_unilat(
            rgb_image,
            final_mask,
            object_dir_str,
            "obj",
            seed=seed_val,
            pipeline_path=pipeline_path,
            sampler_steps=gen_cfg.unilat_steps,
            cfg_strength=gen_cfg.unilat_cfg,
            preview_resolution=gen_cfg.unilat_preview_resolution,
            preview_frames=gen_cfg.unilat_preview_frames,
            simplify_ratio=gen_cfg.unilat_simplify,
            texture_size=gen_cfg.unilat_texture_size,
        )

    if backend not in {"hi3dgen", "hifusion", "default"}:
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
    mask_array: np.ndarray,
    scene_dir: Path,
    session_dir: Path,
    rgb_paths: Sequence[Path],
    depth_paths: Sequence[Path],
    intrinsics: Sequence[List[float]],
    gen_cfg: GenerationConfig,
) -> ObjectResult:
    object_dir = session_dir / "objects" / obj.name
    mask_dir = object_dir / "masks"
    object_dir.mkdir(parents=True, exist_ok=True)

    num_frames = len(rgb_paths)
    mask_sequence = write_mask_sequence(mask_array, num_frames, mask_dir)

    anchor_rgb = str(rgb_paths[0])
    anchor_depth = str(depth_paths[0])
    anchor_mask = str(mask_sequence[0])

    if obj.is_occluded:
        final_mask = generate_final_mask(anchor_mask, anchor_depth, str(object_dir))
        rgb_image = Image.open(anchor_rgb)
    else:
        mask_img = cv2.imread(anchor_mask, cv2.IMREAD_GRAYSCALE)
        final_mask_arr = np.ones_like(mask_img, dtype=np.uint8) * 255
        final_mask_arr[mask_img > 127] = 188
        final_mask = Image.fromarray(final_mask_arr)
        rgb_image = mask_image(anchor_rgb, anchor_mask)

    final_mask_path = object_dir / "final_mask.png"
    final_mask.save(final_mask_path)

    seed_val = obj.seed if obj.seed is not None else gen_cfg.default_seed
    seed_val = get_seed(gen_cfg.randomize_seed, seed_val)

    preview_path, mesh_path, high_mesh_path = run_object_generation(
        rgb_image,
        final_mask,
        object_dir,
        seed_val,
        gen_cfg,
        obj.is_occluded,
    )

    scaled_mesh_path, scale, _ = recover_true_scale(
        mesh_path,
        anchor_depth,
        intrinsics[0],
        anchor_rgb,
        anchor_mask,
        str(object_dir),
    )

    high_mesh = trimesh.load(high_mesh_path)
    high_mesh.vertices *= scale
    high_mesh.export(high_mesh_path)

    pose_dir = object_dir / "pose_result"
    debug_dir = object_dir / "pose_debug"
    pose_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    npz_path = session_dir / "results" / "result.npz"
    intr_list = [intrinsics[i] for i in range(len(rgb_paths))]
    mask_list = [str(mask_sequence[min(i, len(mask_sequence) - 1)]) for i in range(len(rgb_paths))]
    poses = estimate_poses(
        str(npz_path),
        [str(p) for p in rgb_paths],
        [str(p) for p in depth_paths],
        mask_list,
        intr_list,
        scaled_mesh_path,
        str(debug_dir),
        debug=0,
        est_refine_iter=5,
    )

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


def process_scene(scene: SceneDefinition, cfg: BatchConfig) -> SceneResult:
    print(f"\n🚀 开始处理场景 {scene.index} ({scene.scene_dir})")
    video_path, tmp_dir = convert_image_to_video(scene.image_path, cfg.image_to_video)

    try:
        state = prepare_session_from_video(str(video_path), cfg.tracker.sample_stride)
    finally:
        if not cfg.keep_intermediate_video:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    session_dir = Path(state.temp_dir).resolve()
    video_name = state.video_name

    mask_arrays = prepare_union_and_object_masks(scene, session_dir, video_name)
    run_tracker_if_needed(state, cfg)
    rgb_paths, depth_paths, intrinsics = load_session_sequences(session_dir)

    object_results: List[ObjectResult] = []
    for obj in scene.objects:
        mask_arr = mask_arrays[obj.name]
        result = process_object(
            obj,
            mask_arr,
            scene.scene_dir,
            session_dir,
            rgb_paths,
            depth_paths,
            intrinsics,
            cfg.generation,
        )
        object_results.append(result)
        print(f"   ✅ 物体 {obj.name} 完成，结果目录：{result.object_dir}")

    point_cloud = export_scene_point_cloud(session_dir, cfg.generation)
    if point_cloud:
        print(f"   📁 场景点云导出：{point_cloud}")
    combined_cloud = export_scene_objects_combined(
        session_dir, point_cloud, object_results, cfg.generation
    )
    if combined_cloud:
        print(f"   🌈 场景与物体合成点云：{combined_cloud}")

    return SceneResult(
        index=scene.index,
        session_dir=session_dir,
        point_cloud=point_cloud,
        combined_cloud=combined_cloud,
        objects=object_results,
    )


# ---------------------------------------------------------------------------
# 程序入口
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    cfg = load_batch_config(args.config)
    scene_indices = parse_scene_spec(args.scenes)

    results: List[SceneResult] = []
    for idx in scene_indices:
        try:
            scene = load_scene_definition(cfg, idx)
            result = process_scene(scene, cfg)
            results.append(result)
        except Exception as exc:  # noqa: BLE001
            print(f"❌ 场景 {idx} 失败：{exc}")

    if not results:
        raise SystemExit("所有场景均执行失败")

    print("\n================ 汇总 ================")
    for res in results:
        print(f"场景 {res.index}: session={res.session_dir}")
        if res.point_cloud:
            print(f"  scene cloud -> {res.point_cloud}")
        if res.combined_cloud:
            print(f"  combined cloud -> {res.combined_cloud}")
        for obj in res.objects:
            print(f"  物体 {obj.name}: mesh={obj.scaled_mesh}, pose={obj.pose_json}, video={obj.pose_video}")


if __name__ == "__main__":
    main()
