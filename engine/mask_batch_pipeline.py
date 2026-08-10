#!/usr/bin/env python3
"""
面向“单张图片 + 多个物体 mask”的 OnePoseviaGen 批处理入口。

核心流程：
    1) 将输入图片转换为短视频并复用 handle_video_upload 生成会话目录；
    2) 写入多物体 mask（支持 Trellis/Hi3DGen 遮挡开关），直接跳过交互式 SAM；
    3) 运行 SpatialTrackerV2 + VGGT 获得深度 / intrinsics / extrinsics；
    4) 为每个物体生成真尺度 mesh、pose 序列、渲染视频；
    5) 导出场景点云，并预留 register_objects_to_scene 接口供 TurboReg/FilterReg 接入。
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import trimesh
from PIL import Image

from app import (  # type: ignore
    VIDEO_FPS,
    estimate_depth_intrinsic,
    generate_3d,
    generate_final_mask,
    get_seed,
    handle_video_upload,
    mask_image,
    recover_true_scale,
)
from oneposeviagen.scripts.estimate_poses import estimate_poses
from oneposeviagen.scripts.render_normals import render_high_model_to_normal_video
from run_pipeline import _prepare_input_video  # type: ignore
from tools import export_combined_pointcloud as combined_tools


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class ObjectMask:
    """描述单个待生成目标。"""

    mask_path: Path
    name: str
    is_occluded: bool = False
    seed: Optional[int] = None


@dataclass
class GenerationConfig:
    """整体流程控制参数。"""

    sample_stride: int = 3
    grid_size: int = 50
    vo_points: int = 756
    processing_mode: str = "offline"
    seg_vis_fps: int = VIDEO_FPS
    ss_guidance: float = 7.5
    ss_steps: int = 12
    slat_guidance: float = 3.0
    slat_steps: int = 12
    default_seed: int = 0
    randomize_seed: bool = True
    depth_scene_step: int = 4
    scene_frame: int = -1


@dataclass
class ObjectResult:
    name: str
    object_dir: Path
    scaled_mesh: Path
    high_mesh: Path
    preview_video: Path
    pose_json: Path
    pose_video: Path


@dataclass
class MaskPipelineResult:
    session_dir: Path
    scene_point_cloud: Path
    tracker_depth_video: Path
    objects: List[ObjectResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _load_and_resize_mask(mask_path: Path, target_shape: Tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"无法读取 mask: {mask_path}")
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = (mask > 0).astype(np.uint8) * 255
    if mask.shape != target_shape:
        mask = cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask


def _write_mask_sequence(mask: np.ndarray, num_frames: int, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_paths: List[Path] = []
    for idx in range(num_frames):
        path = out_dir / f"{idx:06d}.png"
        cv2.imwrite(str(path), mask)
        mask_paths.append(path)
    return mask_paths


def _save_union_mask(union_mask: np.ndarray, temp_dir: Path, video_name: str) -> Path:
    mask_path = temp_dir / f"{video_name}.png"
    cv2.imwrite(str(mask_path), union_mask)
    return mask_path


def _load_session_paths(session_dir: Path) -> Tuple[List[Path], List[Path], Dict[int, List[List[float]]]]:
    rgb_dir = session_dir / "rgb"
    depth_dir = session_dir / "depth"
    rgb_names = sorted(rgb_dir.glob("*.jpg"))
    depth_names = sorted(depth_dir.glob("*.png"))
    if not rgb_names or not depth_names:
        raise FileNotFoundError(f"RGB/Depth 序列缺失，请检查 {session_dir}")
    intr_path = session_dir / "intrinsics.json"
    if not intr_path.exists():
        raise FileNotFoundError(f"未找到 intrinsics.json: {intr_path}")
    with open(intr_path, "r") as f:
        intr_dict = json.load(f)
    intrinsics = {int(k): v for k, v in intr_dict.items()}
    return rgb_names, depth_names, intrinsics


def _export_scene_point_cloud(session_dir: Path, step: int, scene_frame: int) -> Path:
    npz_path = session_dir / "results" / "result.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"未找到 VGGT result: {npz_path}")
    with np.load(npz_path) as data:
        depths = data["depths"]
        intrs = data["intrinsics"]
        extrs = data["extrinsics"]
    scene_pts = combined_tools.load_scene_points(depths, intrs, extrs, scene_frame, step)
    colors = np.tile(np.array([[150, 150, 150]], dtype=np.uint8), (len(scene_pts), 1))
    cloud = trimesh.points.PointCloud(scene_pts, colors=colors)
    output = session_dir / "scene_point_cloud.ply"
    cloud.export(output)
    return output.resolve()


# ---------------------------------------------------------------------------
# Pipeline 封装
# ---------------------------------------------------------------------------


class MaskBatchPipeline:
    """把完整流程封装为有序方法，便于脚本或外部模块直接调用。"""

    def __init__(self, image_path: Path, objects: Sequence[ObjectMask], config: GenerationConfig):
        if not objects:
            raise ValueError("object mask 列表为空，无法执行 pipeline。")
        self.image_path = image_path.resolve()
        self.objects = list(objects)
        self.config = config
        self.session_dir: Optional[Path] = None
        self.video_name: Optional[str] = None
        self.scene_point_cloud: Optional[Path] = None
        self.tracker_depth_video: Optional[Path] = None
        self._original_state: Optional[str] = None
        self._tmp_video_dir: Optional[Path] = None
        self._resized_masks: List[np.ndarray] = []
        self._rgb_names: List[Path] = []
        self._depth_names: List[Path] = []
        self._intrinsics: Dict[int, List[List[float]]] = {}
        self._object_results: List[ObjectResult] = []

    # ---------- main entry ----------

    def execute(self) -> MaskPipelineResult:
        try:
            self._prepare_session()
            self._prepare_masks()
            self._run_tracking()
            self._load_sequences()
            self._process_objects()
            self._export_scene()
        finally:
            self._cleanup_tmp_video()

        assert self.session_dir is not None
        assert self.scene_point_cloud is not None
        assert self.tracker_depth_video is not None
        return MaskPipelineResult(
            session_dir=self.session_dir,
            scene_point_cloud=self.scene_point_cloud,
            tracker_depth_video=self.tracker_depth_video,
            objects=self._object_results,
        )

    # ---------- stage implementations ----------

    def _prepare_session(self) -> None:
        video_path, tmp_video_dir = _prepare_input_video(self.image_path)
        self._tmp_video_dir = tmp_video_dir

        original_state, *_ = handle_video_upload(str(video_path), self.config.sample_stride)
        self._original_state = original_state

        frame_meta = json.loads(original_state)
        self.session_dir = Path(frame_meta["temp_dir"]).resolve()
        self.video_name = frame_meta["video_name"]

    def _prepare_masks(self) -> None:
        assert self.session_dir is not None
        sample_rgb = cv2.imread(str(self.session_dir / "rgb" / "000000.jpg"))
        if sample_rgb is None:
            raise FileNotFoundError("无法读取缓存 RGB 帧，handle_video_upload 是否成功？")
        target_shape = sample_rgb.shape[:2]

        union_mask = np.zeros(target_shape, dtype=np.uint8)
        self._resized_masks = []

        for obj in self.objects:
            mask = _load_and_resize_mask(obj.mask_path, target_shape)
            self._resized_masks.append(mask)
            union_mask = np.maximum(union_mask, mask)

        assert self.video_name is not None
        _save_union_mask(union_mask, self.session_dir, self.video_name)

    def _run_tracking(self) -> None:
        if self._original_state is None:
            raise RuntimeError("handle_video_upload 未执行，无法运行 tracker。")
        depth_video_path = estimate_depth_intrinsic(
            self.config.grid_size,
            self.config.vo_points,
            self.config.sample_stride,
            self._original_state,
            self.config.processing_mode,
        )
        if not depth_video_path:
            raise RuntimeError("深度估计失败，未生成深度视频。")
        self.tracker_depth_video = Path(depth_video_path).resolve()

    def _load_sequences(self) -> None:
        assert self.session_dir is not None
        self._rgb_names, self._depth_names, self._intrinsics = _load_session_paths(self.session_dir)

    def _process_objects(self) -> None:
        assert self.session_dir is not None
        num_frames = len(self._rgb_names)
        if num_frames == 0:
            raise RuntimeError("RGB 帧数量为 0，tracker 是否运行成功？")

        self._object_results = []
        for obj, mask in zip(self.objects, self._resized_masks):
            mask_dir = self.session_dir / "objects" / obj.name / "masks"
            mask_sequence = _write_mask_sequence(mask, num_frames, mask_dir)
            result = self._generate_object_assets(obj, mask_sequence)
            self._object_results.append(result)

    def _export_scene(self) -> None:
        assert self.session_dir is not None
        self.scene_point_cloud = _export_scene_point_cloud(
            self.session_dir, self.config.depth_scene_step, self.config.scene_frame
        )

    # ---------- helpers ----------

    def _generate_object_assets(self, obj: ObjectMask, mask_sequence: List[Path]) -> ObjectResult:
        assert self.session_dir is not None
        object_dir = self.session_dir / "objects" / obj.name
        object_dir.mkdir(parents=True, exist_ok=True)

        rgb_image = Image.open(self._rgb_names[0])
        depth_anchor = self._depth_names[0]
        intrinsic = self._intrinsics[0]
        mask_anchor = mask_sequence[0]

        if obj.is_occluded:
            final_mask = generate_final_mask(str(mask_anchor), str(depth_anchor), str(object_dir))
        else:
            mask_img = cv2.imread(str(mask_anchor), cv2.IMREAD_GRAYSCALE)
            final_mask_arr = np.ones_like(mask_img, dtype=np.uint8) * 255
            final_mask_arr[mask_img > 127] = 188
            final_mask = Image.fromarray(final_mask_arr)
            rgb_image = mask_image(str(self._rgb_names[0]), str(mask_anchor))

        final_mask_path = object_dir / "final_mask.png"
        final_mask.save(final_mask_path)

        seed = obj.seed if obj.seed is not None else self.config.default_seed
        seed = get_seed(self.config.randomize_seed, seed)

        preview_path, mesh_path, high_mesh_path = generate_3d(
            rgb_image,
            final_mask,
            str(object_dir),
            "obj",
            seed=seed,
            ss_guidance_strength=self.config.ss_guidance,
            ss_sampling_steps=self.config.ss_steps,
            slat_guidance_strength=self.config.slat_guidance,
            slat_sampling_steps=self.config.slat_steps,
            is_occluded=obj.is_occluded,
        )

        scaled_mesh_path, scale, _ = recover_true_scale(
            mesh_path,
            str(depth_anchor),
            intrinsic,
            str(self._rgb_names[0]),
            str(mask_anchor),
            str(object_dir),
        )

        high_mesh = trimesh.load(high_mesh_path)
        high_mesh.vertices *= scale
        high_mesh.export(high_mesh_path)

        pose_json, pose_video = self._estimate_object_pose(
            mask_sequence=mask_sequence,
            scaled_mesh_path=scaled_mesh_path,
            high_mesh_path=high_mesh_path,
            object_dir=object_dir,
        )

        return ObjectResult(
            name=obj.name,
            object_dir=object_dir.resolve(),
            scaled_mesh=Path(scaled_mesh_path).resolve(),
            high_mesh=Path(high_mesh_path).resolve(),
            preview_video=Path(preview_path).resolve(),
            pose_json=pose_json,
            pose_video=pose_video,
        )

    def _estimate_object_pose(
        self,
        mask_sequence: List[Path],
        scaled_mesh_path: str,
        high_mesh_path: str,
        object_dir: Path,
    ) -> Tuple[Path, Path]:
        assert self.session_dir is not None

        pose_dir = object_dir / "pose_result"
        debug_dir = object_dir / "pose_debug"
        pose_dir.mkdir(parents=True, exist_ok=True)
        debug_dir.mkdir(exist_ok=True)

        intr_list = [self._intrinsics[i] for i in range(len(self._rgb_names))]
        mask_list = [str(mask_sequence[min(i, len(mask_sequence) - 1)]) for i in range(len(self._rgb_names))]

        npz_path = self.session_dir / "results" / "result.npz"
        poses = estimate_poses(
            str(npz_path),
            [str(p) for p in self._rgb_names],
            [str(p) for p in self._depth_names],
            mask_list,
            intr_list,
            scaled_mesh_path,
            str(debug_dir),
            debug=0,
            est_refine_iter=5,
        )

        pose_json = pose_dir / "poses.json"
        with open(pose_json, "w") as f:
            json.dump({str(i): poses[i].tolist() for i in range(len(poses))}, f, indent=2)

        normal_video_path = pose_dir / "normal_video.mp4"
        render_high_model_to_normal_video(
            poses,
            [str(p) for p in self._rgb_names],
            intr_list,
            high_mesh_path,
            str(normal_video_path),
            fps=VIDEO_FPS,
            device="cuda",
        )

        return pose_json.resolve(), normal_video_path.resolve()

    def _cleanup_tmp_video(self) -> None:
        if self._tmp_video_dir is not None:
            shutil.rmtree(self._tmp_video_dir, ignore_errors=True)
            self._tmp_video_dir = None


# ---------------------------------------------------------------------------
# 注册接口占位
# ---------------------------------------------------------------------------


def register_objects_to_scene(scene_point_cloud: Path, object_meshes: Sequence[Path], method: str = "turboreg"):
    """
    TurboReg/FilterReg 的占位入口。
    scene_point_cloud: VGGT 导出的场景点云 PLY。
    object_meshes: 需对齐到场景的物体 mesh（通常选 scaled_mesh）。
    method: 'turboreg' / 'filterreg' / 自定义方式。
    """
    raise NotImplementedError(
        "register_objects_to_scene 仅为接口占位，请结合 Register/ 目录的实现填充具体逻辑。"
    )


# ---------------------------------------------------------------------------
# 外部 API / CLI
# ---------------------------------------------------------------------------


def run_from_masks(image_path: Path, objects: Sequence[ObjectMask], config: GenerationConfig) -> MaskPipelineResult:
    pipeline = MaskBatchPipeline(image_path=image_path, objects=objects, config=config)
    return pipeline.execute()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="单张图片 + 多 mask 的 OnePoseviaGen 批处理入口")
    parser.add_argument("--image", type=Path, required=True, help="输入图片路径")
    parser.add_argument(
        "--mask",
        action="append",
        nargs=2,
        metavar=("MASK_PATH", "NAME"),
        help="物体 mask 与自定义名称，可重复多次",
        default=[],
    )
    parser.add_argument(
        "--occluded",
        action="append",
        nargs=1,
        metavar=("NAME",),
        help="把指定名称标记为遮挡目标，启用 Trellis/Amodal3R pipeline",
        default=[],
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.mask:
        raise SystemExit("至少需要一个 --mask MASK NAME")

    occluded_names = {item[0] for item in args.occluded}
    objects = [
        ObjectMask(mask_path=Path(mask_path), name=name, is_occluded=name in occluded_names)
        for mask_path, name in args.mask
    ]

    config = GenerationConfig()
    result = run_from_masks(Path(args.image), objects, config)

    print(f"[INFO] 会话目录: {result.session_dir}")
    print(f"[INFO] 场景点云: {result.scene_point_cloud}")
    print(f"[INFO] 深度视频: {result.tracker_depth_video}")
    for obj in result.objects:
        print(f"[OBJ] {obj.name}")
        print(f"    scaled_mesh : {obj.scaled_mesh}")
        print(f"    high_mesh   : {obj.high_mesh}")
        print(f"    pose_json   : {obj.pose_json}")
        print(f"    pose_video  : {obj.pose_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
