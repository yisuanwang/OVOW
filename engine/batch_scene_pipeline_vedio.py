#!/usr/bin/env python3
"""
基于真实视频 + 每帧 mask 的批处理脚本（面向 data_curation_output/* 目录结构）。

相对 batch_scene_pipeline.py 的关键差异：
- 输入：直接使用场景目录中的 *.mp4（不再把单图循环成视频）
- Mask：支持从 object.masks_dir 读取 per-frame masks，并按 sample_stride 对齐到 session 帧序列
- Tracker mask：默认不使用 mask（全图取点），避免运动物体影响相机轨迹；可配置为仅 static 或 all objects 的 union

兼容数据目录示例：
  data_curation_output/scene4/
    000003.mp4
    scene.json
    motion/car/masks/frame_000000.png ...
    static/geometric_object/masks/frame_000024.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class VideoSceneObject:
    name: str
    masks_dir: Path
    category: str = ""
    is_occluded: bool = False
    seed: Optional[int] = None


@dataclass
class VideoSceneDefinition:
    index: int
    scene_dir: Path
    video_path: Path
    objects: List[VideoSceneObject]


@dataclass
class VideoBatchExtras:
    video_glob: str = "*.mp4"
    mask_glob: str = "frame_*.png"
    # none | static | all
    tracker_mask_mode: str = "none"
    export_combined_video: bool = True
    combined_video_alpha: float = 0.7
    combined_video_name: str = "scene_objects_normal_overlay.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch runner for OnePoseviaGen video scenes.")
    parser.add_argument("--config", type=Path, required=True, help="全局配置 JSON 路径")
    parser.add_argument("--scenes", type=str, required=True, help='要处理的场景范围，如 "1-3,5,8-10"')
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="只做输入/掩码对齐检查，不加载模型、不跑 tracker/3D（用于快速验证数据）",
    )
    return parser.parse_args()


def load_video_batch_config(path: Path, bsp_module: Any) -> Tuple[Any, VideoBatchExtras]:
    cfg = bsp_module.load_batch_config(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    extras = VideoBatchExtras(
        video_glob=str(data.get("video_glob", "*.mp4")),
        mask_glob=str(data.get("mask_glob", "frame_*.png")),
        tracker_mask_mode=str(data.get("tracker_mask_mode", "none")).strip().lower(),
        export_combined_video=bool(data.get("export_combined_video", True)),
        combined_video_alpha=float(data.get("combined_video_alpha", 0.7)),
        combined_video_name=str(data.get("combined_video_name", "scene_objects_normal_overlay.mp4")),
    )
    if extras.tracker_mask_mode not in {"none", "static", "all"}:
        raise ValueError(f"tracker_mask_mode 仅支持 none/static/all，当前为: {extras.tracker_mask_mode}")
    if not (0.0 <= extras.combined_video_alpha <= 1.0):
        raise ValueError(f"combined_video_alpha 需在 [0,1]，当前为: {extras.combined_video_alpha}")
    if not extras.combined_video_name.endswith(".mp4"):
        raise ValueError(f"combined_video_name 需以 .mp4 结尾，当前为: {extras.combined_video_name}")
    return cfg, extras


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


def format_scene_folder(scene_pattern: str, index: int) -> str:
    try:
        return scene_pattern.format(index)
    except Exception:
        return scene_pattern.format(index=index)


def format_scene_dir(input_root: Path, scene_pattern: str, index: int) -> Path:
    return input_root / format_scene_folder(scene_pattern, index)


def _video_frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    return n


def dry_run_check(config_path: Path, scenes_spec: str) -> None:
    """
    仅做数据检查：
    - scene.json / video / masks_dir 是否存在
    - masks 是否能按 sample_stride 对齐到抽帧后的帧序列
    """
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    input_root = Path(data["input_root"]).expanduser().resolve()
    scene_pattern = str(data.get("scene_pattern", "scene{}"))
    metadata_filename = str(data.get("metadata_filename", "scene.json"))
    video_glob = str(data.get("video_glob", "*.mp4"))
    mask_glob = str(data.get("mask_glob", "frame_*.png"))
    sample_stride = int(data.get("tracker", {}).get("sample_stride", 3))

    # 与 pipeline_core.MAX_FRAMES_OFFLINE 保持一致（避免必须 import 触发模型加载）
    max_frames_offline = 50

    print(f"📌 input_root={input_root}")
    print(f"📌 scene_pattern={scene_pattern}, metadata={metadata_filename}")
    print(f"📌 video_glob={video_glob}, mask_glob={mask_glob}")
    print(f"📌 sample_stride={sample_stride}, max_frames_offline={max_frames_offline}")

    for idx in parse_scene_spec(scenes_spec):
        scene_dir = format_scene_dir(input_root, scene_pattern, idx)
        print(f"\n[DryRun] scene {idx}: {scene_dir}")
        meta_path = scene_dir / metadata_filename
        if not meta_path.exists():
            print(f"  ❌ 缺少 {meta_path}")
            continue
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        try:
            video_path = _find_scene_video(scene_dir, video_glob)
        except Exception as exc:  # noqa: BLE001
            print(f"  ❌ 找视频失败: {exc}")
            continue

        try:
            raw_frames = _video_frame_count(video_path)
        except Exception as exc:  # noqa: BLE001
            print(f"  ❌ 读视频失败: {exc}")
            continue

        sampled_frames = min((raw_frames + sample_stride - 1) // sample_stride, max_frames_offline)
        print(f"  🎞️ video={video_path.name}, raw_frames={raw_frames}, sampled_frames={sampled_frames}")

        objects_raw = meta.get("objects", [])
        if not objects_raw:
            print("  ❌ objects 为空")
            continue

        for entry in objects_raw:
            name = entry.get("name") or entry.get("id")
            masks_dir_rel = entry.get("masks_dir") or entry.get("masks")
            if not name or not masks_dir_rel:
                print("  ❌ object 缺少 name/masks_dir")
                continue
            masks_dir = (scene_dir / str(masks_dir_rel)).resolve()
            if not masks_dir.exists():
                print(f"  ❌ {name}: masks_dir 不存在: {masks_dir}")
                continue
            try:
                seq = build_object_mask_sequence(masks_dir, mask_glob, sampled_frames, sample_stride)
            except Exception as exc:  # noqa: BLE001
                print(f"  ❌ {name}: mask 对齐失败: {exc}")
                continue
            unique = len({p.name for p in seq})
            print(f"  ✅ {name}: masks={len(list(masks_dir.glob(mask_glob)))}, aligned={len(seq)}, unique={unique}")


def _find_scene_video(scene_dir: Path, video_glob: str) -> Path:
    videos = sorted(scene_dir.glob(video_glob))
    if not videos:
        raise FileNotFoundError(f"未在 {scene_dir} 找到视频文件（glob={video_glob}）")
    if len(videos) == 1:
        return videos[0].resolve()
    # 多个视频时默认取文件最大的那个，避免拿到预览/裁剪版本
    return max(videos, key=lambda p: p.stat().st_size).resolve()


def load_scene_definition(cfg: Any, extras: VideoBatchExtras, index: int, bsp_module: Any) -> VideoSceneDefinition:
    scene_dir = bsp_module.format_scene_dir(cfg, index)
    if not scene_dir.exists():
        raise FileNotFoundError(f"场景目录不存在: {scene_dir}")
    meta_path = scene_dir / cfg.metadata_filename
    if not meta_path.exists():
        raise FileNotFoundError(f"场景缺少元数据文件: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    video_path = _find_scene_video(scene_dir, extras.video_glob)

    objects_raw = meta.get("objects", [])
    if not objects_raw:
        raise ValueError(f"{scene_dir} 中 objects 列表为空")

    objects: List[VideoSceneObject] = []
    for entry in objects_raw:
        name = entry.get("name") or entry.get("id")
        masks_dir_rel = entry.get("masks_dir") or entry.get("masks")
        if not name or not masks_dir_rel:
            raise ValueError(f"{scene_dir} 中 object 配置缺少 name/masks_dir")
        masks_dir = (scene_dir / str(masks_dir_rel)).resolve()
        if not masks_dir.exists():
            raise FileNotFoundError(f"masks_dir 不存在: {masks_dir}")
        objects.append(
            VideoSceneObject(
                name=str(name),
                masks_dir=masks_dir,
                category=str(entry.get("category", "")),
                is_occluded=bool(entry.get("is_occluded", False)),
                seed=entry.get("seed"),
            )
        )

    return VideoSceneDefinition(index=index, scene_dir=scene_dir, video_path=video_path, objects=objects)


def _parse_mask_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    if stem.startswith("frame_"):
        stem = stem[len("frame_") :]
    try:
        return int(stem)
    except Exception:
        return None


def _pick_nearest_frame(target: int, frames: Sequence[int]) -> int:
    # frames 已排序
    import bisect

    if not frames:
        raise ValueError("frames 为空")
    pos = bisect.bisect_left(frames, target)
    cand: List[int] = []
    if pos < len(frames):
        cand.append(frames[pos])
    if pos > 0:
        cand.append(frames[pos - 1])
    return min(cand, key=lambda x: abs(x - target))


def build_object_mask_sequence(
    masks_dir: Path, mask_glob: str, num_frames: int, sample_stride: int
) -> List[Path]:
    files = sorted(masks_dir.glob(mask_glob))
    mapping: Dict[int, Path] = {}
    for p in files:
        fid = _parse_mask_frame_id(p)
        if fid is None:
            continue
        mapping[int(fid)] = p
    if not mapping:
        raise FileNotFoundError(f"{masks_dir} 中没有可用 mask（glob={mask_glob}）")
    frame_ids = sorted(mapping.keys())
    seq: List[Path] = []
    for i in range(num_frames):
        target = int(i * sample_stride)
        nearest = _pick_nearest_frame(target, frame_ids)
        seq.append(mapping[nearest].resolve())
    return seq


def maybe_write_tracker_union_mask(
    session_dir: Path,
    video_name: str,
    objects: Sequence[VideoSceneObject],
    object_mask_sequences: Dict[str, List[Path]],
    mode: str,
) -> Optional[Path]:
    if mode == "none":
        return None

    rgb0 = session_dir / "rgb" / "000000.jpg"
    frame = cv2.imread(str(rgb0))
    if frame is None:
        raise FileNotFoundError(f"无法读取参考帧: {rgb0}")
    h, w = frame.shape[:2]

    include_names: List[str] = []
    for obj in objects:
        if mode == "all":
            include_names.append(obj.name)
        elif mode == "static" and obj.category == "static":
            include_names.append(obj.name)

    if not include_names:
        return None

    union_mask = np.zeros((h, w), dtype=np.uint8)
    for name in include_names:
        seq = object_mask_sequences.get(name, [])
        for p in seq:
            mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            union_mask = np.maximum(union_mask, (mask > 0).astype(np.uint8) * 255)

    out_path = session_dir / f"{video_name}.png"
    cv2.imwrite(str(out_path), union_mask)
    return out_path


def _load_pose_sequence(pose_json: Path, num_frames: int) -> List[np.ndarray]:
    with pose_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"pose_json 格式不合法或为空: {pose_json}")

    pose_map: Dict[int, np.ndarray] = {}
    for k, v in data.items():
        try:
            idx = int(k)
        except Exception:
            continue
        pose_map[idx] = np.asarray(v, dtype=np.float32)
    if not pose_map:
        raise ValueError(f"pose_json 未解析到任何帧: {pose_json}")

    available = sorted(pose_map.keys())
    seq: List[np.ndarray] = []
    for i in range(num_frames):
        if i in pose_map:
            seq.append(pose_map[i])
            continue
        nearest = min(available, key=lambda x: abs(x - i))
        seq.append(pose_map[nearest])
    return seq


def render_scene_objects_normal_overlay_video(
    session_dir: Path,
    rgb_paths: Sequence[Path],
    intrinsics: Sequence[List[float]],
    object_results: Sequence[Any],
    bsp_module: Any,
    output_name: str,
    alpha: float = 0.7,
) -> Optional[Path]:
    """
    生成“所有物体叠加在同一个视频”的可视化：
    - 每帧对每个物体用 nvdiffrast 渲染 normal map（基于 poses.json + high mesh）
    - 用 objects/<name>/masks/000000.png... 作为可见区域 mask
    - 多物体重叠时用渲染 depth 做简单 z-buffer 选择前景
    """
    if not object_results:
        return None
    if not rgb_paths:
        return None

    fps = int(getattr(bsp_module, "VIDEO_FPS", 10))
    output_path = (session_dir / output_name).resolve()
    raw_path = output_path.with_name(f"{output_path.stem}_raw.mp4")

    import torch  # type: ignore
    import trimesh  # type: ignore
    import nvdiffrast.torch as dr  # type: ignore
    from oneposeviagen.fpose.fpose.Utils import make_mesh_tensors, nvdiffrast_render  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，无法渲染总视频（需要 nvdiffrast + GPU）")

    # 预加载每个物体的 mesh_tensors / poses
    objects: List[Dict[str, Any]] = []
    num_frames = len(rgb_paths)
    for obj in object_results:
        try:
            pose_seq = _load_pose_sequence(Path(obj.pose_json), num_frames)
            mesh = trimesh.load(obj.high_mesh, force="mesh")
            mesh_tensors = make_mesh_tensors(mesh, device="cuda")
            mask_dir = Path(obj.object_dir) / "masks"
            objects.append(
                {
                    "name": getattr(obj, "name", str(mask_dir.parent.name)),
                    "pose_seq": pose_seq,
                    "mesh_tensors": mesh_tensors,
                    "mask_dir": mask_dir,
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"   ⚠️ 跳过物体 {getattr(obj, 'name', '')}（渲染准备失败）：{exc}")
            continue

    if not objects:
        return None

    glctx = dr.RasterizeCudaContext()

    # 初始化 writer
    first = cv2.imread(str(rgb_paths[0]))
    if first is None:
        raise FileNotFoundError(f"无法读取 RGB: {rgb_paths[0]}")
    height, width = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_path), fourcc, fps, (width, height))

    try:
        for i, rgb_path in enumerate(rgb_paths):
            rgb = cv2.imread(str(rgb_path))
            if rgb is None:
                raise FileNotFoundError(f"无法读取 RGB: {rgb_path}")
            H, W = rgb.shape[:2]
            if (H, W) != (height, width):
                # 保险：若尺寸变化，以首帧为准直接 resize
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                H, W = height, width

            zbuf = np.full((H, W), np.inf, dtype=np.float32)
            nbuf = np.zeros((H, W, 3), dtype=np.uint8)
            K = np.asarray(intrinsics[i], dtype=np.float32)

            for obj in objects:
                pose = np.asarray(obj["pose_seq"][i], dtype=np.float32)
                pose_t = torch.tensor(pose, dtype=torch.float32, device="cuda").unsqueeze(0)

                _, depth_t, normal_t = nvdiffrast_render(
                    K=K,
                    H=H,
                    W=W,
                    ob_in_cams=pose_t,
                    glctx=glctx,
                    context="cuda",
                    get_normal=True,
                    mesh_tensors=obj["mesh_tensors"],
                    mesh=None,
                    projection_mat=None,
                    bbox2d=None,
                    output_size=(H, W),
                    use_light=False,
                )

                if normal_t is None:
                    continue

                depth = depth_t[0].detach().float().cpu().numpy()
                normal = normal_t[0].detach().float().cpu().numpy()
                normal = (-normal + 1.0) / 2.0
                normal = (normal * 255.0).clip(0, 255).astype(np.uint8)

                mask_path = obj["mask_dir"] / f"{i:06d}.png"
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue
                if mask.shape != (H, W):
                    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

                valid = (mask > 0) & (depth > 1e-6)
                if not np.any(valid):
                    continue
                update = valid & (depth < zbuf)
                if not np.any(update):
                    continue
                zbuf[update] = depth[update]
                nbuf[update] = normal[update]

            out = rgb.copy()
            region = np.isfinite(zbuf)
            if np.any(region):
                out_region = (alpha * nbuf[region].astype(np.float32) + (1.0 - alpha) * rgb[region].astype(np.float32)).astype(
                    np.uint8
                )
                out[region] = out_region

            writer.write(out)
    finally:
        writer.release()

    try:
        bsp_module.convert_video_to_mp4(str(raw_path), str(output_path))
        raw_path.unlink(missing_ok=True)
    except Exception:
        # 保留 raw_path 便于排查 ffmpeg 问题
        return raw_path

    return output_path


def process_scene(scene: VideoSceneDefinition, cfg: Any, extras: VideoBatchExtras, run_root: Path, bsp_module: Any) -> Any:
    print(f"\n🚀 开始处理场景 {scene.index} ({scene.scene_dir})")

    state = bsp_module.prepare_session_from_video(str(scene.video_path), cfg.tracker.sample_stride)

    import shutil

    session_dir = Path(state.temp_dir).resolve()
    scene_folder_rel = Path(bsp_module.format_scene_folder(cfg, scene.index))
    final_session_dir = (run_root / scene_folder_rel).resolve()
    if final_session_dir.exists():
        shutil.rmtree(final_session_dir)
    final_session_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(session_dir), str(final_session_dir))
    session_dir = final_session_dir
    state.temp_dir = str(session_dir)
    video_name = state.video_name

    # 对齐 mask 序列（按采样后的 rgb 帧数）
    rgb_paths = bsp_module.list_ordered_frames(session_dir / "rgb", "jpg")
    num_frames = len(rgb_paths)
    object_mask_sequences: Dict[str, List[Path]] = {}
    for obj in scene.objects:
        object_mask_sequences[obj.name] = build_object_mask_sequence(
            obj.masks_dir, extras.mask_glob, num_frames, cfg.tracker.sample_stride
        )

    tracker_mask_path = maybe_write_tracker_union_mask(
        session_dir, video_name, scene.objects, object_mask_sequences, extras.tracker_mask_mode
    )
    if tracker_mask_path:
        print(f"   🧩 tracker union mask: {tracker_mask_path}")
    else:
        print("   🧩 tracker union mask: (none, use full frame)")

    bsp_module.run_tracker_if_needed(state, cfg)
    rgb_paths, depth_paths, intrinsics = bsp_module.load_session_sequences(session_dir)

    object_results: List[Any] = []
    object_errors: List[Tuple[str, str]] = []
    for obj in scene.objects:
        try:
            masks = object_mask_sequences[obj.name]
            scene_obj = bsp_module.SceneObject(
                name=obj.name,
                mask_path=masks[0],
                is_occluded=obj.is_occluded,
                seed=obj.seed,
            )
            result = bsp_module.process_object(
                scene_obj,
                masks,
                scene.scene_dir,
                session_dir,
                rgb_paths,
                depth_paths,
                intrinsics,
                cfg.generation,
                cfg.scale,
            )
            object_results.append(result)
            print(f"   ✅ 物体 {obj.name} 完成，结果目录：{result.object_dir}")
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            object_errors.append((obj.name, err_msg))
            print(f"   ❌ 物体 {obj.name} 失败：{err_msg}")

    if extras.export_combined_video and object_results:
        try:
            out_video = render_scene_objects_normal_overlay_video(
                session_dir=session_dir,
                rgb_paths=rgb_paths,
                intrinsics=intrinsics,
                object_results=object_results,
                bsp_module=bsp_module,
                output_name=extras.combined_video_name,
                alpha=float(extras.combined_video_alpha),
            )
            if out_video:
                print(f"   🎬 总视频导出：{out_video}")
        except Exception as exc:  # noqa: BLE001
            print(f"   ⚠️ 总视频导出失败：{exc}")

    point_cloud = bsp_module.export_scene_point_cloud(session_dir, cfg.generation)
    if point_cloud:
        print(f"   📁 场景点云导出：{point_cloud}")
    combined_cloud = bsp_module.export_scene_objects_combined(
        session_dir, point_cloud, object_results, cfg.generation
    )
    if combined_cloud:
        print(f"   🌈 场景与物体合成点云：{combined_cloud}")

    if object_errors:
        print("   ⚠️ 以下物体失败：")
        for name, msg in object_errors:
            print(f"      - {name}: {msg}")

    return bsp_module.SceneResult(
        index=scene.index,
        session_dir=session_dir,
        point_cloud=point_cloud,
        combined_cloud=combined_cloud,
        objects=object_results,
        failed_objects=object_errors,
    )


def main() -> None:
    args = parse_args()
    if args.dry_run:
        dry_run_check(args.config, args.scenes)
        return

    import batch_scene_pipeline as bsp

    cfg, extras = load_video_batch_config(args.config, bsp)
    scene_indices = bsp.parse_scene_spec(args.scenes)

    bsp._install_foundationpose_register_timer()

    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = Path("temp_local") / f"batch_video_run_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)
    print(f"📁 批处理输出目录: {run_root}")

    results: List[Any] = []
    for idx in scene_indices:
        try:
            scene = load_scene_definition(cfg, extras, idx, bsp)
            result = process_scene(scene, cfg, extras, run_root, bsp)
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
