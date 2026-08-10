#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh

# Ensure local modules are importable
import sys
_ROOT = Path(__file__).resolve().parents[1]  # OnePoseviaGen
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_FPOSE = _ROOT / "oneposeviagen" / "fpose"
if _FPOSE.exists() and str(_FPOSE) not in sys.path:
    sys.path.insert(0, str(_FPOSE))

from oneposeviagen.scripts.render_normals import render_high_model_to_normal_video
from oneposeviagen.fpose.fpose.Utils import nvdiffrast_render, make_mesh_tensors
from fpose.estimater import (FoundationPose, ScorePredictor, PoseRefinePredictor,
                              get_cached_scorer, get_cached_refiner)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deform object scale+pose pipeline (post Motion324).")
    parser.add_argument("--run-dir", type=Path, required=True, help="OPG run dir (video_pipeline_*/<NAME>)")
    parser.add_argument("--mask-summary", type=Path, required=True, help="mask summary json")
    parser.add_argument("--object-name", type=str, required=True, help="deform object name")
    parser.add_argument("--motion-output-root", type=Path, required=True, help="motion324 output root")
    parser.add_argument("--manifest", type=Path, default=None, help="motion324 manifest.json")
    parser.add_argument("--anim-path", type=Path, default=None, help="motion324 animation file (fbx/glb)")
    parser.add_argument("--ref-mesh", type=Path, default=None, help="motion324 reference mesh")
    parser.add_argument(
        "--pose-mode",
        type=str,
        choices=("ref", "frame_mesh", "single_track", "frame_track"),
        default="ref",
        help="ref=single scaled_ref_mesh; frame_mesh=per-frame register; single_track=register once + track_all; "
        "frame_track=per-frame mesh + temporal refine + quality gate",
    )
    parser.add_argument("--frame-step", type=int, default=1, help="frame step for pose estimation")
    parser.add_argument(
        "--mask-stride",
        type=int,
        default=1,
        help="Mask frame stride relative to run frames. E.g. 3 means run frame f uses mask frame ~3*f",
    )
    parser.add_argument("--min-mask-pix", type=int, default=50, help="min mask pixels to run pose")
    parser.add_argument(
        "--track-anchor-frame",
        type=int,
        default=-1,
        help="Anchor run-frame id for single_track mode; <0 selects max-mask frame automatically",
    )
    parser.add_argument("--iter", type=int, default=5, help="FoundationPose refinement iterations")
    parser.add_argument("--blender-bin", type=Path, default=Path("@BLENDER_BIN@"))
    parser.add_argument("--blender-lib", type=Path, default=Path("@BLENDER_LIB@"))
    parser.add_argument("--force-scale", action="store_true", help="force recompute scale")
    parser.add_argument("--force-poses", action="store_true", help="force recompute poses")
    parser.add_argument("--render-video", action="store_true", help="render normal overlay video")
    parser.add_argument(
        "--export-video-frames",
        action="store_true",
        help="export pose preview frames to pose_result/normal_video_frames",
    )
    parser.add_argument("--fps", type=float, default=None, help="override fps")
    return parser.parse_args()


def _load_summary(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text())


def _find_mask_dir(summary: Dict[str, object], obj_name: str) -> Path:
    mask_root = Path(str(summary.get("mask_root", "")))
    for obj in summary.get("objects", []):
        if not isinstance(obj, dict):
            continue
        if str(obj.get("name", "")) != obj_name:
            continue
        mdir_raw = str(obj.get("masks_dir", "") or "").strip()
        mdir = Path(mdir_raw) if mdir_raw else Path("")
        if not mdir_raw or mdir_raw == "." or not mdir.exists():
            mdir = mask_root / obj_name
        if not mdir.exists():
            raise FileNotFoundError(f"Mask dir not found for {obj_name}: {mdir}")
        return mdir
    raise ValueError(f"Object {obj_name} not found in mask summary")


def _load_manifest(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text())


def _load_npz(run_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)
    data = np.load(result_npz)
    return data["video"], data["depths"], data["intrinsics"], data["extrinsics"]


def _parse_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    if stem.startswith("frame_"):
        stem = stem[len("frame_") :]
    try:
        return int(stem)
    except Exception:
        return None


def _pick_nearest_frame(target: int, frames: List[int]) -> int:
    if not frames:
        raise ValueError("Empty frame list")
    return min(frames, key=lambda x: abs(x - target))


def _build_frame_map(root: Path, glob_pat: str) -> Dict[int, Path]:
    mapping: Dict[int, Path] = {}
    for p in sorted(root.glob(glob_pat)):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        mapping[int(fid)] = p
    return mapping


def _load_mask_aligned(
    mask_map: Dict[int, Path],
    mask_ids: List[int],
    run_frame_id: int,
    mask_stride: int,
    shape: Tuple[int, int],
) -> Tuple[np.ndarray, int]:
    target = int(run_frame_id * max(1, int(mask_stride)))
    use_id = target if target in mask_map else _pick_nearest_frame(target, mask_ids)
    mask_path = mask_map[use_id]
    if not mask_path.exists():
        return np.zeros(shape, dtype=np.uint8), use_id
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros(shape, dtype=np.uint8), use_id
    if mask.shape[0] != shape[0] or mask.shape[1] != shape[1]:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask, use_id


def _to_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3 and frame.shape[0] == 3:
        frame = np.transpose(frame, (1, 2, 0))
    if frame.max() <= 1.5:
        frame = (frame * 255.0).clip(0, 255)
    return frame.astype(np.uint8)


def _fill_missing(poses: Dict[int, np.ndarray], num_frames: int) -> Dict[int, np.ndarray]:
    if not poses:
        return {i: np.eye(4, dtype=np.float32) for i in range(num_frames)}
    frame_ids = sorted(poses.keys())
    filled: Dict[int, np.ndarray] = {}
    for i in range(num_frames):
        if i in poses:
            filled[i] = poses[i]
        else:
            nearest = min(frame_ids, key=lambda x: abs(x - i))
            filled[i] = poses[nearest]
    return filled


def _mesh_from_path(path: Path) -> trimesh.Trimesh:
    # Keep original vertex/face indexing (especially for deform mesh sequences).
    mesh = trimesh.load(str(path), force="mesh", process=False, maintain_order=True)
    if isinstance(mesh, trimesh.Scene):
        geos = [g for g in mesh.geometry.values()]
        mesh = trimesh.util.concatenate(geos)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    if mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.rezero()
        mesh.compute_vertex_normals()
    return mesh


def _mesh_diag(mesh: trimesh.Trimesh) -> float:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    if verts.size == 0:
        return 0.0
    extent = verts.max(axis=0) - verts.min(axis=0)
    return float(np.linalg.norm(extent))


def _normalize_mesh_frames_to_ref(
    mesh_frames_dir: Path,
    scaled_ref_mesh: Path,
    info_out: Optional[Path] = None,
    eps: float = 1e-4,
) -> float:
    mesh_paths = sorted(mesh_frames_dir.glob("frame_*.obj"))
    if not mesh_paths:
        raise FileNotFoundError(f"No mesh frames found in {mesh_frames_dir}")

    ref_mesh = _mesh_from_path(scaled_ref_mesh)
    ref_diag = _mesh_diag(ref_mesh)
    if ref_diag <= eps:
        raise RuntimeError(f"Invalid scaled ref mesh size: {scaled_ref_mesh}")

    sample_mesh = _mesh_from_path(mesh_paths[0])
    anim_diag = _mesh_diag(sample_mesh)
    if anim_diag <= eps:
        raise RuntimeError(f"Invalid animation mesh size: {mesh_paths[0]}")

    factor = float(ref_diag / anim_diag)
    applied = abs(factor - 1.0) > 1e-3
    if applied:
        for p in mesh_paths:
            mesh = _mesh_from_path(p)
            verts = np.asarray(mesh.vertices, dtype=np.float32) * factor
            mesh.vertices = verts
            mesh.export(p)

    payload = {
        "scaled_ref_mesh": str(scaled_ref_mesh),
        "mesh_frames_dir": str(mesh_frames_dir),
        "ref_diag": float(ref_diag),
        "anim_diag_before": float(anim_diag),
        "factor": float(factor),
        "applied": bool(applied),
        "num_mesh_frames": int(len(mesh_paths)),
    }
    if info_out is not None:
        info_out.write_text(json.dumps(payload, indent=2))

    msg = "applied" if applied else "skip"
    print(f"[mesh-scale] {mesh_frames_dir.name}: factor={factor:.6f} ({msg})")
    return factor


def _resolve_manifest_path(base: Path, value: Optional[Path]) -> Optional[Path]:
    if value is None:
        return None
    if value.exists():
        return value
    candidate = (base / value).resolve()
    if candidate.exists():
        return candidate
    return value


def _prefer_obj_mesh(path: Path) -> Path:
    """Prefer a .obj mesh when ref mesh is glb/fbx."""
    if path.suffix.lower() == ".obj" and path.exists():
        return path
    # Try common converted obj names in the same directory.
    if path.exists():
        cand_dir = path.parent
    else:
        cand_dir = path.parent
    candidates = list(cand_dir.glob("*.obj"))
    if not candidates:
        return path
    # Prefer "*converted.obj" or "*wo_remap_converted.obj"
    for key in ("wo_remap_converted.obj", "converted.obj"):
        for c in candidates:
            if c.name.endswith(key):
                return c
    return candidates[0]


def _run_recover_scale(args: argparse.Namespace, obj_root: Path) -> Path:
    scale_json = obj_root / "scale.json"
    if scale_json.exists() and not args.force_scale:
        return scale_json
    rds_argv = [
        "--run-dir", str(args.run_dir),
        "--mask-summary", str(args.mask_summary),
        "--object-name", args.object_name,
        "--mask-stride", str(max(1, int(args.mask_stride))),
        "--ref-mesh", str(args.ref_mesh),
        "--output-dir", str(obj_root),
    ]
    # OPG_ROMAV2_INPROC=1(常驻/进程内 romav2):scale 恢复也进程内跑,复用已驻留的
    # romav2/FoundationPose,避免子进程冷加载(否则每个 deform 对象重载 ~35s)。
    if os.environ.get("OPG_ROMAV2_INPROC", "0") == "1":
        import recover_deform_scale as _rds
        _old = sys.argv
        try:
            sys.argv = ["recover_deform_scale.py"] + rds_argv
            _rds.run(_rds.parse_args())
        finally:
            sys.argv = _old
    else:
        subprocess.check_call(
            [str(Path(sys.executable)), str(_ROOT / "tools" / "recover_deform_scale.py")] + rds_argv)
    return scale_json


def _read_scale(scale_json: Path) -> float:
    data = json.loads(scale_json.read_text())
    return float(data.get("scale", 1.0))


def _export_mesh_frames(anim_path: Path, out_dir: Path, frame_count: int, frame_step: int, scale: float,
                        blender_bin: Path, blender_lib: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(blender_bin), "-b", "-P", str(_ROOT / "tools" / "blender_export_mesh_frames.py"), "--",
        "--input", str(anim_path),
        "--output-dir", str(out_dir),
        "--frame-count", str(frame_count),
        "--frame-step", str(frame_step),
        "--scale", str(scale),
    ]
    env = dict(**os.environ)
    env["LD_LIBRARY_PATH"] = f"{blender_lib}:{env.get('LD_LIBRARY_PATH','')}"
    subprocess.check_call(cmd, env=env)


def _render_fixed_mesh_video(poses: List[np.ndarray], rgb_paths: List[Path], intr_list: List[np.ndarray],
                             mesh_path: Path, output: Path, fps: float) -> None:
    render_high_model_to_normal_video(
        poses,
        [str(p) for p in rgb_paths],
        intr_list,
        str(mesh_path),
        str(output),
        fps=fps,
        device="cuda",
    )


def _render_mesh_sequence_video(poses: List[np.ndarray], rgb_paths: List[Path], intr_list: List[np.ndarray],
                                mesh_paths: List[Path], output: Path, fps: float) -> None:
    import torch
    video_frames = []
    glctx = None
    for i, pose in enumerate(poses):
        mesh = _mesh_from_path(mesh_paths[i])
        mesh_tensors = make_mesh_tensors(mesh, device="cuda")
        rgb = cv2.imread(str(rgb_paths[i]))
        H, W = rgb.shape[:2]
        K = np.asarray(intr_list[i])
        pose_tensor = torch.tensor(pose, dtype=torch.float32, device="cuda").unsqueeze(0)
        _, _, normal_map = nvdiffrast_render(
            K=K, H=H, W=W,
            ob_in_cams=pose_tensor,
            glctx=glctx,
            context="cuda",
            get_normal=True,
            mesh_tensors=mesh_tensors,
            mesh=None,
            projection_mat=None,
            bbox2d=None,
            output_size=(H, W),
            use_light=False,
        )
        normal_map = normal_map[0].detach().cpu().numpy()
        normal_map = (-normal_map + 1.0) / 2.0
        normal_map = (normal_map * 255).astype(np.uint8)
        overlay = cv2.addWeighted(normal_map, 0.7, rgb, 0.3, 0)
        video_frames.append(overlay)

    height, width, _ = video_frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))
    for frame in video_frames:
        writer.write(frame)
    writer.release()


def _resolve_ffmpeg_bin() -> Optional[str]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg  # type: ignore
    except Exception:
        return None
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _transcode_h264(input_path: Path, output_path: Path) -> bool:
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if ffmpeg_bin is None:
        print(f"[Warn] ffmpeg unavailable; keep original mp4v file: {input_path}")
        return False

    tmp_out = output_path.with_name(output_path.stem + "_h264_tmp.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(tmp_out),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tmp_out.replace(output_path)
        return True
    except Exception as ex:
        print(f"[Warn] h264 transcode failed ({input_path}): {ex}")
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False


def _export_video_frames(video_path: Path, frames_dir: Path) -> int:
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    frames_dir.mkdir(parents=True, exist_ok=True)
    for stale in frames_dir.glob("frame_*.png"):
        stale.unlink(missing_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for frame export: {video_path}")

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_path = frames_dir / f"frame_{frame_idx:06d}.png"
        if not cv2.imwrite(str(frame_path), frame):
            cap.release()
            raise RuntimeError(f"Failed to write frame image: {frame_path}")
        frame_idx += 1

    cap.release()
    if frame_idx <= 0:
        raise RuntimeError(f"No frames exported from video: {video_path}")
    return frame_idx


def run_deform(args) -> None:
    """可被常驻服务进程内调用(模型已载好)。args 为 parse_args() 的 Namespace。"""
    run_dir = args.run_dir
    name = run_dir.name
    obj_root = args.motion_output_root / name / args.object_name
    obj_root.mkdir(parents=True, exist_ok=True)

    manifest = args.manifest or (args.motion_output_root / name / "manifest.json")
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    manifest_data = _load_manifest(manifest)
    if args.anim_path is None or args.ref_mesh is None:
        for obj in manifest_data.get("objects", []):
            if obj.get("name") == args.object_name:
                # 外部逐帧网格 manifest 的 animation 为 None,不可 Path(None)
                if args.anim_path is None and obj.get("animation") is not None:
                    args.anim_path = Path(obj.get("animation"))
                if args.ref_mesh is None and obj.get("ref_mesh") is not None:
                    args.ref_mesh = Path(obj.get("ref_mesh"))
                break
    args.anim_path = _resolve_manifest_path(manifest.parent, args.anim_path)
    args.ref_mesh = _resolve_manifest_path(manifest.parent, args.ref_mesh)
    if args.ref_mesh is not None:
        args.ref_mesh = _prefer_obj_mesh(args.ref_mesh)
    # 外部逐帧网格分支:逐帧网格已外部提供(无 Motion324 animation),anim_path 可缺
    _mesh_frames_provided = os.environ.get("OPG_DEFORM_MESH_FRAMES_PROVIDED", "0") == "1"
    if args.ref_mesh is None or (args.anim_path is None and not _mesh_frames_provided):
        raise RuntimeError("Missing anim_path or ref_mesh for deform object")

    # 1) scale recovery
    scale_json = _run_recover_scale(args, obj_root)
    scale_val = _read_scale(scale_json)
    scaled_ref = obj_root / "scaled_ref_mesh.obj"
    if not scaled_ref.exists():
        raise FileNotFoundError(scaled_ref)

    # 2) pose estimation
    video, depths, intrinsics, extrinsics = _load_npz(run_dir)
    num_frames = video.shape[0]
    summary = _load_summary(args.mask_summary)
    mask_dir = _find_mask_dir(summary, args.object_name)
    mask_map = _build_frame_map(mask_dir, "frame_*.png")
    if not mask_map:
        raise FileNotFoundError(f"No masks found under {mask_dir}")
    mask_ids = sorted(mask_map.keys())
    mask_stride = max(1, int(args.mask_stride))
    H, W = depths.shape[1], depths.shape[2]

    poses_cam_path = obj_root / "poses_fp_cam.json"
    poses_world_path = obj_root / "poses_fp_world.json"
    poses_cam: Dict[int, np.ndarray] = {}
    if poses_cam_path.exists() and poses_world_path.exists() and not args.force_poses:
        poses_cam = {int(k): np.asarray(v, dtype=np.float32) for k, v in json.loads(poses_cam_path.read_text()).items()}
    else:
        poses_cam = {}
    if poses_cam:
        pass
    elif args.pose_mode == "ref":
        ref_mesh = _mesh_from_path(scaled_ref)
        est = FoundationPose(
            model_pts=ref_mesh.vertices,
            model_normals=ref_mesh.vertex_normals,
            mesh=ref_mesh,
            debug=0,
            debug_dir=str(obj_root / "pose_result"),
            export_mesh_path=False,
        )
        for f in range(0, num_frames, args.frame_step):
            mask, _ = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
            if int((mask > 0).sum()) < args.min_mask_pix:
                continue
            rgb = _to_bgr(video[f])
            depth = depths[f].astype(np.float32)
            K = intrinsics[f].astype(np.float32)
            pose_cam = est.register(K=K, rgb=rgb, depth=depth, ob_mask=(mask > 0), iteration=args.iter)
            poses_cam[f] = pose_cam.astype(np.float32)
    elif args.pose_mode == "frame_mesh":
        mesh_frames_dir = obj_root / "mesh_frames"
        # OPG_DEFORM_MESH_FRAMES_PROVIDED=1：外部已放好逐帧网格,
        # 跳过 blender 从 FBX 导出，直接用 mesh_frames/frame_*.obj。
        if (not mesh_frames_dir.exists() or args.force_poses) and os.environ.get("OPG_DEFORM_MESH_FRAMES_PROVIDED", "0") != "1":
            _export_mesh_frames(
                args.anim_path,
                mesh_frames_dir,
                num_frames,
                args.frame_step,
                scale_val,
                args.blender_bin,
                args.blender_lib,
            )
        _normalize_mesh_frames_to_ref(
            mesh_frames_dir=mesh_frames_dir,
            scaled_ref_mesh=scaled_ref,
            info_out=obj_root / "mesh_frames_scale_info.json",
        )
        mesh_map = _build_frame_map(mesh_frames_dir, "frame_*.obj")
        if not mesh_map:
            raise FileNotFoundError(f"No mesh frames found in {mesh_frames_dir}")
        mesh_ids = sorted(mesh_map.keys())
        scorer = get_cached_scorer()
        refiner = get_cached_refiner()
        for f in range(0, num_frames, args.frame_step):
            mf = f if f in mesh_map else _pick_nearest_frame(f, mesh_ids)
            mesh_path = mesh_map[mf]
            mesh = _mesh_from_path(mesh_path)
            est = FoundationPose(
                model_pts=mesh.vertices,
                model_normals=mesh.vertex_normals,
                mesh=mesh,
                scorer=scorer,
                refiner=refiner,
                debug=0,
                debug_dir=str(obj_root / "pose_result"),
                export_mesh_path=False,
            )
            mask, _ = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
            if int((mask > 0).sum()) < args.min_mask_pix:
                continue
            rgb = _to_bgr(video[f])
            depth = depths[f].astype(np.float32)
            K = intrinsics[f].astype(np.float32)
            pose_cam = est.register(K=K, rgb=rgb, depth=depth, ob_mask=(mask > 0), iteration=args.iter)
            poses_cam[f] = pose_cam.astype(np.float32)
    elif args.pose_mode == "frame_track":
        # 混合模式：每帧用当帧网格，从上一帧位姿出发只跑 refiner（时序接力）；
        # 质量门不过才全量 register（mask 门控 + 多假设选近邻旋转）；仍差则标记 invalid 由邻帧插值。
        import torch
        from scipy.spatial.transform import Rotation as _Rot
        from scipy.spatial.transform import Slerp as _Slerp

        mesh_frames_dir = obj_root / "mesh_frames"
        # OPG_DEFORM_MESH_FRAMES_PROVIDED=1：外部已放好逐帧网格,
        # 跳过 blender 从 FBX 导出，直接用 mesh_frames/frame_*.obj。
        if (not mesh_frames_dir.exists() or args.force_poses) and os.environ.get("OPG_DEFORM_MESH_FRAMES_PROVIDED", "0") != "1":
            _export_mesh_frames(
                args.anim_path,
                mesh_frames_dir,
                num_frames,
                args.frame_step,
                scale_val,
                args.blender_bin,
                args.blender_lib,
            )
        _normalize_mesh_frames_to_ref(
            mesh_frames_dir=mesh_frames_dir,
            scaled_ref_mesh=scaled_ref,
            info_out=obj_root / "mesh_frames_scale_info.json",
        )
        mesh_map = _build_frame_map(mesh_frames_dir, "frame_*.obj")
        if not mesh_map:
            raise FileNotFoundError(f"No mesh frames found in {mesh_frames_dir}")
        mesh_ids = sorted(mesh_map.keys())
        frame_candidates = list(range(0, num_frames, args.frame_step)) or [0]

        if args.track_anchor_frame >= 0:
            anchor_frame = int(max(0, min(num_frames - 1, args.track_anchor_frame)))
        else:
            anchor_frame = frame_candidates[0]
            best_area = -1
            for f in frame_candidates:
                mask, _ = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
                area = int((mask > 0).sum())
                if area > best_area:
                    best_area = area
                    anchor_frame = f

        SIL_OK = 0.30
        SIL_MIN = 0.12

        _est_holder: Dict[str, FoundationPose] = {}

        def _get_est() -> FoundationPose:
            # FoundationPose 仅作兜底（无 PnP 初始或轮廓搜索失败时），按需加载
            if "est" not in _est_holder:
                mf0 = anchor_frame if anchor_frame in mesh_map else _pick_nearest_frame(anchor_frame, mesh_ids)
                m0 = _mesh_from_path(mesh_map[mf0])
                _est_holder["est"] = FoundationPose(
                    model_pts=m0.vertices,
                    model_normals=m0.vertex_normals,
                    mesh=m0,
                    scorer=get_cached_scorer(),
                    refiner=get_cached_refiner(),
                    debug=0,
                    debug_dir=str(obj_root / "pose_result"),
                    export_mesh_path=False,
                )
            return _est_holder["est"]
        quality_by_frame: Dict[int, dict] = {}
        verts_by_frame: Dict[int, np.ndarray] = {}
        faces_by_frame: Dict[int, np.ndarray] = {}

        def _bbox_iou(pose, verts, K, mask_b):
            P = (pose[:3, :3] @ verts.T).T + pose[:3, 3]
            if (P[:, 2] <= 1e-6).all():
                return 0.0, 1e9
            uv = (K @ P.T).T
            uv = uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None)
            ys, xs = np.where(mask_b)
            if len(xs) == 0:
                return 0.0, 1e9
            pb = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
            mb = [xs.min(), ys.min(), xs.max(), ys.max()]
            ix1, iy1 = max(pb[0], mb[0]), max(pb[1], mb[1])
            ix2, iy2 = min(pb[2], mb[2]), min(pb[3], mb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            a1 = max(0.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            a2 = max(0.0, (mb[2] - mb[0]) * (mb[3] - mb[1]))
            iou = inter / max(a1 + a2 - inter, 1e-6)
            pc = uv.mean(0)
            mc = np.array([xs.mean(), ys.mean()])
            return float(iou), float(np.linalg.norm(pc - mc))

        DS = 4

        def _align_translation(pose, verts, K, mask_b, iters=3):
            T = pose.copy().astype(np.float64)
            ys, xs = np.where(mask_b)
            if len(xs) < 16:
                return pose, None
            mw, mh = float(xs.max() - xs.min()), float(ys.max() - ys.min())
            if mw <= 2 or mh <= 2:
                return pose, None
            mc = np.array([(xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0])
            fx, fy = float(K[0, 0]), float(K[1, 1])
            s_total = 1.0
            for _ in range(iters):
                P = (T[:3, :3] @ verts.T).T + T[:3, 3]
                uv = (K @ P.T).T
                uv = uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None)
                pw = float(uv[:, 0].max() - uv[:, 0].min())
                ph = float(uv[:, 1].max() - uv[:, 1].min())
                if pw <= 2 or ph <= 2:
                    return pose, None
                s = float(np.clip(np.sqrt((pw * ph) / (mw * mh)), 0.5, 2.0))
                # 整体缩放平移向量：投影方向不变，远近(尺寸)改变
                T[:3, 3] *= s
                s_total *= s
                P = (T[:3, :3] @ verts.T).T + T[:3, 3]
                uv = (K @ P.T).T
                uv = uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None)
                pc = np.array([
                    (uv[:, 0].min() + uv[:, 0].max()) / 2.0,
                    (uv[:, 1].min() + uv[:, 1].max()) / 2.0,
                ])
                Z = float(T[2, 3])
                T[0, 3] += (mc[0] - pc[0]) * Z / fx
                T[1, 3] += (mc[1] - pc[1]) * Z / fy
            return T.astype(np.float32), s_total

        def _sil_iou_lr(T, verts, faces, K, m_small):
            P = (T[:3, :3] @ verts.T).T + T[:3, 3]
            uv = (K @ P.T).T
            uv = uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None) / DS
            sil = np.zeros(m_small.shape, np.uint8)
            cv2.fillPoly(sil, [t for t in uv[faces].astype(np.int32)], 1)
            inter = int((sil & m_small).sum())
            union = int((sil | m_small).sum())
            return inter / max(union, 1)

        _frame_cache: Dict[int, tuple] = {}

        def _frame_data(f):
            if f not in _frame_cache:
                mf = f if f in mesh_map else _pick_nearest_frame(f, mesh_ids)
                mesh_f = _mesh_from_path(mesh_map[mf])
                verts = np.asarray(mesh_f.vertices)
                faces = np.asarray(mesh_f.faces)
                verts_by_frame[f] = verts
                faces_by_frame[f] = faces
                mask, _ = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
                mask_b = mask > 0
                m_small = cv2.resize(mask_b.astype(np.uint8), (W // DS, H // DS), interpolation=cv2.INTER_NEAREST)
                K = intrinsics[f].astype(np.float32)
                _frame_cache[f] = (mf, verts, faces, mask_b, m_small, K)
            return _frame_cache[f]

        def _sil_refine(f, T_in, span, step):
            """旋转局部搜索：每个候选重对齐平移，按低分辨率轮廓 IoU 取优（不使用深度）。
            返回 (best_T, best_iou, 全部候选[(iou,T),...])，供外观重排使用。"""
            mf, verts, faces, mask_b, m_small, K = _frame_data(f)
            T_base, s0 = _align_translation(T_in.astype(np.float32), verts, K, mask_b)
            if s0 is None:
                return T_in.astype(np.float32), -1.0, []
            best_T = T_base.astype(np.float32)
            best_i = _sil_iou_lr(best_T, verts, faces, K, m_small)
            cands = [(best_i, best_T)]
            R0 = T_base[:3, :3].copy()
            angles = np.arange(-span, span + 1e-6, step)
            for ax in angles:
                for ay in angles:
                    for az in angles:
                        if ax == 0 and ay == 0 and az == 0:
                            continue
                        dR = _Rot.from_euler('xyz', [ax, ay, az], degrees=True).as_matrix()
                        Tc = T_base.copy().astype(np.float64)
                        Tc[:3, :3] = dR @ R0
                        Tc, s = _align_translation(Tc.astype(np.float32), verts, K, mask_b)
                        if s is None:
                            continue
                        i = _sil_iou_lr(Tc, verts, faces, K, m_small)
                        cands.append((i, Tc.astype(np.float32)))
                        if i > best_i:
                            best_i, best_T = i, Tc.astype(np.float32)
            return best_T, best_i, cands

        # 外观重排：轮廓对倾斜不敏感（IoU 平台区歧义），用带纹理渲染与实拍在 mask 内做
        # 稠密 NCC 比较来消歧——明暗分布/部件位置随倾斜错开，且不依赖稀疏特征点（弱纹理也可用）。
        APP_RESCORE = True
        APP_TOPK = 6
        APP_SIL_TOL = 0.05
        _r3d: Dict[str, object] = {}

        def _appearance_scores(f, Ts):
            try:
                if "render" not in _r3d:
                    from oneposeviagen.locate.fit_object_scale import render_image as _ri
                    _r3d["render"] = _ri
                    mp = obj_root / "mid_files" / "scaled_mesh.obj"
                    _r3d["mesh"] = str(mp if mp.exists() else scaled_ref)
                mf, verts, faces, mask_b, m_small, K = _frame_data(f)
                fx = float(K[0, 0])
                fov = 2.0 * np.arctan(0.5 * W / fx)
                Trs = []
                for T in Ts:
                    Tr = np.eye(4, dtype=np.float64)
                    Tr[:3, :3] = np.linalg.inv(T[:3, :3].astype(np.float64))
                    Tr[3, :3] = T[:3, 3].astype(np.float64)
                    Tr[:, :2] = -Tr[:, :2]
                    Trs.append(Tr)
                colors, _ = _r3d["render"](_r3d["mesh"], np.stack(Trs), W, H, fov, "cuda")
                if colors.ndim == 3:
                    colors = colors[None]
                ys, xs = np.where(mask_b)
                x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                real = cv2.cvtColor(_to_bgr(video[f]), cv2.COLOR_BGR2GRAY)[y1:y2, x1:x2].astype(np.float32)
                real = cv2.resize(real, (128, 128))
                mk = cv2.resize(mask_b[y1:y2, x1:x2].astype(np.uint8), (128, 128)) > 0
                b = real[mk]
                out = []
                for c in colors:
                    g = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)[y1:y2, x1:x2].astype(np.float32)
                    g = cv2.resize(g, (128, 128))
                    a = g[mk]
                    if a.std() < 1e-3 or b.std() < 1e-3:
                        out.append(-1.0)
                        continue
                    out.append(float(np.corrcoef(a, b)[0, 1]))
                return out
            except Exception as ex:  # noqa: BLE001
                print(f"[frame_track] appearance scoring failed at frame {f}: {ex}")
                return None

        APP_MARGIN = 0.06      # 外观分至少领先轮廓第一名这么多才允许换人
        APP_ROT_PEN = 0.004    # 每偏离传播初始 1° 的外观分惩罚（旋转连续性）

        def _rot_deg_pair(a, b):
            R = a[:3, :3].T @ b[:3, :3]
            return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))

        def _app_rerank(f, best_T, best_i, cands, rec, T_init=None):
            """在轮廓近优候选内用外观消歧；保守策略：优势显著才推翻轮廓第一名，
            并惩罚偏离传播初始位姿的旋转（光照差异可能愚弄 NCC，连续性兜底）。"""
            if not APP_RESCORE or not cands:
                return best_T, best_i
            pool = [(i, T) for i, T in sorted(cands, key=lambda x: -x[0])[:APP_TOPK * 3]
                    if i >= best_i - APP_SIL_TOL][:APP_TOPK]
            if len(pool) < 2:
                return best_T, best_i
            scores = _appearance_scores(f, [T for _, T in pool])
            if scores is None:
                return best_T, best_i
            adj = []
            for s, (i, T) in zip(scores, pool):
                pen = APP_ROT_PEN * _rot_deg_pair(T, T_init) if T_init is not None else 0.0
                adj.append(float(s) - pen)
            j = int(np.argmax(adj))
            rec["app_score"] = round(float(scores[j]), 3)
            if j == 0 or adj[j] < adj[0] + APP_MARGIN:
                rec["app_rank_changed"] = False
                return pool[0][1], pool[0][0]
            rec["app_rank_changed"] = True
            return pool[j][1], pool[j][0]

        def _register_fallback(f, mask_b):
            """兜底：FoundationPose register（mask 门控输入），结果仍交给轮廓搜索评估。"""
            est = _get_est()
            mf, verts, faces, _, _, K = _frame_data(f)
            mesh_f = _mesh_from_path(mesh_map[mf])
            est.reset_object(model_pts=mesh_f.vertices, model_normals=mesh_f.vertex_normals, mesh=mesh_f)
            rgb = _to_bgr(video[f]).copy()
            depth = depths[f].astype(np.float32).copy()
            rgb[~mask_b] = 0
            depth[~mask_b] = 0
            return np.asarray(
                est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask_b, iteration=args.iter)
            ).reshape(4, 4)

        # 关键帧 PnP 矫正：轮廓对倾斜不敏感，离锚帧越远旋转会随机游走（eagle/恐龙后段歪掉的根因）。
        # 每隔 PNP_EVERY 帧：当前位姿渲染纹理参考网格 -> 特征匹配点对应 -> PnP(真实内参) 重解，
        # 内点数 + 轮廓 IoU 双重把关后接受，把漂移钉回点证据上。
        PNP_EVERY = 5
        _pnp_ctx: Dict[str, object] = {}

        def _pnp_keyframe_refine(f, T_cur):
            try:
                if "ready" not in _pnp_ctx:
                    from oneposeviagen.locate.fit_object_scale import render_image as _ri
                    from oneposeviagen.locate.fit_object_scale import project_2d_to_3d as _p23
                    from oneposeviagen.locate.match_pairs import image_pair_matching as _ipm
                    _pnp_ctx["render"] = _ri
                    _pnp_ctx["p23"] = _p23
                    _pnp_ctx["match"] = _ipm
                    mp = obj_root / "mid_files" / "scaled_mesh.obj"
                    _pnp_ctx["mesh_path"] = str(mp if mp.exists() else scaled_ref)
                    _pnp_ctx["ready"] = True
                mf, verts, faces, mask_b, m_small, K = _frame_data(f)
                fx = float(K[0, 0])
                fov = 2.0 * np.arctan(0.5 * W / fx)
                # OpenCV(mesh->cam) 位姿换算到 pytorch3d 渲染约定（同 fit_object_scale.estimate_pose）
                Tr = np.eye(4, dtype=np.float64)
                Tr[:3, :3] = np.linalg.inv(T_cur[:3, :3].astype(np.float64))
                Tr[3, :3] = T_cur[:3, 3].astype(np.float64)
                Tr[:, :2] = -Tr[:, :2]
                color, depth_r = _pnp_ctx["render"](_pnp_ctx["mesh_path"], Tr, W, H, fov, "cuda")
                color = color[0] if color.ndim == 4 else color
                gray_r = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
                real = _to_bgr(video[f]).copy()
                real[~mask_b] = 0
                gray_q = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)

                # 物体只占画面一小块：两边各自裁剪 bbox 并放大到 512 再匹配（同 scale 恢复的做法），
                # 否则匹配点太少。坐标随后映射回原图。
                def _crop_zoom(gray, bbox, size=512):
                    x1, y1, x2, y2 = bbox
                    crop = gray[y1:y2, x1:x2]
                    if crop.size == 0:
                        return None, None
                    s = size / max(crop.shape)
                    out = cv2.resize(crop, (int(round(crop.shape[1] * s)), int(round(crop.shape[0] * s))))
                    return out, (x1, y1, 1.0 / s)

                def _bbox_of(m, margin=0.12):
                    ys, xs = np.where(m > 0)
                    if len(xs) < 8:
                        return None
                    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
                    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
                    return (max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my))

                bb_q = _bbox_of(mask_b.astype(np.uint8))
                bb_r = _bbox_of((gray_r > 10).astype(np.uint8))
                if bb_q is None or bb_r is None:
                    return None, 0
                gq, back_q = _crop_zoom(gray_q, bb_q)
                gr, back_r = _crop_zoom(gray_r, bb_r)
                if gq is None or gr is None:
                    return None, 0
                out_tmp = obj_root / "pose_result" / "pnp_keyframes"
                out_tmp.mkdir(parents=True, exist_ok=True)
                _, match_result = _pnp_ctx["match"](
                    [gr], gq, str(out_tmp), resize=[-1], viz=False, save=False,
                    keypoint_threshold=0.001, match_threshold=0.01,
                )
                matches = match_result["matches"]
                kp0 = match_result["keypoints0"][matches > -1]
                kp1 = match_result["keypoints1"][matches[matches > -1]]
                if len(kp0) < 10:
                    return None, int(len(kp0))
                # 映射回原图坐标
                kp0 = kp0 * back_r[2] + np.array([back_r[0], back_r[1]])
                kp1 = kp1 * back_q[2] + np.array([back_q[0], back_q[1]])
                K_r = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=np.float64)
                world_pts, valid = _pnp_ctx["p23"](kp0, depth_r, K_r, Tr)
                kp1 = kp1[valid]
                if len(world_pts) < 10:
                    return None, int(len(world_pts))
                okf, rvec, tvec, inl = cv2.solvePnPRansac(
                    np.float32(world_pts), np.float32(kp1), np.float32(K),
                    distCoeffs=np.zeros(4, np.float32), iterationsCount=300,
                    reprojectionError=6.0, confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if not okf or inl is None or len(inl) < 10:
                    return None, 0 if inl is None else int(len(inl))
                Rm, _ = cv2.Rodrigues(rvec)
                Tn = np.eye(4, dtype=np.float32)
                Tn[:3, :3] = Rm
                Tn[:3, 3] = tvec.squeeze()
                return Tn, int(len(inl))
            except Exception as ex:  # noqa: BLE001
                print(f"[frame_track] pnp keyframe failed at frame {f}: {ex}")
                return None, 0

        def _maybe_pnp(f, p, rec):
            """传播路径上的关键帧 PnP 矫正；返回（可能被矫正的）位姿。"""
            if p is None or rec.get("status") not in ("ok", "low_quality"):
                return p
            if (f - anchor_frame) % (PNP_EVERY * args.frame_step) != 0 or f == anchor_frame:
                return p
            Tn, ninl = _pnp_keyframe_refine(f, p)
            if Tn is None:
                rec["pnp_keyframe"] = {"inliers": ninl, "applied": False}
                return p
            T2, i2, _ = _sil_refine(f, Tn, span=6, step=3)
            cur = rec.get("iou_sil") or 0.0
            applied = i2 >= cur - 0.02
            rec["pnp_keyframe"] = {"inliers": ninl, "iou_sil": round(max(i2, 0.0), 3), "applied": bool(applied)}
            if applied:
                rec["iou_sil"] = round(max(i2, 0.0), 3)
                rec["status"] = "ok" if i2 >= SIL_OK else "low_quality"
                return T2
            return p

        def _solve_frame(f, T_init, span, step, source):
            mf, verts, faces, mask_b, m_small, K = _frame_data(f)
            npix = int(mask_b.sum())
            rec = {"frame": int(f), "mesh_frame": int(mf), "mask_pix": npix, "source": source}
            if npix < args.min_mask_pix:
                rec.update({"status": "no_mask", "iou_sil": None})
                return (T_init.astype(np.float32) if T_init is not None else None), rec
            best_T, best_i = None, -1.0
            if T_init is not None:
                best_T, best_i, _ = _sil_refine(f, T_init, span, step)
                if best_i >= 0:
                    best_T, i2, cands2 = _sil_refine(f, best_T, span=4, step=2)
                    best_i = max(best_i, i2)
                    best_T, best_i = _app_rerank(f, best_T, best_i, cands2, rec, T_init=T_init)
            if best_i < SIL_MIN:
                try:
                    T_r, i_r, _ = _sil_refine(f, _register_fallback(f, mask_b), span=12, step=6)
                    if i_r > best_i:
                        best_T, best_i = T_r, i_r
                        rec["source"] = f"{source}+register_fallback"
                except Exception as ex:  # noqa: BLE001
                    print(f"[frame_track] register fallback failed at frame {f}: {ex}")
            rec["iou_sil"] = round(max(best_i, 0.0), 3)
            if best_T is None or best_i < SIL_MIN:
                rec["status"] = "invalid"
                return None, rec
            rec["status"] = "ok" if best_i >= SIL_OK else "low_quality"
            return best_T.astype(np.float32), rec

        # 锚帧 PnP 初始（仅对 scale 恢复所用的那一帧有效）
        pnp_init, pnp_frame = None, -1
        pnp_json = obj_root / "pnp_anchor_pose.json"
        if pnp_json.exists():
            try:
                pdata = json.loads(pnp_json.read_text())
                pnp_frame = int(pdata.get("anchor_run_frame", -1))
                pnp_init = np.asarray(pdata["pose_cam"], dtype=np.float32).reshape(4, 4)
            except Exception as ex:  # noqa: BLE001
                print(f"[frame_track] ignore pnp_anchor_pose.json: {ex}")

        def _solve_anchor_at(c):
            init = pnp_init if c == pnp_frame else None
            return _solve_frame(c, init, span=12, step=6, source="pnp" if init is not None else "none")

        def _propagate(start_frame, start_pose, lo, hi):
            """从 start_frame 向两侧传播求解，覆盖 [lo, hi]（含端点，不含 start 本身）。"""
            prev = start_pose
            for f in range(start_frame + args.frame_step, hi + 1, args.frame_step):
                p, rec = _solve_frame(f, prev, span=12, step=6, source="propagate")
                p = _maybe_pnp(f, p, rec)
                quality_by_frame[f] = rec
                if p is not None:
                    poses_cam[f] = p
                    if rec.get("status") != "no_mask":
                        prev = p
            prev = start_pose
            for f in range(start_frame - args.frame_step, lo - 1, -args.frame_step):
                p, rec = _solve_frame(f, prev, span=12, step=6, source="propagate")
                p = _maybe_pnp(f, p, rec)
                quality_by_frame[f] = rec
                if p is not None:
                    poses_cam[f] = p
                    if rec.get("status") != "no_mask":
                        prev = p

        anchor2_frame, pose_a2, rec_a2 = -1, None, None
        if args.track_anchor_frame >= 0:
            pose_a, rec_a = _solve_anchor_at(anchor_frame)
        else:
            # 锚帧自动选择：mask 面积大≠姿态可判别（正面视角轮廓近似旋转不变，
            # 锚在那里会把歪姿态钉死）。候选按时间分三段各取面积最大者（保证尾段
            # 必有候选，否则远离锚的段会漂移）+ 全局面积最大帧 + PnP 帧，各试解
            # 一次取轮廓 IoU 最高者为主锚。
            area_list = []
            for f in frame_candidates:
                mask, _ = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
                area_list.append((int((mask > 0).sum()), f))
            seg = max(1, num_frames // 3)
            cand_anchors = []
            for lo_s in range(0, num_frames, seg):
                seg_list = [(a, f) for a, f in area_list if lo_s <= f < lo_s + seg and a >= args.min_mask_pix]
                if seg_list:
                    cand_anchors.append(max(seg_list)[1])
            top_global = max(area_list)[1]
            for extra in (top_global, pnp_frame):
                if extra >= 0 and extra not in cand_anchors:
                    cand_anchors.append(extra)
            trials = []
            for c in sorted(set(cand_anchors)):
                p, r = _solve_anchor_at(c)
                trials.append(((r.get("iou_sil") or -1.0), c, p, r))
                print(f"[frame_track] {args.object_name}: anchor candidate {c} iou_sil={r.get('iou_sil')}")
            trials.sort(key=lambda x: -x[0])
            _, anchor_frame, pose_a, rec_a = trials[0]
            # 证据信任分级：PnP 锚的旋转来自点对应（可信），register 锚的旋转来自深度
            # （动态物体上不可信，轮廓分再高也可能朝向全错）。PnP 锚只要不明显落后就优先。
            for sc, c, p, r in trials:
                if p is not None and "pnp" in str(r.get("source")) and sc >= trials[0][0] - 0.10:
                    anchor_frame, pose_a, rec_a = c, p, r
                    break
            # 次锚候选：与主锚足够远(>=1/3 时长)且自身达标；是否采纳取决于
            # 与主锚传播结果的一致性校验（见传播段）。
            for sc, c, p, r in trials:
                if c != anchor_frame and p is not None and sc >= SIL_OK and abs(c - anchor_frame) >= num_frames // 3:
                    anchor2_frame, pose_a2, rec_a2 = c, p, r
                    break

        rec_a["anchor"] = True
        quality_by_frame[anchor_frame] = rec_a
        if pose_a is None:
            raise RuntimeError(
                f"frame_track: anchor frame {anchor_frame} failed (iou_sil={rec_a.get('iou_sil')})"
            )
        poses_cam[anchor_frame] = pose_a
        print(
            f"[frame_track] {args.object_name}: anchor={anchor_frame} "
            f"iou_sil={rec_a.get('iou_sil')} source={rec_a.get('source')}"
        )

        # 先做全程单锚传播（可信链），再决定是否采纳次锚
        _propagate(anchor_frame, pose_a, 0, num_frames - 1)

        if anchor2_frame >= 0 and pose_a2 is not None:
            # 一致性校验：次锚的独立解若与可信链传播到该帧的旋转矛盾(>30°)，
            # 说明它的 register 旋转大概率是错的（轮廓分高也不能采信），拒绝。
            prop_at_a2 = poses_cam.get(anchor2_frame)
            dd = _rot_deg_pair(prop_at_a2, pose_a2) if prop_at_a2 is not None else 999.0
            if dd <= 30.0:
                rec_a2["anchor"] = True
                quality_by_frame[anchor2_frame] = rec_a2
                poses_cam[anchor2_frame] = pose_a2
                mid = (anchor_frame + anchor2_frame) // 2
                print(f"[frame_track] {args.object_name}: dual-anchor {anchor_frame}/{anchor2_frame} (rot_diff={dd:.1f}°), re-solve far half")
                if anchor2_frame > anchor_frame:
                    _propagate(anchor2_frame, pose_a2, mid + 1, num_frames - 1)
                else:
                    _propagate(anchor2_frame, pose_a2, 0, mid)
            else:
                print(f"[frame_track] {args.object_name}: reject secondary anchor {anchor2_frame} (rot_diff={dd:.1f}° vs trusted chain)")

        # 最终平移再校正并记录 bbox 口径指标（_align_translation 定义见求解段）
        evidence_ids = [
            f for f in sorted(poses_cam.keys())
            if quality_by_frame.get(f, {}).get("status") in ("ok", "low_quality") and f in verts_by_frame
        ]
        for f in evidence_ids:
            mask, _ = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
            mask_b = mask > 0
            K = intrinsics[f].astype(np.float32)
            aligned, s_tot = _align_translation(poses_cam[f], verts_by_frame[f], K, mask_b)
            if s_tot is None:
                continue
            poses_cam[f] = aligned
            iou_a, cerr_a = _bbox_iou(aligned, verts_by_frame[f], K, mask_b)
            quality_by_frame[f]["iou_aligned"] = round(iou_a, 3)
            quality_by_frame[f]["center_err_aligned"] = round(cerr_a, 1)
            quality_by_frame[f]["z_scale_corr"] = round(s_tot, 3)

        # no_mask 帧没有图像证据：平移改用相邻证据帧插值（旋转保留求解值）
        for f in sorted(poses_cam.keys()):
            if quality_by_frame.get(f, {}).get("status") != "no_mask" or not evidence_ids:
                continue
            lo = max((v for v in evidence_ids if v < f), default=None)
            hi = min((v for v in evidence_ids if v > f), default=None)
            if lo is None and hi is None:
                continue
            if lo is None or hi is None:
                t_ref = poses_cam[lo if hi is None else hi][:3, 3]
                poses_cam[f][:3, 3] = t_ref
            else:
                t = (f - lo) / max(hi - lo, 1)
                poses_cam[f][:3, 3] = (1 - t) * poses_cam[lo][:3, 3] + t * poses_cam[hi][:3, 3]
            quality_by_frame[f]["translation"] = "interp_from_aligned"

        # invalid 帧用相邻有效帧 SE(3) 插值补齐
        valid_ids = sorted(poses_cam.keys())
        for f in frame_candidates:
            if f in poses_cam or not valid_ids:
                continue
            lo = max((v for v in valid_ids if v < f), default=None)
            hi = min((v for v in valid_ids if v > f), default=None)
            if lo is None and hi is None:
                continue
            if lo is None or hi is None:
                poses_cam[f] = poses_cam[lo if hi is None else hi].copy()
            else:
                t = (f - lo) / max(hi - lo, 1)
                Ta, Tb = poses_cam[lo], poses_cam[hi]
                sl = _Slerp([0, 1], _Rot.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]])))
                M = np.eye(4, dtype=np.float32)
                M[:3, :3] = sl([t]).as_matrix()[0]
                M[:3, 3] = (1 - t) * Ta[:3, 3] + t * Tb[:3, 3]
                poses_cam[f] = M
            if f in quality_by_frame:
                quality_by_frame[f]["filled"] = "interp"

        recs = [quality_by_frame[k] for k in sorted(quality_by_frame)]
        summary = {
            "ok": sum(1 for r in recs if r.get("status") == "ok"),
            "low_quality": sum(1 for r in recs if r.get("status") == "low_quality"),
            "invalid": sum(1 for r in recs if r.get("status") == "invalid"),
            "no_mask": sum(1 for r in recs if r.get("status") == "no_mask"),
            "register_fallbacks": sum(1 for r in recs if "register_fallback" in str(r.get("source"))),
        }
        qpath = obj_root / "pose_result" / "pose_quality.json"
        qpath.parent.mkdir(parents=True, exist_ok=True)
        qpath.write_text(json.dumps({
            "mode": "frame_track",
            "anchor_frame": int(anchor_frame),
            "sil_ok": SIL_OK,
            "sil_min": SIL_MIN,
            "summary": summary,
            "frames": recs,
        }, indent=2))
        print(f"[frame_track] {args.object_name}: {summary} -> {qpath}")
    else:
        mesh_frames_dir = obj_root / "mesh_frames"
        # OPG_DEFORM_MESH_FRAMES_PROVIDED=1：外部已放好逐帧网格,
        # 跳过 blender 从 FBX 导出，直接用 mesh_frames/frame_*.obj。
        if (not mesh_frames_dir.exists() or args.force_poses) and os.environ.get("OPG_DEFORM_MESH_FRAMES_PROVIDED", "0") != "1":
            _export_mesh_frames(
                args.anim_path,
                mesh_frames_dir,
                num_frames,
                args.frame_step,
                scale_val,
                args.blender_bin,
                args.blender_lib,
            )
        _normalize_mesh_frames_to_ref(
            mesh_frames_dir=mesh_frames_dir,
            scaled_ref_mesh=scaled_ref,
            info_out=obj_root / "mesh_frames_scale_info.json",
        )
        mesh_map = _build_frame_map(mesh_frames_dir, "frame_*.obj")
        if not mesh_map:
            raise FileNotFoundError(f"No mesh frames found in {mesh_frames_dir}")
        mesh_ids = sorted(mesh_map.keys())
        frame_candidates = list(range(0, num_frames, args.frame_step)) or [0]

        if args.track_anchor_frame >= 0:
            anchor_frame = int(max(0, min(num_frames - 1, args.track_anchor_frame)))
        else:
            anchor_frame = frame_candidates[0]
            best_area = -1
            for f in frame_candidates:
                mask, _ = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
                area = int((mask > 0).sum())
                if area > best_area:
                    best_area = area
                    anchor_frame = f

        anchor_mesh_frame = anchor_frame if anchor_frame in mesh_map else _pick_nearest_frame(anchor_frame, mesh_ids)
        anchor_mesh = _mesh_from_path(mesh_map[anchor_mesh_frame])
        scorer = get_cached_scorer()
        refiner = get_cached_refiner()

        def _make_estimator() -> FoundationPose:
            return FoundationPose(
                model_pts=anchor_mesh.vertices,
                model_normals=anchor_mesh.vertex_normals,
                mesh=anchor_mesh,
                scorer=scorer,
                refiner=refiner,
                debug=0,
                debug_dir=str(obj_root / "pose_result"),
                export_mesh_path=False,
            )

        def _register_at_frame(est: FoundationPose, frame_id: int) -> np.ndarray:
            mask, mask_f = _load_mask_aligned(mask_map, mask_ids, frame_id, mask_stride, (H, W))
            area = int((mask > 0).sum())
            if area < args.min_mask_pix:
                print(
                    f"[Warn] {args.object_name}: low mask area at run frame {frame_id} "
                    f"(mask frame {mask_f}, area={area})"
                )
            rgb = _to_bgr(video[frame_id])
            depth = depths[frame_id].astype(np.float32)
            K = intrinsics[frame_id].astype(np.float32)
            pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=(mask > 0), iteration=args.iter)
            return pose.astype(np.float32)

        print(
            f"[single_track] {args.object_name}: anchor={anchor_frame}, "
            f"mesh_frame={anchor_mesh_frame}, mask_stride={mask_stride}"
        )

        est_fwd = _make_estimator()
        anchor_pose = _register_at_frame(est_fwd, anchor_frame)
        poses_cam[anchor_frame] = anchor_pose

        prev_pose = anchor_pose
        for f in range(anchor_frame + args.frame_step, num_frames, args.frame_step):
            rgb = _to_bgr(video[f])
            depth = depths[f].astype(np.float32)
            K = intrinsics[f].astype(np.float32)
            try:
                pose_cam = est_fwd.track_one(rgb=rgb, depth=depth, K=K, iteration=args.iter)
                pose_cam = np.asarray(pose_cam, dtype=np.float32)
            except Exception as ex:
                mask, mask_f = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
                area = int((mask > 0).sum())
                if area >= args.min_mask_pix:
                    try:
                        pose_cam = est_fwd.register(K=K, rgb=rgb, depth=depth, ob_mask=(mask > 0), iteration=args.iter)
                        pose_cam = np.asarray(pose_cam, dtype=np.float32)
                        print(f"[single_track] {args.object_name}: re-register frame {f} (mask frame {mask_f})")
                    except Exception:
                        print(f"[Warn] {args.object_name}: track/register failed at frame {f}: {ex}")
                        pose_cam = prev_pose
                else:
                    print(
                        f"[Warn] {args.object_name}: track failed at frame {f} and mask too small "
                        f"(mask frame {mask_f}, area={area}); keep previous pose"
                    )
                    pose_cam = prev_pose
            poses_cam[f] = pose_cam.astype(np.float32)
            prev_pose = poses_cam[f]

        if anchor_frame - args.frame_step >= 0:
            est_bwd = _make_estimator()
            _ = _register_at_frame(est_bwd, anchor_frame)
            prev_pose = anchor_pose
            for f in range(anchor_frame - args.frame_step, -1, -args.frame_step):
                rgb = _to_bgr(video[f])
                depth = depths[f].astype(np.float32)
                K = intrinsics[f].astype(np.float32)
                try:
                    pose_cam = est_bwd.track_one(rgb=rgb, depth=depth, K=K, iteration=args.iter)
                    pose_cam = np.asarray(pose_cam, dtype=np.float32)
                except Exception as ex:
                    mask, mask_f = _load_mask_aligned(mask_map, mask_ids, f, mask_stride, (H, W))
                    area = int((mask > 0).sum())
                    if area >= args.min_mask_pix:
                        try:
                            pose_cam = est_bwd.register(
                                K=K,
                                rgb=rgb,
                                depth=depth,
                                ob_mask=(mask > 0),
                                iteration=args.iter,
                            )
                            pose_cam = np.asarray(pose_cam, dtype=np.float32)
                            print(f"[single_track] {args.object_name}: re-register frame {f} (mask frame {mask_f})")
                        except Exception:
                            print(f"[Warn] {args.object_name}: backward track/register failed at frame {f}: {ex}")
                            pose_cam = prev_pose
                    else:
                        print(
                            f"[Warn] {args.object_name}: backward track failed at frame {f} and mask too small "
                            f"(mask frame {mask_f}, area={area}); keep previous pose"
                        )
                        pose_cam = prev_pose
                poses_cam[f] = pose_cam.astype(np.float32)
                prev_pose = poses_cam[f]

    poses_cam = _fill_missing(poses_cam, num_frames)
    poses_world: Dict[int, np.ndarray] = {}
    for f, pose_cam in poses_cam.items():
        poses_world[f] = (np.linalg.inv(extrinsics[f]) @ pose_cam).astype(np.float32)

    poses_cam_json = {str(k): v.tolist() for k, v in poses_cam.items()}
    poses_world_json = {str(k): v.tolist() for k, v in poses_world.items()}

    poses_cam_path.write_text(json.dumps(poses_cam_json, indent=2))
    poses_world_path.write_text(json.dumps(poses_world_json, indent=2))

    # Keep a default mirror under pose_result for easier inspection/compatibility.
    pose_dir = obj_root / "pose_result"
    pose_dir.mkdir(parents=True, exist_ok=True)
    (pose_dir / "poses_fp_cam.json").write_text(json.dumps(poses_cam_json, indent=2))
    (pose_dir / "poses_fp_world.json").write_text(json.dumps(poses_world_json, indent=2))
    # Compatibility aliases.
    (pose_dir / "poses.json").write_text(json.dumps(poses_cam_json, indent=2))
    (pose_dir / "poses_world.json").write_text(json.dumps(poses_world_json, indent=2))

    # 3) render normal overlay video
    if args.render_video:
        fps = args.fps
        if fps is None and args.mask_summary.exists():
            try:
                fps = float(json.loads(args.mask_summary.read_text()).get("fps", 10.0))
            except Exception:
                fps = 10.0
        if fps is None:
            fps = 10.0

        rgb_paths = []
        rgb_dir = run_dir / "rgb"
        for ext in ("*.jpg", "*.png", "*.jpeg"):
            rgb_paths.extend(rgb_dir.glob(ext))
        rgb_paths = sorted(rgb_paths, key=lambda p: int(p.stem))

        intr_list = [intrinsics[min(i, len(intrinsics) - 1)] for i in range(num_frames)]
        poses_list = [poses_cam[i] for i in range(num_frames)]

        out_video = pose_dir / "normal_video_converted.mp4"
        raw_video = pose_dir / "normal_video_raw.mp4"
        if args.pose_mode == "ref":
            _render_fixed_mesh_video(poses_list, rgb_paths, intr_list, scaled_ref, raw_video, fps)
        else:
            mesh_frames_dir = obj_root / "mesh_frames"
            available = sorted([int(p.stem.split("_")[-1]) for p in mesh_frames_dir.glob("frame_*.obj")])
            if not available:
                raise RuntimeError("No mesh frames found for rendering.")
            def _nearest_frame(fid: int) -> int:
                return min(available, key=lambda x: abs(x - fid))
            mesh_paths = [mesh_frames_dir / f"frame_{_nearest_frame(i):06d}.obj" for i in range(num_frames)]
            _render_mesh_sequence_video(poses_list, rgb_paths, intr_list, mesh_paths, raw_video, fps)

        if _transcode_h264(raw_video, out_video):
            raw_video.unlink(missing_ok=True)
        elif raw_video != out_video:
            raw_video.replace(out_video)
        if args.export_video_frames:
            frames_dir = pose_dir / "normal_video_frames"
            frame_count = _export_video_frames(out_video, frames_dir)
            print(f"[OK] Wrote pose preview frames: {frames_dir} ({frame_count} frames)")
        print(f"[OK] Wrote: {out_video}")


def main() -> None:
    run_deform(parse_args())


if __name__ == "__main__":
    main()
