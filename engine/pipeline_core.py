#!/usr/bin/env python3
"""Headless pipeline utilities shared by batch scripts."""

import base64
import glob
import json
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Can save GPU memory
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imageio
import numpy as np
import torch
import trimesh
from PIL import Image
import o_voxel
# ---------------------------------------------------------------------------
# 环境与依赖
# ---------------------------------------------------------------------------

current_dir = os.path.dirname(os.path.abspath(__file__))
cache_root = os.path.abspath(os.path.join(current_dir, "..", ".cache"))
torch_cache = os.path.join(cache_root, "torch")
hf_cache = os.path.join(cache_root, "huggingface")

if os.path.isdir(torch_cache):
    os.environ.setdefault("TORCH_HOME", torch_cache)
if os.path.isdir(hf_cache):
    os.environ.setdefault("HF_HOME", hf_cache)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(hf_cache, "hub"))
submodule_paths = [
    os.path.join(current_dir, "oneposeviagen", "SpaTrackerV2"),
    os.path.join(current_dir, "oneposeviagen", "SAM2-in-video"),
    os.path.join(current_dir, "oneposeviagen", "fpose"),
    os.path.join(current_dir, "oneposeviagen", "Amodal3R"),
    os.path.join(current_dir, "oneposeviagen", "trellis"),
    os.path.join(current_dir, "oneposeviagen", "TRELLIS.2"),
]
for lib_path in submodule_paths:
    if os.path.exists(lib_path) and lib_path not in sys.path:
        sys.path.insert(0, lib_path)


os.environ.setdefault(
    "GRADIO_FRPC_BINARY",
    "@HOME@/.cache/huggingface/gradio/frpc/frpc_linux_amd64_v0.3",
)
if torch.cuda.is_available():
    os.environ.setdefault(
        "TORCH_CUDA_ARCH_LIST",
        ".".join(map(str, torch.cuda.get_device_capability())),
    )
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track
from models.SpaTrackV2.models.vggt4track.utils.load_fn import preprocess_image
from models.SpaTrackV2.models.predictor import Predictor

from app_3rd.spatrack_utils.infer_track import get_tracker_predictor, get_points_on_a_grid
from fpose.recover_scale import recover_scale
from amodal3r.pipelines import Amodal3RImageTo3DPipeline
from amodal3r.utils import render_utils, postprocessing_utils
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import render_utils as render_utils_hi3dgen
from trellis.utils import postprocessing_utils as postprocessing_utils_hi3dgen

# ---------------------------------------------------------------------------
# 常量 & 全局模型
# ---------------------------------------------------------------------------

def _get_env_target_size(default: Optional[int] = None) -> Optional[int]:
    value = os.getenv("OPG_TARGET_SIZE")
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default

MAX_SEED = np.iinfo(np.int32).max
VIDEO_FPS = 10
MAX_FRAMES_OFFLINE = 50

print("🚀 Initializing core models for batch pipeline (lazy tracker loading enabled)...")
vggt4track_model = None
tracker_model_offline = None
tracker_model_online = None


def _get_vggt4track_model():
    global vggt4track_model
    if vggt4track_model is None:
        print("🚀 Loading VGGT4Track model...")
        vggt4track_model = VGGT4Track.from_pretrained(
            "checkpoints/OnePoseViaGen/SpatialTrackerV2/vggt_front"
        )
        vggt4track_model.eval()
        vggt4track_model = vggt4track_model.to("cuda")
    return vggt4track_model


def _get_spatracker_model(mode: str):
    global tracker_model_offline, tracker_model_online
    if mode == "offline":
        if tracker_model_offline is None:
            print("🚀 Loading SpatialTrackerV2 offline model...")
            tracker_model_offline = Predictor.from_pretrained(
                "checkpoints/OnePoseViaGen/SpatialTrackerV2/tracker_offline"
            )
            tracker_model_offline.eval()
        return tracker_model_offline
    if tracker_model_online is None:
        print("🚀 Loading SpatialTrackerV2 online model...")
        tracker_model_online = Predictor.from_pretrained(
            "checkpoints/OnePoseViaGen/SpatialTrackerV2/tracker_online"
        )
        tracker_model_online.eval()
    return tracker_model_online

# 3D 生成 pipeline 体积较大；按需加载以节省显存（避免 trellis2 与 legacy 同时占用显存）
_amodal3r_pipeline: Optional[Amodal3RImageTo3DPipeline] = None
_hi3dgen_pipeline: Optional[TrellisImageTo3DPipeline] = None
_trellis2_pipelines: Dict[str, object] = {}
_trellis2_envmaps: Dict[str, object] = {}




def get_amodal3r_pipeline(
    checkpoint_path: str = "checkpoints/OnePoseViaGen/Amodal3R",
) -> Amodal3RImageTo3DPipeline:
    global _amodal3r_pipeline
    if _amodal3r_pipeline is None:
        print(f"🚀 Loading Amodal3R pipeline from {checkpoint_path} ...")
        _amodal3r_pipeline = Amodal3RImageTo3DPipeline.from_pretrained(checkpoint_path)
        _amodal3r_pipeline.cuda()
    return _amodal3r_pipeline


def get_hi3dgen_pipeline(
    checkpoint_path: str = "checkpoints/OnePoseViaGen/Hi3DGen_Color",
) -> TrellisImageTo3DPipeline:
    global _hi3dgen_pipeline
    if _hi3dgen_pipeline is None:
        print(f"🚀 Loading Hi3DGen pipeline from {checkpoint_path} ...")
        _hi3dgen_pipeline = TrellisImageTo3DPipeline.from_pretrained(checkpoint_path)
        _hi3dgen_pipeline.cuda()
    return _hi3dgen_pipeline


def get_trellis2_pipeline(
    checkpoint_path: str = "checkpoints/OnePoseViaGen/TRELLIS.2-4B",
):
    """Lazy-load TRELLIS.2 pipeline to CUDA."""
    if not checkpoint_path:
        raise ValueError("TRELLIS.2 checkpoint_path 不能为空")

    expanded = os.path.expandvars(os.path.expanduser(checkpoint_path))
    resolved = expanded if os.path.exists(expanded) else checkpoint_path
    cached = _trellis2_pipelines.get(resolved)
    if cached is None:
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        
        print(f"🚀 Loading TRELLIS.2 pipeline from {resolved} ...")
        cached = Trellis2ImageTo3DPipeline.from_pretrained(resolved)
        cached.cuda()
        _trellis2_pipelines[resolved] = cached
    return cached


def get_trellis2_envmap(envmap_path: str = ""):
    """Load (and cache) TRELLIS.2 EnvMap on CUDA for PBR preview rendering."""
    if not envmap_path:
        envmap_path = os.path.join(
            current_dir, "oneposeviagen", "TRELLIS.2", "assets", "hdri", "forest.exr"
        )

    expanded = os.path.expandvars(os.path.expanduser(envmap_path))
    resolved = expanded if os.path.exists(expanded) else envmap_path
    cached = _trellis2_envmaps.get(resolved)
    if cached is None:
        from trellis2.renderers import EnvMap

        hdr = cv2.imread(resolved, cv2.IMREAD_UNCHANGED)
        if hdr is None:
            raise FileNotFoundError(f"无法读取 TRELLIS.2 envmap: {resolved}")
        hdr_rgb = cv2.cvtColor(hdr, cv2.COLOR_BGR2RGB)
        cached = EnvMap(torch.tensor(hdr_rgb, dtype=torch.float32, device="cuda"))
        _trellis2_envmaps[resolved] = cached
    return cached
# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class SessionState:
    temp_dir: str
    video_name: str
    video_path: str
    fps: int


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def create_user_temp_dir() -> str:
    session_id = str(uuid.uuid4())[:8]
    temp_dir = os.path.join("temp_local", f"session_{session_id}")
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir


def get_video_name(video_path: str) -> str:
    return os.path.splitext(os.path.basename(video_path))[0]


def extract_first_frame(video_path: str) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def numpy_to_base64(arr: np.ndarray) -> str:
    _, buffer = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buffer).decode("utf-8")


def load_video_with_opencv(video_path: str) -> torch.Tensor:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError("视频中没有有效帧")
    video_array = np.stack(frames)
    video_tensor = torch.from_numpy(video_array).permute(0, 3, 1, 2).float()
    return video_tensor


def process_tensor(video_path: str, fps: int) -> torch.Tensor:
    import torchvision.transforms as T

    video_tensor = load_video_with_opencv(video_path)
    h, w = video_tensor.shape[2:]
    target_size = _get_env_target_size(None)
    if target_size:
        scale = target_size / min(h, w)
        if scale != 1:
            new_h = int(h * scale) // 2 * 2
            new_w = int(w * scale) // 2 * 2
            if new_h > 0 and new_w > 0:
                video_tensor = T.Resize((new_h, new_w))(video_tensor)
    video_tensor = video_tensor[::fps].float()[:MAX_FRAMES_OFFLINE]
    video_tensor = video_tensor.cuda()
    if target_size is None:
        target_size = int(video_tensor.shape[3])
    video_tensor = preprocess_image(video_tensor, target_size=target_size, keep_ratio=True)[None]
    return video_tensor


def process_and_save_rgb(video_path: str, user_temp_dir: str, fps: int) -> None:
    from torchvision.utils import save_image

    video_tensor = process_tensor(video_path, fps)
    result = video_tensor[0]
    output_dir = os.path.join(user_temp_dir, "rgb")
    os.makedirs(output_dir, exist_ok=True)
    for i in range(result.shape[0]):
        img_tensor = result[i]
        if img_tensor.max() <= 1.0:
            img_tensor = img_tensor.clamp(0, 1)
        else:
            img_tensor = (img_tensor - img_tensor.min()) / (
                img_tensor.max() - img_tensor.min()
            )
        save_image(img_tensor, os.path.join(output_dir, f"{i:06d}.jpg"))


# ---------------------------------------------------------------------------
# Session 构建
# ---------------------------------------------------------------------------


def prepare_session_from_video(video_path: str, fps: int) -> SessionState:
    temp_dir = create_user_temp_dir()
    video_name = get_video_name(video_path)
    dst_video = os.path.join(temp_dir, f"{video_name}.mp4")
    shutil.copy(video_path, dst_video)

    frame = extract_first_frame(dst_video)
    if frame is None:
        raise RuntimeError("无法从视频中提取首帧")
    h, w = frame.shape[:2]
    target_size = _get_env_target_size(512)
    scale = target_size / min(h, w)
    #336
    new_h = int(h * scale) // 2 * 2
    new_w = int(w * scale) // 2 * 2
    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    frame_data = {
        "data": numpy_to_base64(frame),
        "shape": frame.shape,
        "dtype": str(frame.dtype),
        "temp_dir": temp_dir,
        "video_name": video_name,
        "video_path": dst_video,
    }
    with open(os.path.join(temp_dir, "frame_meta.json"), "w") as f:
        json.dump(frame_data, f)

    process_and_save_rgb(dst_video, temp_dir, fps)
    return SessionState(temp_dir=temp_dir, video_name=video_name, video_path=dst_video, fps=fps)


# ---------------------------------------------------------------------------
# Tracking & Depth
# ---------------------------------------------------------------------------


def gpu_run_tracker(
    temp_dir: str, video_name: str, grid_size: int, vo_points: int, fps: int, mode: str
) -> List[str]:
    import torchvision.transforms as T

    out_dir = os.path.join(temp_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    base_tracker_model = _get_spatracker_model(mode)
    tracker_model_arg, tracker_viser_arg = get_tracker_predictor(
        out_dir, vo_points=vo_points, tracker_model=base_tracker_model.cuda()
    )

    video_path = os.path.join(temp_dir, f"{video_name}.mp4")
    mask_path = os.path.join(temp_dir, f"{video_name}.png")
    video_tensor = process_tensor(video_path, fps)

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            predictions = _get_vggt4track_model()(video_tensor.cuda() / 255)
            extrinsic, intrinsic = predictions["poses_pred"], predictions["intrs"]
            depth_map, depth_conf = predictions["points_map"][..., 2], predictions["unc_metric"]

    depth_tensor = depth_map.squeeze().cpu().numpy()
    extrs = extrinsic.squeeze().cpu().numpy()
    intrs = intrinsic.squeeze().cpu().numpy()
    video_tensor = video_tensor.squeeze()
    unc_metric = depth_conf.squeeze().cpu().numpy() > 0.5

    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path)
        mask = cv2.resize(mask, (video_tensor.shape[3], video_tensor.shape[2]))
        mask = mask.sum(axis=-1) > 0
    else:
        mask = np.ones_like(video_tensor[0, 0].cpu().numpy()) > 0
        grid_size = 10

    frame_H, frame_W = video_tensor.shape[2:]
    grid_pts = get_points_on_a_grid(grid_size, (frame_H, frame_W), device="cuda")
    if os.path.exists(mask_path):
        grid_pts_int = grid_pts[0].long()
        mask_values = mask[
            grid_pts_int.cpu()[..., 1], grid_pts_int.cpu()[..., 0]
        ]
        grid_pts = grid_pts[:, mask_values]

    query_xyt = torch.cat(
        [torch.zeros_like(grid_pts[:, :, :1]), grid_pts], dim=2
    )[0].cpu().numpy()

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        (
            c2w_traj,
            intrs,
            point_map,
            conf_depth,
            track3d_pred,
            track2d_pred,
            vis_pred,
            conf_pred,
            video,
        ) = tracker_model_arg.forward(
            video_tensor,
            depth=depth_tensor,
            intrs=intrs,
            extrs=extrs,
            queries=query_xyt,
            fps=1,
            full_point=False,
            iters_track=4,
            query_no_BA=True,
            fixed_cam=False,
            stage=1,
            unc_metric=unc_metric,
            support_frame=len(video_tensor) - 1,
            replace_ratio=0.2,
        )


    data_npz = {
        "coords": (
            torch.einsum("tij,tnj->tni", c2w_traj[:, :3, :3].cpu(), track3d_pred[:, :, :3].cpu())
            + c2w_traj[:, :3, 3][:, None, :].cpu()
        ).numpy(),
        "extrinsics": torch.inverse(c2w_traj).cpu().numpy(),
        "intrinsics": intrs.cpu().numpy(),
        "depths": point_map[:, 2, ...].cpu().numpy(),
        "video": video.cpu().numpy() / 255,
        "visibs": vis_pred.cpu().numpy(),
        "confs": conf_pred.cpu().numpy(),
        "confs_depth": conf_depth.cpu().numpy(),
    }

    result_dir = os.path.join(temp_dir, "results")
    os.makedirs(result_dir, exist_ok=True)
    np.savez(os.path.join(result_dir, "result.npz"), **data_npz)

    depth_dir = os.path.join(temp_dir, "depth")
    os.makedirs(depth_dir, exist_ok=True)
    depth_paths = []
    for idx in range(data_npz["depths"].shape[0]):
        depth_img = data_npz["depths"][idx]
        depth_uint16 = (depth_img * 1000).astype(np.uint16)
        depth_path = os.path.join(depth_dir, f"{idx:06d}.png")
        cv2.imwrite(depth_path, depth_uint16)
        depth_paths.append(depth_path)

    intrinsic_file_path = os.path.join(temp_dir, "intrinsics.json")
    intrinsics_dict = {
        str(frame_id): data_npz["intrinsics"][frame_id].tolist()
        for frame_id in range(len(data_npz["intrinsics"]))
    }
    with open(intrinsic_file_path, "w", encoding="utf-8") as f:
        json.dump(intrinsics_dict, f, indent=2)
    return depth_paths


def gpu_run_tracker_da3_init(
    temp_dir: str,
    video_name: str,
    grid_size: int,
    vo_points: int,
    fps: int,
    mode: str,
    model_path: str,
    process_res: int,
    use_ray_pose: bool,
    debug_depth: bool = False,
    single_frame: bool = False,
    export_raw_cloud: bool = False,
) -> List[str]:
    """Use DA3 outputs as initial depth/intr/extr, then run SpaTracker tracker forward for refinement."""
    import torchvision.transforms as T

    out_dir = os.path.join(temp_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    base_tracker_model = _get_spatracker_model(mode)
    tracker_model_arg, tracker_viser_arg = get_tracker_predictor(
        out_dir, vo_points=vo_points, tracker_model=base_tracker_model.cuda()
    )

    video_path = os.path.join(temp_dir, f"{video_name}.mp4")
    mask_path = os.path.join(temp_dir, f"{video_name}.png")
    video_tensor = process_tensor(video_path, fps)  # (1,T,3,H,W) -> squeeze -> (T,3,H,W)
    video_tensor = video_tensor.squeeze()
    if single_frame:
        video_tensor = video_tensor[:1]
    T_len, _, H_v, W_v = video_tensor.shape

    # --- run DA3 on首帧 ---
    rgb0_path = os.path.join(temp_dir, "rgb", "000000.jpg")
    if not os.path.exists(rgb0_path):
        raise FileNotFoundError(f"缺少首帧 RGB：{rgb0_path}")
    model = _get_da3_model(model_path)
    prediction = model.inference(
        image=[rgb0_path],
        process_res=process_res,
        use_ray_pose=use_ray_pose,
        export_dir=None,
        align_to_input_ext_scale=True,
        export_format="mini_npz",
    )
    depth0 = prediction.depth[0]  # (H_d, W_d)
    Hd, Wd = depth0.shape

    if prediction.extrinsics is not None:
        ext0 = np.asarray(prediction.extrinsics[0], dtype=np.float32)
        if ext0.shape == (3, 4):
            ext0 = np.vstack([ext0, np.array([[0, 0, 0, 1]], dtype=np.float32)])
        elif ext0.shape != (4, 4):
            ext0 = np.eye(4, dtype=np.float32)
    else:
        ext0 = np.eye(4, dtype=np.float32)

    if prediction.intrinsics is not None:
        intr0 = np.asarray(prediction.intrinsics[0], dtype=np.float32)
    else:
        fx = fy = max(Wd, Hd)
        cx, cy = Wd / 2.0, Hd / 2.0
        intr0 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    # resize depth to match video_tensor spatial size
    depth_resized = cv2.resize(depth0, (W_v, H_v), interpolation=cv2.INTER_LINEAR)
    scale_x = W_v / Wd
    scale_y = H_v / Hd
    intr_resized = intr0.copy()
    intr_resized[0, 0] *= scale_x
    intr_resized[1, 1] *= scale_y
    intr_resized[0, 2] *= scale_x
    intr_resized[1, 2] *= scale_y

    depth_tensor = np.repeat(depth_resized[None, ...], T_len, axis=0)
    intrs = np.repeat(intr_resized[None, ...], T_len, axis=0)
    extrs = np.repeat(ext0[None, ...], T_len, axis=0)
    unc_metric = np.ones_like(depth_tensor, dtype=bool)

    if debug_depth:
        dbg_dir = os.path.join(temp_dir, "debug_da3")
        os.makedirs(dbg_dir, exist_ok=True)
        with open(os.path.join(dbg_dir, "da3_init_stats.txt"), "w", encoding="utf-8") as f:
            def _stats(arr):
                return np.min(arr), np.median(arr), np.max(arr)
            f.write(
                f"DA3 depth (orig HxW={Hd}x{Wd}) min/med/max: "
                f"{_stats(depth0)}\n"
                f"DA3 depth resized ({H_v}x{W_v}) min/med/max: "
                f"{_stats(depth_resized)}\n"
            )

    # mask handling与原逻辑一致
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path)
        mask = cv2.resize(mask, (W_v, H_v))
        mask = mask.sum(axis=-1) > 0
    else:
        mask = np.ones((H_v, W_v), dtype=bool)
        grid_size = 10

    frame_H, frame_W = H_v, W_v
    grid_pts = get_points_on_a_grid(grid_size, (frame_H, frame_W), device="cuda")
    if os.path.exists(mask_path):
        grid_pts_int = grid_pts[0].long()
        mask_values = mask[
            grid_pts_int.cpu()[..., 1], grid_pts_int.cpu()[..., 0]
        ]
        grid_pts = grid_pts[:, mask_values]

    query_xyt = torch.cat(
        [torch.zeros_like(grid_pts[:, :, :1]), grid_pts], dim=2
    )[0].cpu().numpy()

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        (
            c2w_traj,
            intrs_out,
            point_map,
            conf_depth,
            track3d_pred,
            track2d_pred,
            vis_pred,
            conf_pred,
            video_out,
        ) = tracker_model_arg.forward(
            video_tensor,
            depth=depth_tensor,
            intrs=intrs,
            extrs=extrs,
            queries=query_xyt,
            fps=1,
            full_point=False,
            iters_track=4,
            query_no_BA=True,
            fixed_cam=False,
            stage=1,
            unc_metric=unc_metric,
            support_frame=len(video_tensor) - 1,
            replace_ratio=0.2,
        )


    if debug_depth:
        dbg_dir = os.path.join(temp_dir, "debug_da3")
        os.makedirs(dbg_dir, exist_ok=True)
        def _stats_t(tensor):
            arr = tensor.cpu().numpy()
            return arr.min(), np.median(arr), arr.max()
        with open(os.path.join(dbg_dir, "tracker_depth_stats.txt"), "w", encoding="utf-8") as f:
            f.write(
                f"Tracker depth min/med/max: {_stats_t(point_map[:,2,...])}\n"
                f"Tracker intrinsics shape: {intrs_out.shape}\n"
            )

    data_npz = {
        "coords": (
            torch.einsum("tij,tnj->tni", c2w_traj[:, :3, :3].cpu(), track3d_pred[:, :, :3].cpu())
            + c2w_traj[:, :3, 3][:, None, :].cpu()
        ).numpy(),
        "extrinsics": torch.inverse(c2w_traj).cpu().numpy(),
        "intrinsics": intrs_out.cpu().numpy(),
        "depths": point_map[:, 2, ...].cpu().numpy(),
        "video": video_out.cpu().numpy() / 255,
        "visibs": vis_pred.cpu().numpy(),
        "confs": conf_pred.cpu().numpy(),
        "confs_depth": conf_depth.cpu().numpy(),
    }

    result_dir = os.path.join(temp_dir, "results")
    os.makedirs(result_dir, exist_ok=True)
    np.savez(os.path.join(result_dir, "result.npz"), **data_npz)

    depth_dir = os.path.join(temp_dir, "depth")
    os.makedirs(depth_dir, exist_ok=True)
    depth_paths = []
    for idx in range(data_npz["depths"].shape[0]):
        depth_img = data_npz["depths"][idx]
        depth_uint16 = (depth_img * 1000).astype(np.uint16)
        depth_path = os.path.join(depth_dir, f"{idx:06d}.png")
        cv2.imwrite(depth_path, depth_uint16)
        depth_paths.append(depth_path)

    intrinsic_file_path = os.path.join(temp_dir, "intrinsics.json")
    intrinsics_dict = {
        str(frame_id): data_npz["intrinsics"][frame_id].tolist()
        for frame_id in range(len(data_npz["intrinsics"]))
    }
    with open(intrinsic_file_path, "w", encoding="utf-8") as f:
        json.dump(intrinsics_dict, f, indent=2)
    return depth_paths


def convert_depth_images_to_video(file_paths: List[str], output_video_path: str, fps: int = 30):
    if not file_paths:
        raise ValueError("没有深度图可以合成视频")
    frame = cv2.imread(file_paths[0], cv2.IMREAD_UNCHANGED)
    h, w = frame.shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h), isColor=False)
    for path in file_paths:
        frame = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        out.write(frame)
    out.release()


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


def convert_video_to_mp4(input_path: str, output_path: str):
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if ffmpeg_bin is None:
        raise FileNotFoundError(
            "ffmpeg not found in PATH and imageio-ffmpeg is unavailable; install ffmpeg or imageio-ffmpeg."
        )
    command = [
        ffmpeg_bin,
        "-i",
        input_path,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        "-y",
        output_path,
    ]
    subprocess.run(command, check=True)


def _get_preview_settings() -> Tuple[bool, int, int, int]:
    """Preview rendering knobs (legacy/Hi3DGen)."""
    skip = os.environ.get("OPG_SKIP_PREVIEW", "").strip().lower() in {"1", "true", "yes"}
    res = int(os.environ.get("OPG_PREVIEW_RES", "512"))
    frames = int(os.environ.get("OPG_PREVIEW_FRAMES", "60"))
    ssaa = int(os.environ.get("OPG_PREVIEW_SSAA", "1"))
    return skip, res, frames, ssaa


_da3_model = None


def _get_da3_model(model_path: str):
    """Lazy-load DepthAnything3 model to CUDA, using HF mirror env already set."""
    global _da3_model
    if _da3_model is None:
        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:  # noqa: BLE001
            raise ImportError(
                "depth-anything-3 未安装，请先在当前环境安装 DA3。"
            ) from exc
        print(f"🚀 Loading DA3 model: {model_path}")
        _da3_model = DepthAnything3.from_pretrained(model_path).to("cuda")
    return _da3_model


def _write_depth_and_intrinsics(
    temp_dir: str,
    depths: np.ndarray,
    intrs: np.ndarray,
    extrs: np.ndarray,
    rgb_paths: List[str],
    raw_cloud_tag: Optional[str] = None,
) -> List[str]:
    """Write depth pngs, intrinsics.json, result.npz to temp_dir."""
    depth_dir = os.path.join(temp_dir, "depth")
    os.makedirs(depth_dir, exist_ok=True)
    depth_paths: List[str] = []
    for idx in range(depths.shape[0]):
        depth_img = depths[idx]
        depth_uint16 = (depth_img * 1000).astype(np.uint16)
        depth_path = os.path.join(depth_dir, f"{idx:06d}.png")
        cv2.imwrite(depth_path, depth_uint16)
        depth_paths.append(depth_path)

    intrinsic_file_path = os.path.join(temp_dir, "intrinsics.json")
    intrinsics_dict = {str(i): intrs[i].tolist() for i in range(len(intrs))}
    with open(intrinsic_file_path, "w", encoding="utf-8") as f:
        json.dump(intrinsics_dict, f, indent=2)

    # video data for npz: replicate rgb to match depth size
    video_list = []
    for idx, rgb_path in enumerate(rgb_paths):
        rgb = cv2.imread(rgb_path)
        if rgb is None:
            continue
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        if (rgb.shape[0], rgb.shape[1]) != depths.shape[1:]:
            rgb = cv2.resize(rgb, (depths.shape[2], depths.shape[1]), interpolation=cv2.INTER_LINEAR)
        video_list.append(rgb.transpose(2, 0, 1) / 255.0)
    if not video_list:
        video = np.zeros((depths.shape[0], 3, depths.shape[1], depths.shape[2]), dtype=np.float32)
    else:
        # If fewer rgb than depth frames (should not), tile; else trim
        while len(video_list) < depths.shape[0]:
            video_list.append(video_list[-1])
        video = np.stack(video_list[: depths.shape[0]], axis=0).astype(np.float32)

    result_dir = os.path.join(temp_dir, "results")
    os.makedirs(result_dir, exist_ok=True)
    np.savez(
        os.path.join(result_dir, "result.npz"),
        coords=np.zeros_like(depths)[..., None].repeat(3, axis=-1),  # placeholder
        extrinsics=extrs,
        intrinsics=intrs,
        depths=depths,
        video=video,
        visibs=np.zeros((depths.shape[0], 1)),
        confs=np.zeros((depths.shape[0], 1)),
        confs_depth=np.zeros_like(depths),
    )

    if raw_cloud_tag is not None:
        try:
            depth = depths[0]
            intr = intrs[0]
            extr = extrs[0]
            H, W = depth.shape
            ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            z = depth.astype(np.float32)
            valid = z > 1e-6
            xs = xs[valid].astype(np.float32)
            ys = ys[valid].astype(np.float32)
            z = z[valid]
            fx, fy = intr[0, 0], intr[1, 1]
            cx, cy = intr[0, 2], intr[1, 2]
            x_cam = (xs - cx) / fx * z
            y_cam = (ys - cy) / fy * z
            pts_cam = np.stack([x_cam, y_cam, z, np.ones_like(z)], axis=1)
            pts_world = pts_cam @ np.linalg.inv(extr).T
            pts_world = pts_world[:, :3]
            rgb = None
            if rgb_paths:
                img = cv2.imread(str(rgb_paths[0]))
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    rgb = img.reshape(-1, 3)[np.flatnonzero(valid)]
            cloud = trimesh.points.PointCloud(pts_world, colors=rgb)
            out_path = os.path.join(temp_dir, f"raw_scene_cloud_{raw_cloud_tag}.ply")
            cloud.export(out_path)
            print(f"📁 原始场景点云导出: {out_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ 原始点云导出失败：{exc}")
    return depth_paths


def _estimate_depth_with_da3(
    state: SessionState,
    model_path: str,
    process_res: int,
    use_ray_pose: bool,
    export_raw_cloud: bool = False,
) -> List[str]:
    """Run DA3 on the first RGB frame, replicate to all frames, and return depth paths."""
    # collect rgb frames
    rgb_dir = os.path.join(state.temp_dir, "rgb")
    rgb_paths = sorted(glob.glob(os.path.join(rgb_dir, "*.jpg")))
    if not rgb_paths:
        raise FileNotFoundError(f"未找到 RGB 帧: {rgb_dir}")

    first_rgb = rgb_paths[0]

    model = _get_da3_model(model_path)

    # Run inference on first frame
    prediction = model.inference(
        image=[first_rgb],
        process_res=process_res,
        use_ray_pose=use_ray_pose,
        export_dir=None,
        align_to_input_ext_scale=True,
        export_format="mini_npz",
    )

    depth0 = prediction.depth[0]  # (H, W)
    H, W = depth0.shape

    # Extrinsics / intrinsics
    if prediction.extrinsics is not None:
        ext0 = np.asarray(prediction.extrinsics[0], dtype=np.float32)
        if ext0.shape == (3, 4):
            ext0 = np.vstack([ext0, np.array([[0, 0, 0, 1]], dtype=np.float32)])
        elif ext0.shape != (4, 4):
            ext0 = np.eye(4, dtype=np.float32)
    else:
        ext0 = np.eye(4, dtype=np.float32)

    if prediction.intrinsics is not None:
        intr0 = prediction.intrinsics[0]
    else:
        fx = fy = max(H, W)
        cx = W / 2.0
        cy = H / 2.0
        intr0 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    frame_count = len(rgb_paths)
    depths = np.repeat(depth0[None, ...], frame_count, axis=0).astype(np.float32)
    intrs = np.repeat(intr0[None, ...], frame_count, axis=0).astype(np.float32)
    extrs = np.repeat(ext0[None, ...], frame_count, axis=0).astype(np.float32)

    depth_paths = _write_depth_and_intrinsics(
        state.temp_dir,
        depths,
        intrs,
        extrs,
        rgb_paths,
        raw_cloud_tag="da3_init_raw" if export_raw_cloud else None,
    )
    return depth_paths


def estimate_depth_intrinsic(
    state: SessionState,
    grid_size: int,
    vo_points: int,
    fps: int,
    processing_mode: str,
    tracker_cfg: Optional[Dict] = None,
) -> Optional[str]:
    if processing_mode == "d4rt":
        from tools.opend4rt_adapter import run_opend4rt_tracker

        tracker_cfg = tracker_cfg or {}
        depth_names = run_opend4rt_tracker(
            state.temp_dir,
            state.video_name,
            grid_size,
            vo_points,
            fps,
            tracker_cfg=tracker_cfg,
        )
    elif processing_mode == "da3":
        tracker_cfg = tracker_cfg or {}
        model_path = tracker_cfg.get("da3_model_path", "depth-anything/DA3NESTED-GIANT-LARGE")
        process_res = int(tracker_cfg.get("da3_process_res", 518))
        use_ray_pose = bool(tracker_cfg.get("da3_use_ray_pose", False))
        depth_names = _estimate_depth_with_da3(state, model_path, process_res, use_ray_pose)
    elif processing_mode == "da3_direct":
        tracker_cfg = tracker_cfg or {}
        model_path = tracker_cfg.get("da3_model_path", "depth-anything/DA3NESTED-GIANT-LARGE")
        process_res = int(tracker_cfg.get("da3_process_res", 518))
        use_ray_pose = bool(tracker_cfg.get("da3_use_ray_pose", False))
        depth_names = _estimate_depth_with_da3(state, model_path, process_res, use_ray_pose)
    elif processing_mode == "da3_init":
        tracker_cfg = tracker_cfg or {}
        model_path = tracker_cfg.get("da3_model_path", "depth-anything/DA3NESTED-GIANT-LARGE")
        process_res = int(tracker_cfg.get("da3_process_res", 518))
        use_ray_pose = bool(tracker_cfg.get("da3_use_ray_pose", False))
        debug_depth = bool(tracker_cfg.get("da3_debug_depth", False))
        single_frame = bool(tracker_cfg.get("single_frame_mode", False))
        depth_names = gpu_run_tracker_da3_init(
            state.temp_dir,
            state.video_name,
            grid_size,
            vo_points,
            fps,
            "offline",  # 保持与默认一致，若需 online 可扩展配置
            model_path,
            process_res,
            use_ray_pose,
            debug_depth,
            single_frame,
        )
    else:
        depth_names = gpu_run_tracker(
            state.temp_dir, state.video_name, grid_size, vo_points, fps, processing_mode
        )
    depth_dir = os.path.join(state.temp_dir, "depth")
    depth_video_path = os.path.join(depth_dir, "depth.mp4")
    depth_video_converted = os.path.join(depth_dir, "depth_new.mp4")
    convert_depth_images_to_video(depth_names, depth_video_path, fps=VIDEO_FPS)
    convert_video_to_mp4(depth_video_path, depth_video_converted)
    os.remove(depth_video_path)
    return depth_video_converted


# ---------------------------------------------------------------------------
# 生成相关：final mask / masking / 3D
# ---------------------------------------------------------------------------


def get_seed(randomize_seed: bool, seed: int) -> int:
    return np.random.randint(0, MAX_SEED) if randomize_seed else seed


def generate_final_mask(seg_path, depth_path, out_path, area_threshold=100, max_iter=50):
    seg = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    object_mask = seg > 128
    object_depths = depth[object_mask]
    min_depth = np.percentile(object_depths, 90)
    occluder_mask = (depth < min_depth) & (~object_mask)
    kernel = np.ones((3, 3), np.uint8)
    occluder_mask = cv2.erode(occluder_mask.astype(np.uint8), kernel, iterations=1)
    x, y, w, h = cv2.boundingRect(object_mask.astype(np.uint8))
    occluder_mask_bbox = np.zeros_like(occluder_mask)
    occluder_mask_bbox[y : y + h, x : x + w] = occluder_mask[y : y + h, x : x + w]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        occluder_mask_bbox, connectivity=8
    )
    filtered_mask = np.zeros_like(occluder_mask_bbox)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= area_threshold:
            filtered_mask[labels == i] = 1
    dilated_occluder = filtered_mask.copy()
    for _ in range(max_iter):
        overlap = (dilated_occluder > 0) & (object_mask > 0)
        if np.any(overlap):
            break
        dilated_occluder = cv2.dilate(dilated_occluder, kernel, iterations=1)
    gap_mask = (dilated_occluder > 0) & (~filtered_mask.astype(bool)) & (~object_mask)
    filtered_mask[gap_mask] = 1
    final_mask = np.ones_like(seg, dtype=np.uint8) * 255
    final_mask[object_mask] = 188
    final_mask[filtered_mask > 0] = 0
    return Image.fromarray(final_mask)


def mask_image(rgb_path, mask_path) -> Image.Image:
    input_img = Image.open(rgb_path)
    input_np = np.array(input_img)
    has_alpha = input_img.mode == "RGBA" and not np.all(input_np[:, :, 3] == 255)
    if has_alpha:
        output = input_img
        mask_binary = input_np[:, :, 3]
    else:
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        _, mask_binary = cv2.threshold(mask_img, 1, 255, cv2.THRESH_BINARY)
        rgb_img = cv2.cvtColor(np.array(input_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        result_img = cv2.bitwise_and(rgb_img, rgb_img, mask=mask_binary)
        output = Image.fromarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    output_np = np.array(output)
    if output.mode == "RGBA":
        alpha = output_np[:, :, 3]
    else:
        alpha = mask_binary
    bbox = np.argwhere(alpha > 0.8 * 255)
    if len(bbox) == 0:
        return output
    y0, x0 = bbox.min(axis=0)
    y1, x1 = bbox.max(axis=0)
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    size = int(max(x1 - x0, y1 - y0) * 1.2)
    bbox = (
        int(center[0] - size // 2),
        int(center[1] - size // 2),
        int(center[0] + size // 2),
        int(center[1] + size // 2),
    )
    output = output.crop(bbox)
    target_size = _get_env_target_size(518)
    output = output.resize((target_size, target_size), Image.LANCZOS)
    output_np = np.array(output).astype(np.float32) / 255
    if output_np.shape[2] == 4:
        output_np = output_np[:, :, :3] * output_np[:, :, 3:4]
    return Image.fromarray((output_np * 255).astype(np.uint8))





def _prepare_trellis2_masked_image(image: Image.Image, mask: Optional[Image.Image]) -> Image.Image:
    """将 final_mask 转成 RGBA，避免 TRELLIS.2 依赖 rembg。"""
    image = image.convert("RGB")
    if mask is None:
        return image
    mask = mask.convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.NEAREST)
    mask_np = np.array(mask)
    object_mask = mask_np == 188
    if not np.any(object_mask):
        object_mask = mask_np < 255
    alpha = (object_mask.astype(np.uint8)) * 255
    rgb_np = np.array(image)
    rgba = np.dstack([rgb_np, alpha])
    return Image.fromarray(rgba)


def _prepare_pixal3d_input_image(image: Image.Image, mask: Optional[Image.Image]) -> Image.Image:
    """Prepare a centered, mask-aligned RGBA object crop for Pixal3D."""
    if image.mode == "RGBA":
        alpha = np.array(image.getchannel("A"))
        if not np.all(alpha == 255):
            return image
    image = image.convert("RGB")
    if mask is not None:
        mask = mask.convert("L")
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.NEAREST)
        mask_np = np.array(mask)
        object_mask = mask_np == 188
        if not np.any(object_mask):
            object_mask = mask_np < 255
        if np.any(object_mask):
            ys, xs = np.where(object_mask)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            side = int(max(x1 - x0, y1 - y0) * 1.25)
            side = max(side, 8)
            left = int(round(cx - side / 2.0))
            top = int(round(cy - side / 2.0))
            right = left + side
            bottom = top + side
            crop_rgb = image.crop((left, top, right, bottom))
            alpha = Image.fromarray((object_mask.astype(np.uint8)) * 255, mode="L").crop(
                (left, top, right, bottom)
            )
            return Image.merge("RGBA", (*crop_rgb.split(), alpha))
    return image.convert("RGB")





def generate_3d_viaT2(
    image: Image.Image,
    mask: Optional[Image.Image],
    temp_dir: str,
    export_format: str,
    seed: int = -1,
    *,
    checkpoint_path: str = "checkpoints/OnePoseViaGen/TRELLIS.2-4B",
    pipeline_type: str = "1024",
    preview_resolution: int = 1024,
    preview_frames: int = 120,
    preview_mode: str = "shaded",
    envmap_path: str = "",
    simplify_target: int = 1000000,
    preprocess_image: bool = True,
    max_num_tokens: int = 49152,
):
    """TRELLIS.2 image-to-3D (统一路径，不区分 occlusion)."""
    if seed == -1:
        seed = np.random.randint(0, MAX_SEED)

    pipeline = get_trellis2_pipeline(checkpoint_path)
    masked_input = _prepare_trellis2_masked_image(image, mask)
    masked_input.save(os.path.join(temp_dir, "masked_input.png"))
    outputs = pipeline.run(
        masked_input,
        num_samples=1,
        seed=int(seed),
        preprocess_image=bool(preprocess_image),
        pipeline_type=str(pipeline_type),
        max_num_tokens=int(max_num_tokens),
    )
    raw_mesh = outputs[0]
    raw_mesh.simplify(1000000)

    model_dir = os.path.join(temp_dir, "model")
    model_middle_dir = os.path.join(model_dir, "middle_file")
    
    os.makedirs(model_middle_dir, exist_ok=True)
    output_id = str(uuid.uuid4())
    video_path = f"{model_middle_dir}/{output_id}_preview.mp4"
    mesh_path = f"{model_dir}/model.{export_format}"
    high_mesh_path = f"{model_middle_dir}/{output_id}_high_mesh.obj"

    # mesh = trimesh.Trimesh(
    #     vertices=raw_mesh.vertices.cpu().numpy(),
    #     faces=raw_mesh.faces.cpu().numpy(),
    #     process=False # 不进行额外处理，保持原样
    # )
    # import numpy as np
    # import trimesh.transformations as tf
    # R = tf.rotation_matrix(np.pi / 2, [1, 0, 0])
    # mesh.apply_transform(R)
    # mesh.export(mesh_path)
    # mesh.export(high_mesh_path)

    if preview_mode.lower() != "off":
        from trellis2.utils import render_utils as render_utils_t2
        envmap = get_trellis2_envmap(envmap_path)
        
        # 渲染视频通常还是用 raw_mesh 比较安全，因为 o_voxel 的 mesh 结构可能丢失了
        # Trellis 渲染器需要的某些 voxel 属性。
        # 如果 raw_mesh 渲染出来太丑（有圆盘），可以接受，毕竟只是预览。
        # 如果必须渲染干净的，需要把 clean_mesh 转回 Trellis 可渲染格式（比较麻烦）。
        render_out = render_utils_t2.render_video(
            raw_mesh, # 使用 raw_mesh 用于预览渲染
            envmap=envmap,
            resolution=int(preview_resolution),
            num_frames=int(preview_frames),
        )
        if preview_mode.lower() == "pbr_grid":
            frames = render_utils_t2.make_pbr_vis_frames(
                render_out, resolution=int(preview_resolution)
            )
        else:
            frames = render_out.get("shaded", next(iter(render_out.values())))
        imageio.mimsave(video_path, frames, fps=15)
    else:
        video_path = ""

    
    glb_obj = o_voxel.postprocess.to_glb(
        vertices            =   raw_mesh.vertices,
        faces               =   raw_mesh.faces,
        attr_volume         =   raw_mesh.attrs,
        coords              =   raw_mesh.coords,
        attr_layout         =   raw_mesh.layout,
        voxel_size          =   raw_mesh.voxel_size,
        aabb                =   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], # 这里切掉了底部的圆盘
        decimation_target   =   simplify_target,
        texture_size        =   1024,
        remesh              =   True,  # 这里修复了拓扑错误
        remesh_band         =   1,
        remesh_project      =   0,
        verbose             =   False
    )
    

    
    temp_glb_path = f"{model_middle_dir}/sample.glb"
    glb_obj.export(temp_glb_path, extension_webp=True)
    

    # 重新加载这个干净的 GLB 为 Trimesh 对象
    mesh= trimesh.load(glb_obj)
    
    # # GLB 加载进来通常是 Scene，需要合并成单体 Mesh
    # if isinstance(clean_mesh_scene, trimesh.Scene):
    #     if len(clean_mesh_scene.geometry) == 0:
    #          clean_mesh = trimesh.Trimesh() 
    #     else:
    #          clean_mesh = trimesh.util.concatenate(clean_mesh_scene.dump())
    # else:
    #     clean_mesh = clean_mesh_scene


    

    # --- 修正 3: 导出最终文件 (使用 clean_mesh) ---
    # 导出！现在导出的是经过 o_voxel 清洗过的干净模型
    if str(export_format).lower() == "obj":
        _export_obj_local_assets(mesh, mesh_path)
    else:
        mesh.export(mesh_path, file_type=export_format) # model.obj
    _export_obj_local_assets(mesh, high_mesh_path)    # high_mesh.obj

    return video_path, mesh_path, high_mesh_path


def _load_trimesh_from_asset(path: str) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise RuntimeError(f"No mesh geometry found in {path}")
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise RuntimeError(f"Unsupported mesh asset type from {path}: {type(loaded)!r}")
    if mesh.is_empty:
        raise RuntimeError(f"Empty mesh from {path}")
    return mesh


def generate_3d_via_pixal3d(
    image: Image.Image,
    mask: Optional[Image.Image],
    temp_dir: str,
    export_format: str,
    seed: int = -1,
    *,
    pixal3d_python: str = "@OPG_PY@",
    pixal3d_script: str = "@ENGINE_DIR@/tools/pixal3d_generate_glb.py",
    pixal3d_repo: str = "@OVOW_ROOT@/Pixal3D-master",
    pixal3d_model_path: str = "@CKPTS@/public_ckpts/model/pix3d/TencentARC/Pixal3D",
    pixal3d_torch_home: str = "@CKPTS@/public_ckpts/model/pix3d/torch",
    pixal3d_hf_home: str = "@CKPTS@/public_ckpts/model/pix3d/hf_cache",
    pixal3d_naf_repo: str = "@CKPTS@/public_ckpts/model/pix3d/torch/hub/valeoai_NAF_main",
    pixal3d_dino_model_path: str = "@CKPTS@/extra/models/dinov3-vitl16-pretrain-lvd1689m",
    pixal3d_moge_model_path: str = "@CKPTS@/extra/MoGe2/checkpoints/moge-2-vitl-normal/model.pt",
    pixal3d_manual_fov: float = -1.0,
    pixal3d_resolution: int = 1024,
    pixal3d_decimation_target: int = 20000,
    pixal3d_texture_size: int = 1024,
    pixal3d_low_vram: bool = True,
):
    """Run local Pixal3D in its own conda environment and adapt its GLB to OnePose outputs."""
    if seed == -1:
        seed = np.random.randint(0, MAX_SEED)

    model_dir = os.path.join(temp_dir, "model")
    model_middle_dir = os.path.join(model_dir, "middle_file")
    os.makedirs(model_middle_dir, exist_ok=True)
    output_id = str(uuid.uuid4())

    input_path = f"{model_middle_dir}/{output_id}_pixal3d_input.png"
    glb_path = f"{model_dir}/model.glb"
    mesh_path = f"{model_dir}/model.{export_format}"
    high_mesh_path = f"{model_middle_dir}/{output_id}_high_mesh.obj"

    masked_input = _prepare_pixal3d_input_image(image, mask)
    masked_input.save(input_path)

    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": os.path.expandvars(os.path.expanduser(pixal3d_hf_home)),
            "TORCH_HOME": os.path.expandvars(os.path.expanduser(pixal3d_torch_home)),
            "PIXAL3D_MODEL_PATH": os.path.expandvars(os.path.expanduser(pixal3d_model_path)),
            "DINO_MODEL_PATH": os.path.expandvars(os.path.expanduser(pixal3d_dino_model_path)),
            "MOGE_MODEL_PATH": os.path.expandvars(os.path.expanduser(pixal3d_moge_model_path)),
            "ATTN_BACKEND": "flash_attn",
            "SPARSE_ATTN_BACKEND": "flash_attn",
            "HF_ENDPOINT": "https://hf-mirror.com",
        }
    )
    for proxy_name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(proxy_name, None)

    python_bin = os.path.expandvars(os.path.expanduser(pixal3d_python))
    script_path = os.path.expandvars(os.path.expanduser(pixal3d_script))
    repo_dir = os.path.expandvars(os.path.expanduser(pixal3d_repo))
    model_path = os.path.expandvars(os.path.expanduser(pixal3d_model_path))
    cmd = [
        python_bin,
        script_path,
        "--image",
        input_path,
        "--output",
        glb_path,
        "--seed",
        str(int(seed)),
        "--repo",
        repo_dir,
        "--model-path",
        model_path,
        "--dino-model-path",
        os.path.expandvars(os.path.expanduser(pixal3d_dino_model_path)),
        "--moge-model-path",
        os.path.expandvars(os.path.expanduser(pixal3d_moge_model_path)),
        "--torch-home",
        os.path.expandvars(os.path.expanduser(pixal3d_torch_home)),
        "--hf-home",
        os.path.expandvars(os.path.expanduser(pixal3d_hf_home)),
        "--naf-repo",
        os.path.expandvars(os.path.expanduser(pixal3d_naf_repo)),
        "--resolution",
        str(int(pixal3d_resolution)),
        "--decimation-target",
        str(int(pixal3d_decimation_target)),
        "--texture-size",
        str(int(pixal3d_texture_size)),
    ]
    if bool(pixal3d_low_vram):
        cmd.append("--low-vram")
    else:
        cmd.append("--no-low-vram")
    if float(pixal3d_manual_fov) > 0:
        cmd.extend(["--fov", str(float(pixal3d_manual_fov))])

    print(f"🚀 Running Pixal3D backend: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=current_dir, env=env, check=True)
    if not os.path.exists(glb_path):
        raise FileNotFoundError(f"Pixal3D did not produce GLB: {glb_path}")

    mesh = _load_trimesh_from_asset(glb_path)
    R = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    mesh.apply_transform(R)
    if str(export_format).lower() == "obj":
        _export_obj_local_assets(mesh, mesh_path)
    else:
        mesh.export(mesh_path, file_type=export_format)
    _export_obj_local_assets(mesh, high_mesh_path)
    return "", mesh_path, high_mesh_path


def generate_3d_via_recgen(
    image: Image.Image,
    mask: Optional[Image.Image],
    depth_path: str,
    intrinsics_3x3,
    temp_dir: str,
    export_format: str,
    seed: int = -1,
    *,
    recgen_python: str = "@OPG_PY@",
    recgen_script: str = "@ENGINE_DIR@/tools/recgen_generate_glb.py",
    recgen_repo: str = "@OVOW_ROOT@/recgen",
    recgen_model: str = "recgen_base.multiview_stereo",
    recgen_rot_x_deg: float = 0.0,
    recgen_torch_home: str = "",
):
    """遮挡分支:RecGen(RGB-D)只出完整 mesh;pose/scale 全程走 OVOW 统一管线(RoMa+FP)。

    recgen_torch_home: DINOv2 conditioner 走 torch.hub,需 TORCH_HOME 下有
    facebookresearch_dinov2_main + checkpoints(本机在 Boran/cache/torch);
    留空则继承当前进程 TORCH_HOME。

    subprocess 跑在 opg env(依赖兼容,见 tools/recgen_generate_glb.py 头注);
    RecGen 自带 pose/scale 一律丢弃,mesh 由 FoundationPose 重配准到 OVOW 系。
    depth_path 直接给 session_dir/depth 下锚帧 PNG(uint16 mm,RecGen 原生格式)。
    recgen_rot_x_deg: RecGen→OVOW canonical 朝向对齐,首个遮挡物体目视校准。
    """
    if seed == -1:
        seed = np.random.randint(0, MAX_SEED)

    model_dir = os.path.join(temp_dir, "model")
    model_middle_dir = os.path.join(model_dir, "middle_file")
    os.makedirs(model_middle_dir, exist_ok=True)
    output_id = str(uuid.uuid4())

    rgb_path = f"{model_middle_dir}/{output_id}_recgen_rgb.png"
    mask_path = f"{model_middle_dir}/{output_id}_recgen_mask.png"
    intr_path = f"{model_middle_dir}/{output_id}_recgen_K.json"
    out_mesh = f"{model_middle_dir}/{output_id}_recgen_mesh.obj"
    mesh_path = f"{model_dir}/model.{export_format}"
    high_mesh_path = f"{model_middle_dir}/{output_id}_high_mesh.obj"

    image.convert("RGB").save(rgb_path)
    if mask is not None:
        mask.convert("L").save(mask_path)
    else:
        Image.new("L", image.size, 255).save(mask_path)
    with open(intr_path, "w") as f:
        json.dump(np.asarray(intrinsics_3x3, dtype=float).tolist(), f)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if recgen_torch_home:
        env["TORCH_HOME"] = os.path.expandvars(os.path.expanduser(recgen_torch_home))

    cmd = [
        os.path.expandvars(os.path.expanduser(recgen_python)),
        os.path.expandvars(os.path.expanduser(recgen_script)),
        "--rgb", rgb_path,
        "--mask", mask_path,
        "--depth", os.path.abspath(os.path.expandvars(os.path.expanduser(depth_path))),
        "--intrinsics", intr_path,
        "--out", out_mesh,
        "--repo", os.path.expandvars(os.path.expanduser(recgen_repo)),
        "--model", recgen_model,
        "--seed", str(int(seed)),
    ]
    print(f"🚀 Running RecGen occlusion backend: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=current_dir, env=env, check=True)
    if not os.path.exists(out_mesh):
        raise FileNotFoundError(f"RecGen did not produce mesh: {out_mesh}")

    mesh = _load_trimesh_from_asset(out_mesh)
    if float(recgen_rot_x_deg) != 0.0:
        R = trimesh.transformations.rotation_matrix(np.deg2rad(float(recgen_rot_x_deg)), [1, 0, 0])
        mesh.apply_transform(R)
    if str(export_format).lower() == "obj":
        _export_obj_local_assets(mesh, mesh_path)
    else:
        mesh.export(mesh_path, file_type=export_format)
    _export_obj_local_assets(mesh, high_mesh_path)
    return "", mesh_path, high_mesh_path


def generate_3d(
    image: Image.Image,
    mask,
    temp_dir: str,
    export_format: str,
    seed: int = -1,
    ss_guidance_strength: float = 7.5,
    ss_sampling_steps: int = 12,
    slat_guidance_strength: float = 15,
    slat_sampling_steps: int = 25,
    is_occluded: bool = False,
):
    if seed == -1:
        seed = np.random.randint(0, MAX_SEED)
    if is_occluded:
        pipeline = get_amodal3r_pipeline()
        outputs = pipeline.run_multi_image(
            [image],
            [mask],
            seed=seed,
            formats=["mesh", "gaussian"],
            sparse_structure_sampler_params={
                "steps": ss_sampling_steps,
                "cfg_strength": ss_guidance_strength,
            },
            slat_sampler_params={
                "steps": slat_sampling_steps,
                "cfg_strength": slat_guidance_strength,
            },
        )
        generated_mesh = outputs["mesh"][0]
        generated_gs = outputs["gaussian"][0]
        model_dir = os.path.join(temp_dir, "model")
        model_middle_dir = os.path.join(model_dir, "middle_file")
        os.makedirs(model_middle_dir, exist_ok=True)
        output_id = str(uuid.uuid4())
        video_path = f"{model_middle_dir}/{output_id}_preview.mp4"
        mesh_path = f"{model_dir}/model.{export_format}"
        skip_preview, preview_res, preview_frames, preview_ssaa = _get_preview_settings()
        if not skip_preview:
            try:
                video_geo = render_utils.render_video(
                    generated_gs,
                    resolution=preview_res,
                    num_frames=preview_frames,
                    ssaa=preview_ssaa,
                )["color"]
                imageio.mimsave(video_path, video_geo, fps=15)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    print("⚠️ 预览渲染 OOM，跳过 preview video。")
                    video_path = ""
                    torch.cuda.empty_cache()
                else:
                    raise
        trimesh_mesh = postprocessing_utils.to_glb(
            generated_gs, generated_mesh, verbose=False
        )
    else:
        pipeline = get_hi3dgen_pipeline()
        outputs = pipeline.run(
            image,
            seed=seed,
            formats=["mesh", "gaussian"],
            preprocess_image=False,
            sparse_structure_sampler_params={
                "steps": ss_sampling_steps,
                "cfg_strength": ss_guidance_strength,
            },
            slat_sampler_params={
                "steps": slat_sampling_steps,
                "cfg_strength": slat_guidance_strength,
            },
        )
        generated_mesh = outputs["mesh"][0]
        generated_gs = outputs["gaussian"][0]
        model_dir = os.path.join(temp_dir, "model")
        model_middle_dir = os.path.join(model_dir, "middle_file")
        os.makedirs(model_middle_dir, exist_ok=True)
        output_id = str(uuid.uuid4())
        video_path = f"{model_middle_dir}/{output_id}_preview.mp4"
        mesh_path = f"{model_dir}/model.{export_format}"
        skip_preview, preview_res, preview_frames, preview_ssaa = _get_preview_settings()
        if not skip_preview:
            try:
                video_geo = render_utils_hi3dgen.render_video(
                    generated_mesh,
                    resolution=preview_res,
                    num_frames=preview_frames,
                    ssaa=preview_ssaa,
                )["color"]
                imageio.mimsave(video_path, video_geo, fps=15)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    print("⚠️ 预览渲染 OOM，跳过 preview video。")
                    video_path = ""
                    torch.cuda.empty_cache()
                else:
                    raise
        trimesh_mesh = postprocessing_utils_hi3dgen.to_trimesh(
            generated_gs, generated_mesh, verbose=False
        )
    R = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    trimesh_mesh.apply_transform(R)
    _export_obj_local_assets(trimesh_mesh, mesh_path)
    high_mesh_path = f"{model_middle_dir}/{output_id}_high_mesh.obj"
    save_mesh(generated_mesh, high_mesh_path)
    return video_path, mesh_path, high_mesh_path




def _export_obj_local_assets(mesh: trimesh.Trimesh, filename: str) -> None:
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    obj_stem = filename.stem
    mtl_name = f"{obj_stem}.mtl"
    obj_text, assets = trimesh.exchange.obj.export_obj(
        mesh,
        include_texture=True,
        return_texture=True,
        write_texture=False,
        mtl_name=mtl_name,
    )

    rewritten_assets = {}
    for asset_name, asset_data in assets.items():
        safe_name = Path(asset_name).name
        if safe_name != mtl_name:
            safe_name = f"{obj_stem}_{safe_name}"
        rewritten_assets[safe_name] = asset_data
        if safe_name != Path(asset_name).name:
            obj_text = obj_text.replace(Path(asset_name).name, safe_name)

    if mtl_name in rewritten_assets:
        mtl_text = rewritten_assets[mtl_name].decode("utf-8")
        for asset_name in assets:
            source_name = Path(asset_name).name
            target_name = f"{obj_stem}_{source_name}"
            if source_name != mtl_name and target_name in rewritten_assets:
                mtl_text = mtl_text.replace(source_name, target_name)
        rewritten_assets[mtl_name] = mtl_text.encode("utf-8")

    filename.write_text(obj_text, encoding="utf-8")
    for asset_name, asset_data in rewritten_assets.items():
        asset_path = filename.parent / asset_name
        asset_path.write_bytes(asset_data)


def save_mesh(mesh_result, filename):
    vertices = (
        mesh_result.vertices.cpu().numpy()
        if hasattr(mesh_result.vertices, "cpu")
        else mesh_result.vertices
    )
    faces = (
        mesh_result.faces.cpu().numpy()
        if hasattr(mesh_result.faces, "cpu")
        else mesh_result.faces
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh_result.vertex_attrs is not None:
        attrs = (
            mesh_result.vertex_attrs.cpu().numpy()
            if hasattr(mesh_result.vertex_attrs, "cpu")
            else mesh_result.vertex_attrs
        )
        mesh.visual.vertex_colors = attrs
    if str(filename).lower().endswith(".obj"):
        _export_obj_local_assets(mesh, filename)
    else:
        mesh.export(filename)


def recover_true_scale(
    normal_model_path: str,
    anchor_depth_name: str,
    anchor_intrinsic: List[List[float]],
    anchor_image_name: str,
    anchor_mask_name: str,
    output_dir: str,
):
    intrinsic_path = os.path.join(output_dir, "anchor_file")
    os.makedirs(intrinsic_path, exist_ok=True)
    intrinsic_file = os.path.join(intrinsic_path, "intrinsic.txt")
    np.savetxt(intrinsic_file, anchor_intrinsic, fmt="%.6f")
    mid_dir = os.path.join(output_dir, "mid_files")
    os.makedirs(mid_dir, exist_ok=True)
    scaled_mesh_path = os.path.join(mid_dir, "scaled_mesh.obj")
    scaled_mesh, pose, final_scale = recover_scale(
        normal_model_path,
        anchor_depth_name,
        anchor_image_name,
        anchor_mask_name,
        intrinsic_file,
        "test",
        mid_dir,
    )
    _export_obj_local_assets(scaled_mesh, scaled_mesh_path)
    return scaled_mesh_path, final_scale, pose


__all__ = [
    "SessionState",
    "VIDEO_FPS",
    "MAX_SEED",
    "prepare_session_from_video",
    "estimate_depth_intrinsic",
    "generate_final_mask",
    "mask_image",
    "generate_3d_viaT2",
    "generate_3d",
    "recover_true_scale",
    "get_seed",
    "convert_video_to_mp4",
    "get_trellis2_pipeline",
]
