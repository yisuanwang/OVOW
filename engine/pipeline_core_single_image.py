#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image

from pipeline_core import (  # type: ignore
    SessionState,
    _estimate_depth_with_da3,
    _get_vggt4track_model,
    _get_env_target_size,
    _write_depth_and_intrinsics,
    create_user_temp_dir,
    numpy_to_base64,
    preprocess_image,
)


def _load_image_tensor(image_path: str) -> torch.Tensor:
    img = Image.open(image_path)
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).float().unsqueeze(0)

    h, w = tensor.shape[2:]
    target_size = _get_env_target_size(None)
    if target_size:
        scale = target_size / float(min(h, w))
        if scale != 1.0:
            new_h = max(2, int(h * scale) // 2 * 2)
            new_w = max(2, int(w * scale) // 2 * 2)
            tensor = torch.nn.functional.interpolate(
                tensor,
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
            )
    if target_size is None:
        target_size = int(tensor.shape[3])
    tensor = preprocess_image(tensor, target_size=target_size, keep_ratio=True)
    return tensor.unsqueeze(0)


def prepare_session_from_image(image_path: str, scene_name: Optional[str] = None) -> SessionState:
    src = Path(image_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    temp_dir = Path(create_user_temp_dir()).resolve()
    image_name = str(scene_name or src.stem)
    input_copy = temp_dir / f"input_image{src.suffix.lower() or '.png'}"
    shutil.copy2(src, input_copy)

    video_tensor = _load_image_tensor(str(src))
    rgb_dir = temp_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = rgb_dir / "000000.jpg"
    img_tensor = video_tensor[0, 0]
    if img_tensor.max() > 1.0:
        img_tensor = (img_tensor / 255.0).clamp(0.0, 1.0)
    save_image(img_tensor, str(rgb_path))

    rgb_preview = cv2.imread(str(rgb_path))
    if rgb_preview is None:
        raise RuntimeError(f"Failed to read preprocessed image: {rgb_path}")
    rgb_preview = cv2.cvtColor(rgb_preview, cv2.COLOR_BGR2RGB)
    frame_data = {
        "data": numpy_to_base64(rgb_preview),
        "shape": list(rgb_preview.shape),
        "dtype": str(rgb_preview.dtype),
        "temp_dir": str(temp_dir),
        "video_name": image_name,
        "video_path": str(src),
        "image_path": str(src),
        "input_image_copy": str(input_copy),
        "input_type": "image",
    }
    with (temp_dir / "frame_meta.json").open("w", encoding="utf-8") as f:
        json.dump(frame_data, f, indent=2)

    return SessionState(temp_dir=str(temp_dir), video_name=image_name, video_path=str(src), fps=1)


@torch.inference_mode()
def _estimate_depth_with_vggt_single_frame(state: SessionState) -> List[str]:
    rgb_dir = Path(state.temp_dir) / "rgb"
    rgb_paths = sorted(str(p) for p in rgb_dir.glob("*.jpg"))
    if not rgb_paths:
        raise FileNotFoundError(f"No RGB frames found under {rgb_dir}")

    video_tensor = _load_image_tensor(rgb_paths[0]).cuda()
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        predictions = _get_vggt4track_model()(video_tensor / 255.0)

    depths = predictions["points_map"][0, ..., 2].detach().float().cpu().numpy()
    intrs = predictions["intrs"][0].detach().float().cpu().numpy()
    extrs = predictions["poses_pred"][0].detach().float().cpu().numpy()

    if depths.ndim == 2:
        depths = depths[None, ...]
    if intrs.ndim == 2:
        intrs = intrs[None, ...]
    if extrs.ndim == 2:
        extrs = extrs[None, ...]

    return _write_depth_and_intrinsics(
        state.temp_dir,
        depths.astype(np.float32),
        intrs.astype(np.float32),
        extrs.astype(np.float32),
        rgb_paths,
        raw_cloud_tag="vggt_single_raw",
    )


def estimate_depth_intrinsic_from_image(
    state: SessionState,
    grid_size: int,
    vo_points: int,
    processing_mode: str,
    tracker_cfg: Optional[Dict] = None,
) -> List[str]:
    del grid_size, vo_points
    tracker_cfg = tracker_cfg or {}
    mode = str(processing_mode or "offline").strip().lower()
    if mode in {"da3", "da3_direct", "da3_init"}:
        model_path = tracker_cfg.get("da3_model_path", "depth-anything/DA3NESTED-GIANT-LARGE")
        process_res = int(tracker_cfg.get("da3_process_res", 518))
        use_ray_pose = bool(tracker_cfg.get("da3_use_ray_pose", False))
        export_raw_cloud = bool(tracker_cfg.get("da3_debug_depth", False))
        return _estimate_depth_with_da3(
            state,
            model_path=model_path,
            process_res=process_res,
            use_ray_pose=use_ray_pose,
            export_raw_cloud=export_raw_cloud,
        )
    return _estimate_depth_with_vggt_single_frame(state)
