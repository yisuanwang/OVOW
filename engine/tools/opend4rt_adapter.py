#!/usr/bin/env python3
"""OpenD4RT adapter for OnePoseviaGen tracker outputs.

This module intentionally keeps OpenD4RT imports lazy.  It writes the same
artifacts as ``pipeline_core.gpu_run_tracker``: ``results/result.npz``,
``depth/*.png`` and ``intrinsics.json``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


DEFAULT_D4RT_ROOT = Path(
    "@OVOW_ROOT@/Open-d4rt-main"
)
DEFAULT_D4RT_VARIANT = "OpenD4RT_32CLIP_9Dataset_NoAUG"
DEFAULT_D4RT_REPO_ID = "Lijiaxin0111/OpenD4RT"

_D4RT_MODEL: Optional[torch.nn.Module] = None
_D4RT_MODEL_KEY: Optional[Tuple[str, str, str]] = None
_D4RT_CFG: Any = None
_D4RT_INFER_MOD: Any = None
_D4RT_TASKS_MOD: Any = None


def _cfg_bool(cfg: Dict[str, Any], key: str, default: bool) -> bool:
    value = cfg.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _cfg_int(cfg: Dict[str, Any], key: str, default: int) -> int:
    try:
        return int(cfg.get(key, default))
    except Exception:
        return int(default)


def _cfg_float(cfg: Dict[str, Any], key: str, default: float) -> float:
    try:
        return float(cfg.get(key, default))
    except Exception:
        return float(default)


def _resolve_d4rt_paths(cfg: Dict[str, Any]) -> Tuple[Path, Path, Path, str]:
    root = Path(str(cfg.get("d4rt_root") or DEFAULT_D4RT_ROOT)).resolve()
    variant = str(cfg.get("d4rt_variant") or DEFAULT_D4RT_VARIANT)
    model_config = cfg.get("d4rt_model_config")
    ckpt_path = cfg.get("d4rt_ckpt_path")
    if model_config:
        model_config_path = Path(str(model_config)).resolve()
    else:
        model_config_path = root / "checkpoints" / variant / "model.yaml"
    if ckpt_path:
        ckpt = Path(str(ckpt_path)).resolve()
    else:
        ckpt = root / "checkpoints" / variant / "opend4rt.ckpt"
    return root, model_config_path, ckpt, variant


def _ensure_checkpoint(root: Path, ckpt: Path, variant: str, cfg: Dict[str, Any]) -> None:
    if ckpt.exists():
        return
    if not _cfg_bool(cfg, "d4rt_auto_download", True):
        raise FileNotFoundError(f"OpenD4RT checkpoint not found: {ckpt}")

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "huggingface_hub is required to auto-download OpenD4RT weights."
        ) from exc

    repo_id = str(cfg.get("d4rt_repo_id") or DEFAULT_D4RT_REPO_ID)
    print(f"⬇️ Downloading OpenD4RT checkpoint {variant} from {repo_id} ...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(root),
        allow_patterns=[
            f"checkpoints/{variant}/opend4rt.ckpt",
            f"checkpoints/{variant}/model.yaml",
        ],
    )
    if not ckpt.exists():
        raise FileNotFoundError(f"OpenD4RT checkpoint download did not create: {ckpt}")


def _import_d4rt(root: Path) -> Tuple[Any, Any, Any, Any]:
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from infer_track_3d import _infer_tracks, _unwrap_state_dict  # type: ignore
    from src.core import load_checkpoint, load_yaml_config  # type: ignore
    from src.eval import tasks as tasks_mod  # type: ignore
    from src.model import build_model  # type: ignore

    global _D4RT_INFER_MOD, _D4RT_TASKS_MOD
    _D4RT_INFER_MOD = sys.modules.get("infer_track_3d")
    _D4RT_TASKS_MOD = tasks_mod
    return _infer_tracks, _unwrap_state_dict, load_checkpoint, load_yaml_config, build_model


def _resolve_device(raw: str) -> torch.device:
    key = raw.strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if key == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("OpenD4RT requested CUDA but CUDA is not available.")
    return torch.device(key)


def _get_d4rt_model(cfg: Dict[str, Any]) -> Tuple[torch.nn.Module, Any, Any]:
    root, model_config_path, ckpt, variant = _resolve_d4rt_paths(cfg)
    if not root.exists():
        raise FileNotFoundError(f"OpenD4RT root not found: {root}")
    if not model_config_path.exists():
        raise FileNotFoundError(f"OpenD4RT model config not found: {model_config_path}")
    _ensure_checkpoint(root, ckpt, variant, cfg)

    device = _resolve_device(str(cfg.get("d4rt_device") or "auto"))
    key = (str(model_config_path), str(ckpt), str(device))

    global _D4RT_MODEL, _D4RT_MODEL_KEY, _D4RT_CFG
    if _D4RT_MODEL is not None and _D4RT_MODEL_KEY == key:
        return _D4RT_MODEL, _D4RT_CFG, _D4RT_INFER_MOD

    print(f"🚀 Loading OpenD4RT model: config={model_config_path}, ckpt={ckpt}")
    _infer_tracks, _unwrap_state_dict, load_checkpoint, load_yaml_config, build_model = _import_d4rt(root)
    cfg_node = load_yaml_config(model_config_path)
    model = build_model(cfg_node["model"]).eval()
    payload = load_checkpoint(ckpt, map_location="cpu")
    state_dict = _unwrap_state_dict(payload)
    if not state_dict:
        raise RuntimeError(f"No model weights found in OpenD4RT checkpoint: {ckpt}")
    load_result = model.load_state_dict(state_dict, strict=False)
    print(
        "✅ OpenD4RT checkpoint loaded "
        f"(missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)})"
    )
    model.to(device).eval()

    _D4RT_MODEL = model
    _D4RT_MODEL_KEY = key
    _D4RT_CFG = cfg_node
    return model, cfg_node, _D4RT_INFER_MOD


def _load_rgb_sequence(temp_dir: str) -> Tuple[List[str], np.ndarray]:
    rgb_dir = Path(temp_dir) / "rgb"
    rgb_paths = sorted(str(p) for p in rgb_dir.glob("*.jpg"))
    if not rgb_paths:
        raise FileNotFoundError(f"No RGB frames found in {rgb_dir}")
    frames: List[np.ndarray] = []
    for path in rgb_paths:
        frame = cv2.imread(path)
        if frame is None:
            raise FileNotFoundError(f"Failed to read RGB frame: {path}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return rgb_paths, np.stack(frames, axis=0)




def _pad_video_min_frames(video_rgb: np.ndarray, min_frames: int = 2) -> np.ndarray:
    if video_rgb.shape[0] >= int(min_frames):
        return video_rgb
    pads = [video_rgb]
    while sum(item.shape[0] for item in pads) < int(min_frames):
        pads.append(video_rgb[-1:])
    return np.concatenate(pads, axis=0)[: int(min_frames)]

def _resize_video(video_rgb: np.ndarray, image_hw: Tuple[int, int]) -> np.ndarray:
    h, w = image_hw
    resized = [
        cv2.resize(
            frame,
            (w, h),
            interpolation=cv2.INTER_AREA if frame.shape[0] >= h else cv2.INTER_LINEAR,
        )
        for frame in video_rgb
    ]
    return np.stack(resized, axis=0).astype(np.uint8)


def _load_union_mask(temp_dir: str, video_name: str, h: int, w: int) -> Optional[np.ndarray]:
    mask_path = Path(temp_dir) / f"{video_name}.png"
    if not mask_path.exists():
        return None
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def _grid_uv(
    width: int,
    height: int,
    cols: int,
    rows: int,
    margin_ratio: float = 0.01,
    mask: Optional[np.ndarray] = None,
    max_points: int = 0,
) -> np.ndarray:
    cols = max(1, int(cols))
    rows = max(1, int(rows))
    margin_x = float(max(width - 1, 0)) * float(np.clip(margin_ratio, 0.0, 0.45))
    margin_y = float(max(height - 1, 0)) * float(np.clip(margin_ratio, 0.0, 0.45))
    xs = np.linspace(margin_x, float(max(width - 1, 0)) - margin_x, num=cols, dtype=np.float32)
    ys = np.linspace(margin_y, float(max(height - 1, 0)) - margin_y, num=rows, dtype=np.float32)
    xy = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
    if mask is not None:
        xi = np.clip(np.rint(xy[:, 0]).astype(np.int64), 0, width - 1)
        yi = np.clip(np.rint(xy[:, 1]).astype(np.int64), 0, height - 1)
        keep = mask[yi, xi]
        xy = xy[keep]
    if max_points > 0 and xy.shape[0] > max_points:
        pick = np.linspace(0, xy.shape[0] - 1, num=max_points, dtype=np.int64)
        xy = xy[pick]
    uv = np.empty_like(xy, dtype=np.float32)
    uv[:, 0] = xy[:, 0] / float(max(width - 1, 1))
    uv[:, 1] = xy[:, 1] / float(max(height - 1, 1))
    return np.clip(uv, 0.0, 1.0).astype(np.float32)


def _torch_video(video_model_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    return (
        torch.from_numpy(video_model_rgb)
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
        .unsqueeze(0)
        / 255.0
    )


def _aspect_tensor(video_model_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    aspect = np.asarray(
        [[float(video_model_rgb.shape[2]) / float(max(1, video_model_rgb.shape[1]))]],
        dtype=np.float32,
    )
    return torch.from_numpy(aspect).to(device=device, dtype=torch.float32)


def _infer_frame_depth_queries(
    model: torch.nn.Module,
    video_model_rgb: np.ndarray,
    uv_grid: np.ndarray,
    query_chunk_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if _D4RT_INFER_MOD is None or _D4RT_TASKS_MOD is None:
        raise RuntimeError("OpenD4RT modules are not initialized.")
    device = next(model.parameters()).device
    video_tensor = _torch_video(video_model_rgb, device)
    aspect = _aspect_tensor(video_model_rgb, device)
    num_frames = int(video_model_rgb.shape[0])
    num_grid = int(uv_grid.shape[0])
    clip_frames = int(_D4RT_INFER_MOD._model_clip_frames(model))  # type: ignore[attr-defined]

    xyz = np.full((num_frames, num_grid, 3), np.nan, dtype=np.float32)
    uv_out = np.full((num_frames, num_grid, 2), np.nan, dtype=np.float32)
    conf = np.full((num_frames, num_grid), np.nan, dtype=np.float32)

    def run_clip(clip_indices: np.ndarray, assignments: List[Tuple[int, int]]) -> None:
        video_clip = video_tensor[:, clip_indices]
        memory = _D4RT_TASKS_MOD._encode_model_memory(model=model, video_b=video_clip, aspect_b=aspect)
        for global_t, local_t in assignments:
            query = {
                "u": torch.from_numpy(uv_grid[:, 0]).to(device=device, dtype=torch.float32).view(1, -1),
                "v": torch.from_numpy(uv_grid[:, 1]).to(device=device, dtype=torch.float32).view(1, -1),
                "t_src": torch.full((1, num_grid), int(local_t), device=device, dtype=torch.long),
                "t_tgt": torch.full((1, num_grid), int(local_t), device=device, dtype=torch.long),
                "t_cam": torch.full((1, num_grid), int(local_t), device=device, dtype=torch.long),
            }
            pred = _D4RT_TASKS_MOD._run_model_for_queries(
                model=model,
                video_b=video_clip,
                aspect_b=aspect,
                query={k: v.reshape(-1) for k, v in query.items()},
                chunk_size=max(1, int(query_chunk_size)),
                memory_b=memory,
            )
            xyz[global_t] = pred["xyz_3d"].numpy().astype(np.float32)
            uv_out[global_t] = pred["uv_2d"].numpy().astype(np.float32)
            if "confidence" in pred:
                conf[global_t] = pred["confidence"].numpy().astype(np.float32)

    with torch.no_grad():
        if num_frames <= clip_frames:
            run_clip(np.arange(num_frames, dtype=np.int64), [(t, t) for t in range(num_frames)])
        else:
            by_clip: Dict[Tuple[int, ...], List[Tuple[int, int]]] = {}
            for t in range(num_frames):
                clip_indices = _D4RT_INFER_MOD._make_anchor_clip_indices(  # type: ignore[attr-defined]
                    num_frames=num_frames,
                    clip_frames=clip_frames,
                    target_idx=t,
                    source_idx=t,
                )
                local_t = int(np.flatnonzero(clip_indices == t)[0])
                by_clip.setdefault(tuple(int(v) for v in clip_indices.tolist()), []).append((t, local_t))
            for clip_key, assignments in by_clip.items():
                run_clip(np.asarray(clip_key, dtype=np.int64), assignments)
    return xyz, uv_out, conf


def _estimate_intrinsics_from_local(
    xyz_local: np.ndarray,
    uv_norm: np.ndarray,
    image_hw: Tuple[int, int],
) -> np.ndarray:
    if _D4RT_TASKS_MOD is not None:
        try:
            fx, fy, cx, cy = _D4RT_TASKS_MOD._estimate_intrinsics_params_from_predictions(
                xyz_local,
                uv_norm,
                image_hw,
            )
            if np.isfinite([fx, fy, cx, cy]).all() and fx > 1e-6 and fy > 1e-6:
                return np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        except Exception:
            pass
    h, w = image_hw
    return np.asarray(
        [[max(w, h), 0.0, 0.5 * (w - 1)], [0.0, max(w, h), 0.5 * (h - 1)], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _rigid_world_to_camera(src_world: np.ndarray, dst_cam: np.ndarray) -> Optional[np.ndarray]:
    src = np.asarray(src_world, dtype=np.float64)
    dst = np.asarray(dst_cam, dtype=np.float64)
    valid = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src = src[valid]
    dst = dst[valid]
    if src.shape[0] < 6:
        return None
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = src_c.T @ dst_c / float(src.shape[0])
    try:
        u, _, vt = np.linalg.svd(cov)
    except np.linalg.LinAlgError:
        return None
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    trans = dst_mean - rot @ src_mean
    if not (np.isfinite(rot).all() and np.isfinite(trans).all()):
        return None
    ext = np.eye(4, dtype=np.float32)
    ext[:3, :3] = rot.astype(np.float32)
    ext[:3, 3] = trans.astype(np.float32)
    return ext


def _dense_depth_from_grid(
    z_grid: np.ndarray,
    valid_grid: np.ndarray,
    image_hw: Tuple[int, int],
    min_valid: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image_hw
    z = np.asarray(z_grid, dtype=np.float32).copy()
    valid = np.asarray(valid_grid, dtype=bool) & np.isfinite(z) & (z > 1e-6)
    if int(valid.sum()) < int(min_valid):
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)
    fill = float(np.median(z[valid]))
    z[~valid] = fill
    depth = cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    conf = cv2.resize(valid.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    depth[depth < 0.0] = 0.0
    return depth, conf


def run_opend4rt_tracker(
    temp_dir: str,
    video_name: str,
    grid_size: int,
    vo_points: int,
    fps: int,
    tracker_cfg: Optional[Dict[str, Any]] = None,
) -> List[str]:
    del fps  # RGB frames have already been sampled by OnePoseviaGen.
    cfg = tracker_cfg or {}
    model, cfg_node, infer_mod = _get_d4rt_model(cfg)
    if infer_mod is None:
        raise RuntimeError("OpenD4RT infer module is unavailable.")

    image_size = cfg_node.get_path("model.input.image_size", [256, 256])
    model_h, model_w = int(image_size[0]), int(image_size[1])
    query_chunk_size = _cfg_int(cfg, "d4rt_query_chunk_size", 1024)
    depth_grid_size = max(8, _cfg_int(cfg, "d4rt_depth_grid_size", 64))
    max_track_queries = _cfg_int(cfg, "d4rt_max_track_queries", max(int(vo_points), 2048))
    camera_grid_size = max(4, _cfg_int(cfg, "d4rt_camera_grid_size", 32))
    max_camera_queries = _cfg_int(cfg, "d4rt_max_camera_queries", camera_grid_size * camera_grid_size)
    min_confidence = _cfg_float(cfg, "d4rt_min_confidence", -1.0)
    debug = _cfg_bool(cfg, "d4rt_debug", True)

    rgb_paths, video_rgb = _load_rgb_sequence(temp_dir)
    num_frames, h, w = video_rgb.shape[:3]
    video_model_rgb_raw = _resize_video(video_rgb, (model_h, model_w))
    video_model_rgb = _pad_video_min_frames(video_model_rgb_raw, min_frames=2)
    mask = _load_union_mask(temp_dir, video_name, h, w)

    track_uv = _grid_uv(
        width=w,
        height=h,
        cols=max(1, int(grid_size)),
        rows=max(1, int(grid_size)),
        margin_ratio=_cfg_float(cfg, "d4rt_track_margin_ratio", 0.01),
        mask=mask,
        max_points=max_track_queries,
    )
    if track_uv.shape[0] == 0:
        track_uv = _grid_uv(w, h, max(1, int(grid_size)), max(1, int(grid_size)), max_points=max_track_queries)
    depth_uv = _grid_uv(
        width=w,
        height=h,
        cols=depth_grid_size,
        rows=depth_grid_size,
        margin_ratio=_cfg_float(cfg, "d4rt_depth_margin_ratio", 0.0),
        mask=None,
        max_points=0,
    )
    camera_uv = _grid_uv(
        width=w,
        height=h,
        cols=camera_grid_size,
        rows=camera_grid_size,
        margin_ratio=_cfg_float(cfg, "d4rt_camera_margin_ratio", 0.02),
        mask=None,
        max_points=max_camera_queries,
    )

    print(
        "🎯 OpenD4RT inference: "
        f"frames={num_frames}, image={h}x{w}, model={model_h}x{model_w}, "
        f"track_queries={track_uv.shape[0]}, camera_queries={camera_uv.shape[0]}, "
        f"depth_grid={depth_grid_size}x{depth_grid_size}"
    )
    track_payload = infer_mod._infer_tracks(
        model=model,
        video_model_rgb=video_model_rgb,
        query_uv_norm=track_uv,
        query_chunk_size=query_chunk_size,
    )

    tracks_ref0 = np.asarray(track_payload["tracks_xyz_ref0"], dtype=np.float32)[:, :num_frames]
    tracks_local = np.asarray(track_payload["tracks_xyz_local"], dtype=np.float32)[:, :num_frames]
    tracks_uv = np.asarray(track_payload["tracks_uv_norm"], dtype=np.float32)[:, :num_frames]
    tracks_vis = np.asarray(track_payload["tracks_visibility"], dtype=bool)[:, :num_frames]
    tracks_conf = np.asarray(track_payload["tracks_confidence"], dtype=np.float32)[:, :num_frames]
    if min_confidence >= 0.0:
        tracks_vis &= np.nan_to_num(tracks_conf, nan=-1.0) >= min_confidence

    camera_payload = infer_mod._infer_tracks(
        model=model,
        video_model_rgb=video_model_rgb,
        query_uv_norm=camera_uv,
        query_chunk_size=query_chunk_size,
    )
    camera_ref0 = np.asarray(camera_payload["tracks_xyz_ref0"], dtype=np.float32)[:, :num_frames]
    camera_local = np.asarray(camera_payload["tracks_xyz_local"], dtype=np.float32)[:, :num_frames]
    camera_vis = np.asarray(camera_payload["tracks_visibility"], dtype=bool)[:, :num_frames]
    camera_conf = np.asarray(camera_payload["tracks_confidence"], dtype=np.float32)[:, :num_frames]
    if min_confidence >= 0.0:
        camera_vis &= np.nan_to_num(camera_conf, nan=-1.0) >= min_confidence

    depth_xyz, depth_uv_out, depth_conf = _infer_frame_depth_queries(
        model=model,
        video_model_rgb=video_model_rgb,
        uv_grid=depth_uv,
        query_chunk_size=query_chunk_size,
    )
    depth_xyz = depth_xyz[:num_frames]
    depth_uv_out = depth_uv_out[:num_frames]
    depth_conf = depth_conf[:num_frames]
    depth_rows = depth_grid_size
    depth_cols = depth_grid_size
    depths = np.zeros((num_frames, h, w), dtype=np.float32)
    confs_depth = np.zeros_like(depths, dtype=np.float32)
    intrinsics = np.zeros((num_frames, 3, 3), dtype=np.float32)
    extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None, ...], num_frames, axis=0)

    prev_ext = np.eye(4, dtype=np.float32)
    for frame_idx in range(num_frames):
        local_xyz = depth_xyz[frame_idx]
        local_uv = depth_uv_out[frame_idx]
        if not np.isfinite(local_uv).all():
            local_uv = depth_uv
        intrinsics[frame_idx] = _estimate_intrinsics_from_local(local_xyz, local_uv, (h, w))

        z = local_xyz[:, 2].reshape(depth_rows, depth_cols)
        valid = np.isfinite(z) & (z > 1e-6)
        if min_confidence >= 0.0:
            valid &= np.nan_to_num(depth_conf[frame_idx], nan=-1.0).reshape(depth_rows, depth_cols) >= min_confidence
        depths[frame_idx], confs_depth[frame_idx] = _dense_depth_from_grid(z, valid, (h, w))

        visible = camera_vis[:, frame_idx]
        if min_confidence >= 0.0:
            visible &= np.nan_to_num(camera_conf[:, frame_idx], nan=-1.0) >= min_confidence
        ext = _rigid_world_to_camera(camera_ref0[:, frame_idx][visible], camera_local[:, frame_idx][visible])
        if ext is None:
            ext = prev_ext.copy()
        extrinsics[frame_idx] = ext
        prev_ext = ext

    result_dir = Path(temp_dir) / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    video_np = (video_rgb.transpose(0, 3, 1, 2).astype(np.float32) / 255.0).astype(np.float32)
    np.savez(
        result_dir / "result.npz",
        coords=np.transpose(tracks_ref0, (1, 0, 2)).astype(np.float32),
        extrinsics=extrinsics.astype(np.float32),
        intrinsics=intrinsics.astype(np.float32),
        depths=depths.astype(np.float32),
        video=video_np,
        visibs=np.transpose(tracks_vis.astype(np.float32), (1, 0)).astype(np.float32),
        confs=np.transpose(np.nan_to_num(tracks_conf, nan=0.0), (1, 0)).astype(np.float32),
        confs_depth=confs_depth.astype(np.float32),
        d4rt_tracks_uv_norm=np.transpose(tracks_uv, (1, 0, 2)).astype(np.float32),
        d4rt_query_uv_norm=track_uv.astype(np.float32),
    )

    depth_dir = Path(temp_dir) / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    depth_paths: List[str] = []
    for frame_idx in range(num_frames):
        depth_uint16 = np.clip(depths[frame_idx] * 1000.0, 0, np.iinfo(np.uint16).max).astype(np.uint16)
        depth_path = depth_dir / f"{frame_idx:06d}.png"
        cv2.imwrite(str(depth_path), depth_uint16)
        depth_paths.append(str(depth_path))

    with (Path(temp_dir) / "intrinsics.json").open("w", encoding="utf-8") as handle:
        json.dump({str(i): intrinsics[i].tolist() for i in range(num_frames)}, handle, indent=2)

    if debug:
        debug_payload = {
            "backend": "opend4rt",
            "num_frames": int(num_frames),
            "rgb_size": [int(h), int(w)],
            "model_size": [int(model_h), int(model_w)],
            "model_frames_padded": int(video_model_rgb.shape[0]),
            "track_queries": int(track_uv.shape[0]),
            "camera_queries": int(camera_uv.shape[0]),
            "depth_grid_size": int(depth_grid_size),
            "query_chunk_size": int(query_chunk_size),
            "clip_frames": int(np.asarray(track_payload.get("clip_frames", 0)).reshape(-1)[0]),
            "depth_valid_ratio_median": float(np.median(confs_depth > 0.5)),
            "track_visible_ratio": float(np.mean(tracks_vis)) if tracks_vis.size else 0.0,
            "camera_visible_ratio": float(np.mean(camera_vis)) if camera_vis.size else 0.0,
        }
        with (result_dir / "opend4rt_manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(debug_payload, handle, indent=2)
    return depth_paths
