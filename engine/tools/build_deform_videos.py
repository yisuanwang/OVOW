#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build per-object masked videos for deform objects.")
    parser.add_argument("--summary", type=Path, required=True, help="mask summary json (metadata/*_mask_summary.json)")
    parser.add_argument("--output-root", type=Path, required=True, help="output root for motion324 inputs")
    parser.add_argument("--video-path", type=Path, default=None, help="override video path")
    parser.add_argument(
        "--objects",
        type=str,
        default="",
        help="comma-separated object names to process (default: all deform)",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="deform",
        help="category name to select (default: deform)",
    )
    parser.add_argument(
        "--normalize-zoom",
        type=str,
        default="0",
        help="enable zoom normalization before writing masked videos (true/false/1/0)",
    )
    parser.add_argument(
        "--normalize-target-ratio",
        type=float,
        default=0.65,
        help="target object size ratio relative to output side when normalize is enabled",
    )
    parser.add_argument(
        "--normalize-smooth",
        type=int,
        default=7,
        help="temporal smoothing window for normalize parameters (odd number)",
    )
    parser.add_argument(
        "--normalize-out-size",
        type=int,
        default=512,
        help="output square size for normalized masked videos",
    )
    parser.add_argument(
        "--normalize-min-box",
        type=int,
        default=8,
        help="minimum bbox side in pixels to treat a mask as valid",
    )
    parser.add_argument(
        "--normalize-min-scale",
        type=float,
        default=0.4,
        help="minimum allowed normalization scale",
    )
    parser.add_argument(
        "--normalize-max-scale",
        type=float,
        default=2.5,
        help="maximum allowed normalization scale",
    )
    return parser.parse_args()


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _load_summary(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text())


def _mask_path(mask_dir: Path, frame_id: int) -> Path:
    return mask_dir / f"frame_{frame_id:06d}.png"


def _parse_boolish(value: str) -> bool:
    v = str(value).strip().lower()
    if v in {"1", "true", "yes", "on"}:
        return True
    if v in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def _ensure_odd_positive(value: int) -> int:
    out = max(1, int(value))
    if out % 2 == 0:
        out += 1
    return out


def _parse_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    if stem.startswith("frame_"):
        stem = stem[len("frame_") :]
    try:
        return int(stem)
    except Exception:
        return None


def _infer_mask_frame_count(mask_dir: Path) -> int:
    max_frame = -1
    for p in sorted(mask_dir.glob("frame_*.png")):
        frame_id = _parse_frame_id(p)
        if frame_id is None:
            continue
        max_frame = max(max_frame, frame_id)
    return max_frame + 1 if max_frame >= 0 else 0


def _load_mask(mask_dir: Path, frame_id: int, width: int, height: int) -> np.ndarray:
    mask_path = _mask_path(mask_dir, frame_id)
    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros((height, width), dtype=np.uint8)
    else:
        mask = np.zeros((height, width), dtype=np.uint8)
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask


def _bbox_from_mask(mask: np.ndarray, min_box: int) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    x0 = int(xs.min())
    x1 = int(xs.max())
    y0 = int(ys.min())
    y1 = int(ys.max())
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    if max(bw, bh) < int(min_box):
        return None
    return x0, y0, bw, bh


def _fill_missing_with_interp(values: np.ndarray, valid: np.ndarray, fallback: float) -> np.ndarray:
    out = values.astype(np.float32).copy()
    if out.size == 0:
        return out
    if np.any(valid):
        idx = np.arange(out.shape[0], dtype=np.float32)
        out[~valid] = np.interp(idx[~valid], idx[valid], out[valid])
    else:
        out.fill(float(fallback))
    return out


def _median_filter_1d(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0 or window <= 1:
        return values.astype(np.float32).copy()
    radius = window // 2
    out = np.empty_like(values, dtype=np.float32)
    for i in range(values.shape[0]):
        left = max(0, i - radius)
        right = min(values.shape[0], i + radius + 1)
        out[i] = float(np.median(values[left:right]))
    return out


def _moving_average_1d(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0 or window <= 1:
        return values.astype(np.float32).copy()
    pad = window // 2
    kernel = np.ones(window, dtype=np.float32) / float(window)
    padded = np.pad(values.astype(np.float32), (pad, pad), mode="edge")
    out = np.convolve(padded, kernel, mode="valid")
    return out.astype(np.float32)


def _smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size == 0:
        return values.astype(np.float32).copy()
    med = _median_filter_1d(values, window)
    return _moving_average_1d(med, window)


def _build_normalization_params(
    mask_dir: Path,
    num_frames: int,
    width: int,
    height: int,
    out_size: int,
    target_ratio: float,
    smooth_window: int,
    min_box: int,
    min_scale: float,
    max_scale: float,
) -> Dict[str, object]:
    cxs = np.full(num_frames, np.nan, dtype=np.float32)
    cys = np.full(num_frames, np.nan, dtype=np.float32)
    sizes = np.full(num_frames, np.nan, dtype=np.float32)
    valid = np.zeros(num_frames, dtype=bool)
    bboxes = np.full((num_frames, 4), -1, dtype=np.int32)

    for frame_id in range(num_frames):
        mask = _load_mask(mask_dir, frame_id, width, height)
        bbox = _bbox_from_mask(mask, min_box=min_box)
        if bbox is None:
            continue
        x0, y0, bw, bh = bbox
        bboxes[frame_id] = np.array([x0, y0, bw, bh], dtype=np.int32)
        cxs[frame_id] = float(x0 + bw * 0.5)
        cys[frame_id] = float(y0 + bh * 0.5)
        sizes[frame_id] = float(max(bw, bh))
        valid[frame_id] = True

    default_size = float(max(min_box, min(width, height) * 0.5))
    cxs_filled = _fill_missing_with_interp(cxs, valid, fallback=float(width) * 0.5)
    cys_filled = _fill_missing_with_interp(cys, valid, fallback=float(height) * 0.5)
    sizes_filled = _fill_missing_with_interp(sizes, valid, fallback=default_size)

    target_size = max(1.0, float(out_size) * float(target_ratio))
    scales = target_size / np.maximum(sizes_filled, 1.0)
    scales = np.clip(scales, float(min_scale), float(max_scale)).astype(np.float32)

    smooth_window = _ensure_odd_positive(smooth_window)
    scales_sm = _smooth_series(scales, smooth_window)
    cxs_sm = _smooth_series(cxs_filled, smooth_window)
    cys_sm = _smooth_series(cys_filled, smooth_window)

    return {
        "scale": scales_sm,
        "cx": cxs_sm,
        "cy": cys_sm,
        "valid": valid,
        "bboxes": bboxes,
        "smooth_window": smooth_window,
    }


def main() -> None:
    args = parse_args()
    summary = _load_summary(args.summary)
    normalize_zoom = _parse_boolish(args.normalize_zoom)

    video_path = Path(args.video_path) if args.video_path else Path(str(summary.get("video", "")))
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    video_name = str(summary.get("video_name", video_path.stem))
    objects = summary.get("objects", [])
    if not isinstance(objects, list):
        objects = []

    selected = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name", ""))
        category = str(obj.get("category", "")).lower()
        if category != args.category:
            continue
        selected.append(obj)

    if args.objects.strip():
        allow = {x.strip() for x in args.objects.split(",") if x.strip()}
        selected = [o for o in selected if str(o.get("name", "")) in allow]

    out_root = args.output_root / video_name
    _ensure_dir(out_root)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(summary.get("fps", cap.get(cv2.CAP_PROP_FPS) or 10.0))
    width = int(summary.get("width", 0) or cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(summary.get("height", 0) or cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    num_frames = int(summary.get("num_frames", 0) or cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if width <= 0 or height <= 0:
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError(f"Failed to read first frame: {video_path}")
        height, width = first_frame.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    param_frames = num_frames if num_frames > 0 else cap_frame_count
    if param_frames <= 0:
        param_frames = 0
        for obj in selected:
            name = str(obj.get("name", ""))
            mask_dir_raw = str(obj.get("masks_dir", "") or "").strip()
            mask_dir = Path(mask_dir_raw) if mask_dir_raw else Path("")
            if not mask_dir_raw or not mask_dir.exists():
                mask_dir = Path(str(summary.get("mask_root", ""))) / name
            param_frames = max(param_frames, _infer_mask_frame_count(mask_dir))
    if param_frames <= 0:
        param_frames = 1

    out_size = max(32, int(args.normalize_out_size))
    smooth_window = _ensure_odd_positive(args.normalize_smooth)
    target_ratio = float(args.normalize_target_ratio)
    if target_ratio <= 0.0:
        raise ValueError("--normalize-target-ratio must be > 0")
    min_box = max(1, int(args.normalize_min_box))
    min_scale = max(1e-4, float(args.normalize_min_scale))
    max_scale = max(min_scale, float(args.normalize_max_scale))

    writers: Dict[str, cv2.VideoWriter] = {}
    metas: Dict[str, Dict[str, object]] = {}
    norm_params_by_name: Dict[str, Dict[str, object]] = {}
    normalize_meta_paths: Dict[str, Path] = {}
    writer_width = out_size if normalize_zoom else width
    writer_height = out_size if normalize_zoom else height

    for obj in selected:
        name = str(obj.get("name", ""))
        mask_dir_raw = str(obj.get("masks_dir", "") or "").strip()
        if mask_dir_raw:
            mask_dir = Path(mask_dir_raw)
        else:
            mask_dir = Path("")
        if not mask_dir_raw or not mask_dir.exists():
            mask_dir = Path(str(summary.get("mask_root", ""))) / name
        obj_dir = out_root / name
        _ensure_dir(obj_dir)
        out_video = obj_dir / "masked.mp4"
        normalize_meta_path = obj_dir / "normalize_meta.json"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video), fourcc, fps, (writer_width, writer_height))
        writers[name] = writer
        normalize_meta_paths[name] = normalize_meta_path

        if normalize_zoom:
            norm_params_by_name[name] = _build_normalization_params(
                mask_dir=mask_dir,
                num_frames=param_frames,
                width=width,
                height=height,
                out_size=out_size,
                target_ratio=target_ratio,
                smooth_window=smooth_window,
                min_box=min_box,
                min_scale=min_scale,
                max_scale=max_scale,
            )

        metas[name] = {
            "name": name,
            "category": str(obj.get("category", "")),
            "mask_dir": str(mask_dir),
            "video": str(out_video),
            "fps": fps,
            "width": writer_width,
            "height": writer_height,
            "normalize_zoom": bool(normalize_zoom),
            "normalize_meta": str(normalize_meta_path) if normalize_zoom else None,
        }

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]
        for obj in selected:
            name = str(obj.get("name", ""))
            mask_dir = Path(metas[name]["mask_dir"])
            mask = _load_mask(mask_dir, frame_idx, width, height)

            if mask.max() > 1:
                mask_bool = mask > 0
            else:
                mask_bool = mask.astype(bool)

            out_frame = np.zeros_like(frame)
            out_frame[mask_bool] = frame[mask_bool]

            if normalize_zoom:
                params = norm_params_by_name[name]
                n_params = int(len(params["scale"]))
                idx = min(frame_idx, max(0, n_params - 1))
                scale = float(params["scale"][idx])
                cx = float(params["cx"][idx])
                cy = float(params["cy"][idx])
                tx = float(out_size) * 0.5 - scale * cx
                ty = float(out_size) * 0.5 - scale * cy
                mat = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
                normalized = cv2.warpAffine(
                    out_frame,
                    mat,
                    (out_size, out_size),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                writers[name].write(normalized)
            else:
                writers[name].write(out_frame)

        frame_idx += 1
        if num_frames and frame_idx >= num_frames:
            break

    cap.release()
    for writer in writers.values():
        writer.release()

    if normalize_zoom:
        for obj in selected:
            name = str(obj.get("name", ""))
            params = norm_params_by_name[name]
            frames_meta: List[Dict[str, object]] = []
            valid = params["valid"]
            bboxes = params["bboxes"]
            for idx in range(int(len(params["scale"]))):
                bbox = bboxes[idx].tolist() if bool(valid[idx]) else None
                frames_meta.append(
                    {
                        "frame": int(idx),
                        "valid_mask": bool(valid[idx]),
                        "bbox": bbox,
                        "cx": float(params["cx"][idx]),
                        "cy": float(params["cy"][idx]),
                        "scale": float(params["scale"][idx]),
                    }
                )
            normalize_payload = {
                "normalize_zoom": True,
                "input_width": int(width),
                "input_height": int(height),
                "output_size": int(out_size),
                "target_ratio": float(target_ratio),
                "smooth_window": int(params["smooth_window"]),
                "min_box": int(min_box),
                "min_scale": float(min_scale),
                "max_scale": float(max_scale),
                "num_frames_params": int(len(params["scale"])),
                "num_frames_written": int(frame_idx),
                "frames": frames_meta,
            }
            normalize_meta_paths[name].write_text(json.dumps(normalize_payload, indent=2))

    manifest = {
        "video_name": video_name,
        "video_path": str(video_path),
        "fps": fps,
        "width": writer_width,
        "height": writer_height,
        "num_frames": frame_idx,
        "objects": [metas[str(obj.get("name", ""))] for obj in selected],
    }

    manifest_path = out_root / "deform_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(str(manifest_path))


if __name__ == "__main__":
    main()
