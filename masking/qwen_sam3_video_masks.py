#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import base64
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Local imports
_THIS_DIR = Path(__file__).resolve().parent
_FOURD_RECON_ROOT = _THIS_DIR.parents[1]
_SAM3_ROOT = _FOURD_RECON_ROOT / "sam3"
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_SAM3_ROOT))

DEFAULT_QWEN_API_MODEL = "qwen3.5-plus-2026-02-15"
DEFAULT_QWEN_API_MODEL_LIST = ",".join(
    [
        "qwen3.5-flash-2026-02-23",
        "qwen3.5-plus-2026-02-15",
        "qwen3.5-flash",
        "qwen3.5-122b-a10b",
        "qwen3.5-35b-a3b",
    ]
)
_QWEN_API_FALLBACK_STATUS_CODES = {402, 403, 429}
_QWEN_API_FALLBACK_ERROR_TOKENS = (
    "insufficient_quota",
    "insufficient quota",
    "quota exceeded",
    "no available quota",
    "out of quota",
    "billing",
    "balance",
    "payment required",
    "arrears",
    "欠费",
    "余额",
    "not enabled",
    "access denied",
    "model is not available",
    "model_not_found",
)


def _arg_present(flag: str) -> bool:
    return any(arg == flag or arg.startswith(flag + "=") for arg in sys.argv[1:])


def _safe_id(name: str) -> str:
    out = []
    for c in name.lower():
        if c.isalnum():
            out.append(c)
        elif c in (" ", "-", "_"):
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "obj"


def _video_info(video_path: Path) -> Tuple[int, float, int, int]:
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        try:
            num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        if num_frames <= 0:
            num_frames = 0
            cap = cv2.VideoCapture(str(video_path))
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                num_frames += 1
            cap.release()
        return num_frames, fps, width, height
    except Exception:
        pass

    # Fallback to PyAV
    try:
        import av  # type: ignore

        container = av.open(str(video_path))
        stream = container.streams.video[0]
        width = int(stream.width or 0)
        height = int(stream.height or 0)
        fps = 0.0
        if stream.average_rate is not None:
            fps = float(stream.average_rate)
        elif stream.base_rate is not None:
            fps = float(stream.base_rate)
        num_frames = int(stream.frames or 0)
        if num_frames <= 0:
            count = 0
            for _ in container.decode(video=0):
                count += 1
            num_frames = count
        container.close()
        return num_frames, fps, width, height
    except Exception:
        pass

    # Fallback to ffprobe (if available)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,r_frame_rate,avg_frame_rate,width,height,duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    data = json.loads(proc.stdout)
    stream = (data.get("streams") or [{}])[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    fps_raw = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1"
    try:
        fps = float(Fraction(fps_raw))
    except Exception:
        fps = 0.0
    nb_frames = stream.get("nb_read_frames")
    if nb_frames is not None:
        num_frames = int(nb_frames)
    else:
        duration = float(stream.get("duration") or 0.0)
        num_frames = int(round(duration * fps)) if fps > 0 else 0
    return num_frames, fps, width, height


def _sample_keyframes(num_frames: int, count: int) -> List[int]:
    if num_frames <= 0:
        return [0]
    if count <= 1:
        return [0]
    idxs = np.linspace(0, max(0, num_frames - 1), count)
    idxs = [int(round(x)) for x in idxs]
    return sorted(set(max(0, min(num_frames - 1, x)) for x in idxs))


def _resize_frame(frame: "np.ndarray", max_side: int) -> "np.ndarray":
    if max_side <= 0:
        return frame
    h, w = frame.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return frame
    scale = max_side / float(m)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _extract_keyframes(video_path: Path, frame_indices: List[int], out_dir: Path, max_side: int) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths: List[Path] = []
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        try:
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                frame = _resize_frame(frame, max_side)
                out_path = out_dir / f"keyframe_{idx:06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                out_paths.append(out_path)
        finally:
            cap.release()
        return out_paths
    except Exception:
        pass

    # Fallback: PyAV extract per-frame
    try:
        import av  # type: ignore
        from PIL import Image  # type: ignore

        container = av.open(str(video_path))
        frame_set = set(frame_indices)
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in frame_set:
                out_path = out_dir / f"keyframe_{idx:06d}.jpg"
                img = frame.to_image()
                if max_side > 0:
                    img.thumbnail((max_side, max_side), Image.BICUBIC)
                img.save(out_path)
                out_paths.append(out_path)
                if len(out_paths) == len(frame_set):
                    break
        container.close()
        return out_paths
    except Exception:
        pass

    # Fallback: ffmpeg extract per-frame
    scale_filter = ""
    if max_side > 0:
        scale_filter = (
            f",scale='if(gt(iw,ih),{max_side},-1)':'if(gt(iw,ih),-1,{max_side})'"
        )
    for idx in frame_indices:
        out_path = out_dir / f"keyframe_{idx:06d}.jpg"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"select=eq(n\\,{idx}){scale_filter}",
            "-vframes",
            "1",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        if out_path.exists():
            out_paths.append(out_path)
    return out_paths


def _simple_normalize(text: str) -> str:
    t = text.strip().lower()
    t = t.replace("-", " ").replace("_", " ")
    t = "".join(c if (c.isalnum() or c.isspace()) else " " for c in t)
    return " ".join(t.split()).strip()


def _merge_labels(
    label_sets: List[List[str]],
    keep_set: Optional[set],
    drop_set: Optional[set],
) -> List[str]:
    seen = set()
    merged: List[str] = []
    for labels in label_sets:
        for raw in labels:
            name = _simple_normalize(raw)
            if not name:
                continue
            if keep_set and name not in keep_set:
                continue
            if drop_set and name in drop_set:
                continue
            if name not in seen:
                seen.add(name)
                merged.append(name)
    return merged


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def _mask_centroid(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _classify_static(
    masks_by_frame: Dict[int, np.ndarray],
    static_iou_thresh: float,
    static_motion_px: float,
    occlusion_area_ratio: float,
    min_valid_frames: int,
    high_iou_thresh: float,
    high_iou_motion_mult: float,
) -> Tuple[bool, float, float, int, int, float]:
    if not masks_by_frame:
        return False, 0.0, 0.0, 0, 0, 0.0
    frame_ids = sorted(masks_by_frame.keys())
    areas = np.array([int(masks_by_frame[f].sum()) for f in frame_ids], dtype=np.float32)
    if len(areas) == 0:
        return False, 0.0, 0.0, 0, 0, 0.0
    area_med = float(np.median(areas))
    if area_med <= 0:
        return False, 0.0, 0.0, 0, 0, area_med

    valid_ids = [
        fid for fid, area in zip(frame_ids, areas)
        if area >= area_med * occlusion_area_ratio
    ]
    occluded_frames = len(frame_ids) - len(valid_ids)
    if len(valid_ids) < max(1, min_valid_frames):
        return False, 0.0, 0.0, len(valid_ids), occluded_frames, area_med

    ref_mask = masks_by_frame[valid_ids[0]]
    ref_centroid = _mask_centroid(ref_mask)
    if ref_centroid is None:
        return False, 0.0, 0.0, len(valid_ids), occluded_frames, area_med

    ious: List[float] = []
    motions: List[float] = []
    for fid in valid_ids:
        mask = masks_by_frame[fid]
        ious.append(_mask_iou(ref_mask, mask))
        cent = _mask_centroid(mask)
        if cent is None:
            continue
        dx = cent[0] - ref_centroid[0]
        dy = cent[1] - ref_centroid[1]
        motions.append(math.hypot(dx, dy))

    med_iou = float(np.median(ious)) if ious else 0.0
    med_motion = float(np.median(motions)) if motions else 0.0
    is_static = (
        (med_iou >= static_iou_thresh and med_motion <= static_motion_px)
        or (med_iou >= high_iou_thresh and med_motion <= static_motion_px * high_iou_motion_mult)
    )
    return is_static, med_iou, med_motion, len(valid_ids), occluded_frames, area_med


def _save_masks(
    obj_dir: Path,
    num_frames: int,
    masks_by_frame: Dict[int, np.ndarray],
) -> None:
    obj_dir.mkdir(parents=True, exist_ok=True)
    if masks_by_frame:
        sample_mask = next(iter(masks_by_frame.values()))
        h, w = sample_mask.shape[:2]
    else:
        h = w = 0
    blank = np.zeros((h, w), dtype=np.uint8) if h and w else None
    for fid in range(num_frames):
        mask = masks_by_frame.get(fid)
        if mask is None:
            if blank is None:
                continue
            out = blank
        else:
            out = (mask.astype(np.uint8) * 255)
        out_path = obj_dir / f"frame_{fid:06d}.png"
        from PIL import Image  # type: ignore

        Image.fromarray(out).save(out_path)


def _load_mask(mask_path: Path) -> Optional[np.ndarray]:
    if not mask_path.exists():
        return None
    from PIL import Image  # type: ignore

    img = Image.open(mask_path).convert("L")
    arr = np.array(img, dtype=np.uint8)
    return arr > 0


def _list_object_dirs(mask_root: Path) -> List[Path]:
    if not mask_root.exists():
        return []
    return sorted([p for p in mask_root.iterdir() if p.is_dir()])


def _parse_label_from_dir(name: str) -> str:
    parts = name.split("_")
    if len(parts) <= 1:
        return name
    return "_".join(parts[:-1])


def _refine_with_occlusion(
    objects_summary: List[Dict[str, object]],
    mask_root: Path,
    num_frames: int,
    static_iou_thresh: float,
    static_motion_px: float,
    occlusion_area_ratio: float,
    occlusion_overlap_ratio: float,
    min_valid_frames: int,
    dynamic_seed_motion_mult: float,
    dynamic_seed_iou_ratio: float,
    high_iou_thresh: float,
    high_iou_motion_mult: float,
) -> None:
    # seed dynamic objects by high motion or low IoU
    seed_dynamic = []
    for obj in objects_summary:
        if obj.get("force_static"):
            continue
        mot = float(obj.get("median_motion_px", 0.0) or 0.0)
        iou = float(obj.get("median_iou", 0.0) or 0.0)
        if obj.get("force_dynamic"):
            seed_dynamic.append(obj["name"])
        elif mot >= static_motion_px * dynamic_seed_motion_mult or iou <= static_iou_thresh * dynamic_seed_iou_ratio:
            seed_dynamic.append(obj["name"])

    if not seed_dynamic:
        return

    # build dynamic union masks per frame
    union_masks: List[Optional[np.ndarray]] = [None] * num_frames
    for name in seed_dynamic:
        obj_dir = mask_root / str(name)
        for fid in range(num_frames):
            mask = _load_mask(obj_dir / f"frame_{fid:06d}.png")
            if mask is None:
                continue
            if union_masks[fid] is None:
                union_masks[fid] = mask.copy()
            else:
                union_masks[fid] = np.logical_or(union_masks[fid], mask)

    # refine others
    for obj in objects_summary:
        name = str(obj["name"])
        if name in seed_dynamic:
            obj["seed_dynamic"] = True
            continue
        if obj.get("force_dynamic"):
            obj["seed_dynamic"] = True
            continue
        if obj.get("force_static"):
            obj["seed_dynamic"] = False
            continue
        obj_dir = mask_root / name
        areas = []
        masks_by_frame: Dict[int, np.ndarray] = {}
        for fid in range(num_frames):
            mask = _load_mask(obj_dir / f"frame_{fid:06d}.png")
            if mask is None:
                continue
            masks_by_frame[fid] = mask
            areas.append(int(mask.sum()))
        if not areas:
            continue
        area_med = float(np.median(areas))
        valid_ids = []
        occluded_frames = 0
        for fid, mask in masks_by_frame.items():
            area = float(mask.sum())
            occluded = area < area_med * occlusion_area_ratio
            if not occluded and union_masks[fid] is not None:
                overlap = float(np.logical_and(mask, union_masks[fid]).sum())
                if area > 0 and overlap / area > occlusion_overlap_ratio:
                    occluded = True
            if occluded:
                occluded_frames += 1
                continue
            valid_ids.append(fid)

        if len(valid_ids) < max(1, min_valid_frames):
            continue

        ref_mask = masks_by_frame[valid_ids[0]]
        ref_centroid = _mask_centroid(ref_mask)
        if ref_centroid is None:
            continue

        ious = []
        motions = []
        for fid in valid_ids:
            mask = masks_by_frame[fid]
            ious.append(_mask_iou(ref_mask, mask))
            cent = _mask_centroid(mask)
            if cent is None:
                continue
            motions.append(math.hypot(cent[0] - ref_centroid[0], cent[1] - ref_centroid[1]))

        med_iou = float(np.median(ious)) if ious else 0.0
        med_motion = float(np.median(motions)) if motions else 0.0
        is_static = (
            (med_iou >= static_iou_thresh and med_motion <= static_motion_px)
            or (med_iou >= high_iou_thresh and med_motion <= static_motion_px * high_iou_motion_mult)
        )

        obj["refined_median_iou"] = med_iou
        obj["refined_median_motion_px"] = med_motion
        obj["refined_valid_frames"] = len(valid_ids)
        obj["refined_occluded_frames"] = occluded_frames
        obj["seed_dynamic"] = False
        if is_static:
            obj["is_static"] = True
            obj["category"] = "static"

def _parse_json_list(raw: str, key: str) -> List[str]:
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            items = data.get(key, [])
        else:
            items = data
    except Exception:
        items = []
        if key in raw:
            start = raw.find("[")
            end = raw.find("]", start + 1)
            if start >= 0 and end > start:
                segment = raw[start + 1:end]
                items = [x.strip().strip('"') for x in segment.split(",") if x.strip()]
    if not isinstance(items, list):
        return []
    return [_simple_normalize(str(x)) for x in items if _simple_normalize(str(x))]


def _load_labels_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_labels_json(
    path: Path,
    video_path: Path,
    num_frames: int,
    fps: float,
    width: int,
    height: int,
    keyframes: List[int],
    labels: List[str],
    labels_per_keyframe: Dict[int, List[str]],
) -> None:
    payload = {
        "video": str(video_path),
        "video_name": video_path.stem,
        "num_frames": int(num_frames),
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "keyframes": keyframes,
        "labels": labels,
        "labels_per_keyframe": {str(k): v for k, v in labels_per_keyframe.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _build_qwen_api_label_prompt(max_objects: int, aggregate_threshold: int, include_category: bool = False) -> str:
    if include_category:
        return (
            "请联合分析给定关键帧（同一视频的不同时刻），基于时间变化判断类别。"
            "识别可见物体类别，并为每个类别判断 static/rigid/deform。"
            "输出 JSON，且只输出 JSON。"
            "三类定义（必须严格遵守）："
            "1) static：视频时间范围内近似静止（世界位姿几乎不变）。"
            "2) rigid：仅刚体运动（平移/旋转），形状保持不变；例如移动的飞船、行驶中的汽车。"
            "3) deform：存在非刚体形变（局部/整体形状随时间变化）；例如走路/跳舞的人、走路的犀牛。"
            "规则："
            "1) 特异性优先：使用最具体的功能性名称（如 computer/car），禁止通用词。"
            "2) 互斥性：不要输出包含关系或部件词（如 person 与 clothes/hand）。"
            "3) name 必须是英文、小写、单数名词；形容词仅放在 visual_description。"
            "4) 每个类别只输出一次，并给出简短 reason。"
            f"5) 如果某类别数量 > {aggregate_threshold}，请用整体类别名替代并将 num=1（如 tree→forest，person→crowd，building→building_complex）。"
            "6) 遮挡检测：若被其他物体遮挡面积明显(>10%)，is_occluded=true；否则 false。"
            "7) occluded_by 只能填列表中已有的 name；否则留空数组。"
            "8) 严禁部件级标签：不要输出 hair/head/face/hand/arm/leg 等人体部件；"
            "若角色持有装备，仅保留主体类别（如 elf），不要单独输出 armor/sword。"
            "9) 忽略背景与装饰：不要输出 sky/path/ground/wall/light/shadow/text/rune inscription 等环境或纹理标签。"
            f"最多输出 {max_objects} 个类别。"
            "禁止词汇：box, object, thing, item, container, shape。"
            "输出格式："
            "{\"objects\": [{\"name\": \"computer\", \"num\": 1, "
            "\"visual_description\": \"...\", \"category\": \"static|rigid|deform\", "
            "\"reason\": \"...\", \"is_occluded\": false, \"occluded_by\": []}]}"
        )
    return (
        "请分析图片用于语义分割任务。识别图中所有可见物体类别，并估计每个类别的实例数量。"
        "输出 JSON，且只输出 JSON。"
        "规则："
        "1) 特异性优先：使用最具体的功能性名称（如 computer/car），禁止通用词。"
        "2) 互斥性：不要输出包含关系或部件词（如 person 与 clothes/hand）。"
        "3) name 必须是英文、小写、单数名词；形容词仅放在 visual_description。"
        "4) 每个类别只输出一次，附带你检测到的该类别实例数量 num（整数>=1）。"
        f"5) 如果某类别数量 > {aggregate_threshold}，请用整体类别名替代并将 num=1（如 tree→forest，person→crowd，building→building_complex）。"
        "6) 遮挡检测：若被其他物体遮挡面积明显(>10%)，is_occluded=true；否则 false。"
        "7) occluded_by 只能填列表中已有的 name；否则留空数组。"
        "8) 严禁部件级标签：不要输出 hair/head/face/hand/arm/leg 等人体部件；"
        "若角色持有装备，仅保留主体类别（如 elf），不要单独输出 armor/sword。"
        "9) 忽略背景与装饰：不要输出 sky/path/ground/wall/light/shadow/text/rune inscription 等环境或纹理标签。"
        f"最多输出 {max_objects} 个类别。"
        "禁止词汇：box, object, thing, item, container, shape。"
        "输出格式："
        "{\"objects\": [{\"name\": \"computer\", \"num\": , "
        "\"visual_description\": \"...\", \"is_occluded\": false, \"occluded_by\": []}]}"
    )


_ALLOWED_LABEL_CATEGORIES = {"static", "rigid", "deform"}


def _normalize_label_category_name(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    flat = text.replace("-", "_").replace(" ", "_")
    alias = {
        "static": "static",
        "still": "static",
        "stationary": "static",
        "静态": "static",
        "rigid": "rigid",
        "rigid_dynamic": "rigid",
        "dynamic_rigid": "rigid",
        "刚体": "rigid",
        "deform": "deform",
        "deformable": "deform",
        "nonrigid": "deform",
        "non_rigid": "deform",
        "non-rigid": "deform",
        "deform_dynamic": "deform",
        "动态形变": "deform",
        "形变": "deform",
        "可形变": "deform",
    }
    return alias.get(flat, "")


def _build_qwen_api_category_prompt(labels: List[str]) -> str:
    labels_text = json.dumps(labels, ensure_ascii=False)
    return (
        "You are assisting a 4D reconstruction pipeline.\n"
        "Classify each input label into exactly one category: static, rigid, deform.\n"
        "Definitions (must follow):\n"
        "1) static: world-space pose is approximately unchanged across time.\n"
        "2) rigid: rigid-body motion only (translation/rotation), shape remains unchanged "
        "(e.g., moving car, flying spaceship).\n"
        "3) deform: non-rigid shape deformation over time "
        "(e.g., walking/dancing person, walking rhino).\n"
        "Input labels:\n"
        f"{labels_text}\n"
        "Output MUST be JSON only, no extra text. Use this schema:\n"
        "{\"categories\":[{\"label\":\"<input_label>\",\"category\":\"static|rigid|deform\",\"reason\":\"short\"}]}\n"
        "Rules:\n"
        "- Return every input label exactly once.\n"
        "- Do not return labels not present in input.\n"
        "- category must be one of static, rigid, deform.\n"
        "- Keep label text unchanged from input."
    )


def _extract_label_category_mapping(
    payload: Any,
    labels: List[str],
    strict: bool = True,
) -> Dict[str, str]:
    label_norm_map = {_simple_normalize(x): x for x in labels}
    expected = set(label_norm_map.keys())
    mapping: Dict[str, str] = {}
    errors: List[str] = []

    def _add_pair(raw_label: Any, raw_category: Any) -> None:
        label_norm = _simple_normalize(str(raw_label or ""))
        if not label_norm:
            errors.append("empty label in category payload")
            return
        cat = _normalize_label_category_name(raw_category)
        if not cat:
            errors.append(f"unsupported category for '{raw_label}': {raw_category}")
            return
        if cat not in _ALLOWED_LABEL_CATEGORIES:
            errors.append(f"category out of scope for '{raw_label}': {raw_category}")
            return
        if label_norm not in expected:
            errors.append(f"unexpected label in category payload: {raw_label}")
            return
        prev = mapping.get(label_norm)
        if prev is not None and prev != cat:
            errors.append(f"conflicting category for label '{raw_label}': {prev} vs {cat}")
            return
        mapping[label_norm] = cat

    if isinstance(payload, dict):
        categories = payload.get("categories")
        if isinstance(categories, list):
            for item in categories:
                if isinstance(item, dict):
                    _add_pair(item.get("label") or item.get("name"), item.get("category"))

        label_categories = payload.get("label_categories")
        if isinstance(label_categories, dict):
            for raw_label, raw_cat in label_categories.items():
                _add_pair(raw_label, raw_cat)

        mapping_dict = payload.get("mapping")
        if isinstance(mapping_dict, dict):
            for raw_label, raw_cat in mapping_dict.items():
                _add_pair(raw_label, raw_cat)

        # Allow direct mapping payload: {"car":"rigid", ...}
        if not mapping:
            scalar_items = {
                k: v
                for k, v in payload.items()
                if isinstance(v, (str, int, float))
            }
            if scalar_items:
                for raw_label, raw_cat in scalar_items.items():
                    _add_pair(raw_label, raw_cat)
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                _add_pair(item.get("label") or item.get("name"), item.get("category"))

    missing = sorted(expected - set(mapping.keys()))
    if strict:
        if errors:
            raise RuntimeError(f"Invalid Qwen category payload: {errors[0]}")
        if missing:
            missing_raw = [label_norm_map[x] for x in missing[:5]]
            raise RuntimeError(
                "Qwen category payload missing labels: "
                + ", ".join(missing_raw)
            )
        if len(mapping) != len(expected):
            raise RuntimeError("Qwen category payload size mismatch.")
    return mapping


def _write_qwen_category_meta(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _extract_json_payload(raw: str) -> Optional[Any]:
    def _try_parse(candidate: str) -> Optional[Any]:
        candidate = candidate.strip()
        if not candidate:
            return None
        variants = [candidate, re.sub(r",\s*([}\]])", r"\1", candidate)]
        for text_variant in variants:
            try:
                return json.loads(text_variant)
            except Exception:
                continue
        try:
            py_obj = ast.literal_eval(candidate)
            if isinstance(py_obj, (dict, list)):
                return py_obj
        except Exception:
            pass
        return None

    text = raw.strip()
    if not text:
        return None
    parsed = _try_parse(text)
    if parsed is not None:
        return parsed

    for fence in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE):
        parsed = _try_parse(fence.group(1))
        if parsed is not None:
            return parsed

    decoder = json.JSONDecoder()
    for text_variant in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        for match in re.finditer(r"[\{\[]", text_variant):
            start = match.start()
            try:
                obj, _ = decoder.raw_decode(text_variant[start:])
            except Exception:
                continue
            if isinstance(obj, (dict, list)):
                return obj
    return None


def _print_qwen_raw_debug(stage: str, raw: str, payload: Optional[Any] = None) -> None:
    print(f"[ERROR] {stage}", file=sys.stderr)
    if raw.strip():
        print("[ERROR] --- Qwen raw answer begin ---", file=sys.stderr)
        print(raw, file=sys.stderr)
        print("[ERROR] --- Qwen raw answer end ---", file=sys.stderr)
    else:
        print("[ERROR] Qwen raw answer is empty.", file=sys.stderr)

    if payload is not None:
        try:
            payload_text = json.dumps(payload, ensure_ascii=False, indent=2)
        except Exception:
            payload_text = repr(payload)
        print("[ERROR] --- Parsed payload begin ---", file=sys.stderr)
        print(payload_text, file=sys.stderr)
        print("[ERROR] --- Parsed payload end ---", file=sys.stderr)


def _extract_labels_from_payload(payload: Any, max_objects: int) -> List[str]:
    items: List[Any] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("objects"), list):
            items = payload.get("objects", [])
        elif isinstance(payload.get("labels"), list):
            items = payload.get("labels", [])
        elif isinstance(payload.get("moving"), list):
            items = payload.get("moving", [])
    elif isinstance(payload, list):
        items = payload

    labels: List[str] = []
    seen = set()
    for item in items:
        if isinstance(item, dict):
            raw = item.get("name") or item.get("label") or item.get("category") or item.get("prompt")
        else:
            raw = item
        name = _simple_normalize(str(raw or ""))
        if not name or name in seen:
            continue
        seen.add(name)
        labels.append(name)
        if len(labels) >= max_objects:
            break
    return labels


def _extract_label_objects_from_payload(
    payload: Any,
    max_objects: int,
    keep_set: Optional[set] = None,
    drop_set: Optional[set] = None,
) -> List[Dict[str, str]]:
    items: List[Any] = []
    if isinstance(payload, dict) and isinstance(payload.get("objects"), list):
        items = payload.get("objects", [])
    elif isinstance(payload, list):
        items = payload

    out: List[Dict[str, str]] = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_name = item.get("name") or item.get("label")
        name = _simple_normalize(str(raw_name or ""))
        if not name or name in seen:
            continue
        if keep_set and name not in keep_set:
            continue
        if drop_set and name in drop_set:
            continue
        seen.add(name)
        out.append(
            {
                "name": name,
                "category": _normalize_label_category_name(item.get("category")),
                "reason": str(item.get("reason") or "").strip(),
                "visual_description": str(item.get("visual_description") or "").strip(),
            }
        )
        if len(out) >= max_objects:
            break
    return out


def _extract_labels_from_text_fallback(raw: str, max_objects: int) -> List[str]:
    labels: List[str] = []
    seen = set()
    for m in re.finditer(r'"name"\s*:\s*"([^"]+)"', raw, flags=re.IGNORECASE):
        name = _simple_normalize(m.group(1))
        if not name or name in seen:
            continue
        seen.add(name)
        labels.append(name)
        if len(labels) >= max_objects:
            return labels
    for m in re.finditer(r'"([^"]+)"', raw):
        name = _simple_normalize(m.group(1))
        if not name or name in seen or name in {"objects", "labels", "moving"}:
            continue
        seen.add(name)
        labels.append(name)
        if len(labels) >= max_objects:
            break
    return labels


def _decode_chat_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text")
            else:
                txt = getattr(item, "text", None)
            if isinstance(txt, str) and txt.strip():
                chunks.append(txt.strip())
        return "\n".join(chunks).strip()
    return str(content).strip()


def _extract_completion_text(resp: Any) -> str:
    try:
        message = resp.choices[0].message
    except Exception:
        return ""
    content = getattr(message, "content", "")
    return _decode_chat_content(content)


def _encode_image_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    mime = mime_map.get(suffix, "image/jpeg")
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _run_qwen_api_chat(
    client: Any,
    model: str,
    image_paths: List[Path],
    prompt: str,
    max_new_tokens: int,
) -> str:
    content: List[Dict[str, Any]] = []
    for image_path in image_paths:
        image_url = _encode_image_data_url(image_path)
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    content.append({"type": "text", "text": prompt})
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": content},
        ],
        max_tokens=max_new_tokens,
        temperature=0.0,
    )
    return _extract_completion_text(resp)


def _parse_qwen_api_model_list(raw: str) -> List[str]:
    items: List[str] = []
    for part in re.split(r"[\s,]+", str(raw or "").strip()):
        model = part.strip()
        if model:
            items.append(model)
    return items


def _build_qwen_api_model_candidates(primary_model: str, fallback_models: str) -> List[str]:
    candidates: List[str] = []
    seen = set()
    for model in [str(primary_model or "").strip(), *_parse_qwen_api_model_list(fallback_models)]:
        if not model or model in seen:
            continue
        seen.add(model)
        candidates.append(model)
    if not candidates:
        raise RuntimeError("No Qwen API models configured.")
    return candidates


def _qwen_api_error_details(exc: Exception) -> str:
    parts: List[str] = []
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    if status_code is not None:
        parts.append(f"status={status_code}")

    code = getattr(exc, "code", None)
    body = getattr(exc, "body", None)
    if code is None and isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            code = err.get("code") or err.get("type")
    if code:
        parts.append(f"code={code}")

    message = str(exc).strip()
    if message:
        parts.append(message)
    elif body is not None:
        try:
            parts.append(json.dumps(body, ensure_ascii=False))
        except Exception:
            parts.append(repr(body))

    return " | ".join(parts) if parts else exc.__class__.__name__


def _qwen_api_should_fallback(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    if status_code in _QWEN_API_FALLBACK_STATUS_CODES:
        return True

    details = _qwen_api_error_details(exc).lower()
    return any(token in details for token in _QWEN_API_FALLBACK_ERROR_TOKENS)


def _run_qwen_api_chat_with_fallback(
    client: Any,
    model: str,
    fallback_models: str,
    image_paths: List[Path],
    prompt: str,
    max_new_tokens: int,
) -> Tuple[str, str, List[str]]:
    candidates = _build_qwen_api_model_candidates(model, fallback_models)
    attempted_models: List[str] = []
    failures: List[str] = []

    for idx, candidate in enumerate(candidates, start=1):
        attempted_models.append(candidate)
        print(f"[INFO] Qwen API attempt {idx}/{len(candidates)} with model: {candidate}")
        try:
            raw = _run_qwen_api_chat(
                client=client,
                model=candidate,
                image_paths=image_paths,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
            )
            if candidate != model:
                print(f"[WARN] Qwen API switched model from {model} to {candidate}")
            return raw, candidate, attempted_models
        except Exception as exc:
            details = _qwen_api_error_details(exc)
            failures.append(f"{candidate}: {details}")
            is_last = idx >= len(candidates)
            if is_last or not _qwen_api_should_fallback(exc):
                joined = "; ".join(failures)
                raise RuntimeError(f"Qwen API request failed after trying models: {joined}") from exc
            print(f"[WARN] Qwen API model {candidate} failed; trying next model. reason: {details}")

    raise RuntimeError("Qwen API request failed without any model attempts.")


def _run_qwen_labels_local(
    keyframe_paths: List[Path],
    qwen_model_path: str,
    max_new_tokens: int,
    max_objects: int,
    max_count_per_label: int,
    aggregate_threshold: int,
    keep_set: Optional[set],
    drop_set: Optional[set],
) -> Tuple[List[str], Dict[int, List[str]]]:
    try:
        from qwen_build_label_json import run_qwen_on_image, normalize_label  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Qwen dependencies not available. Please run label generation in the qwen env."
        ) from exc

    print(f"[INFO] Loading local Qwen model: {qwen_model_path}")
    qwen_model = AutoModelForImageTextToText.from_pretrained(
        qwen_model_path,
        dtype="auto",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    qwen_processor = AutoProcessor.from_pretrained(qwen_model_path)

    labels_per_keyframe: Dict[int, List[str]] = {}
    label_sets: List[List[str]] = []
    for path in keyframe_paths:
        frame_id = int(path.stem.split("_")[-1])
        result = run_qwen_on_image(
            image_path=path,
            model=qwen_model,
            processor=qwen_processor,
            max_new_tokens=max_new_tokens,
            max_objects=max_objects,
            max_count_per_label=max_count_per_label,
            aggregate_threshold=aggregate_threshold,
        )
        if not result:
            continue
        labels = result.get("labels", [])
        labels = [normalize_label(x) for x in labels if normalize_label(x)]
        label_sets.append(labels)
        labels_per_keyframe[frame_id] = labels

    merged_labels = _merge_labels(label_sets, keep_set, drop_set)
    return merged_labels, labels_per_keyframe


def _run_qwen_labels_api(
    keyframe_paths: List[Path],
    qwen_api_model: str,
    qwen_api_model_list: str,
    qwen_api_base_url: str,
    qwen_api_key_env: str,
    max_new_tokens: int,
    max_objects: int,
    aggregate_threshold: int,
    keep_set: Optional[set],
    drop_set: Optional[set],
) -> Tuple[List[str], Dict[int, List[str]]]:
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "OpenAI SDK not available. Please install `openai` in the current environment."
        ) from exc

    api_key = os.getenv(qwen_api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing API key. Set environment variable: {qwen_api_key_env}"
        )

    print(f"[INFO] Using Qwen API model: {qwen_api_model}")
    print(f"[INFO] API base URL: {qwen_api_base_url}")
    print(
        f"[INFO] Qwen API fallback candidates: "
        f"{_build_qwen_api_model_candidates(qwen_api_model, qwen_api_model_list)}"
    )
    client = OpenAI(api_key=api_key, base_url=qwen_api_base_url)
    prompt = _build_qwen_api_label_prompt(max_objects=max_objects, aggregate_threshold=aggregate_threshold)

    if not keyframe_paths:
        return [], {}

    frame_ids = [int(path.stem.split("_")[-1]) for path in keyframe_paths]
    print(f"[INFO] API single-call keyframes: {frame_ids}")
    raw, used_model, _attempted_models = _run_qwen_api_chat_with_fallback(
        client=client,
        model=qwen_api_model,
        fallback_models=qwen_api_model_list,
        image_paths=keyframe_paths,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
    )
    payload = _extract_json_payload(raw)
    labels = _extract_labels_from_payload(payload, max_objects=max_objects) if payload is not None else []
    if not labels:
        labels = _extract_labels_from_text_fallback(raw, max_objects=max_objects)
    merged_labels = _merge_labels([labels], keep_set, drop_set)
    labels_per_keyframe = {fid: list(merged_labels) for fid in frame_ids}
    if used_model != qwen_api_model:
        print(f"[INFO] Qwen labels API resolved model: {used_model}")
    print(f"[INFO] API merged labels: {merged_labels}")
    return merged_labels, labels_per_keyframe


def _run_qwen_labels_and_categories_api(
    keyframe_paths: List[Path],
    qwen_api_model: str,
    qwen_api_model_list: str,
    qwen_api_base_url: str,
    qwen_api_key_env: str,
    max_new_tokens: int,
    max_objects: int,
    aggregate_threshold: int,
    keep_set: Optional[set],
    drop_set: Optional[set],
    strict: bool,
) -> Tuple[
    List[str],
    Dict[int, List[str]],
    Dict[str, str],
    Dict[str, str],
    Dict[str, str],
    Dict[str, Any],
]:
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "OpenAI SDK not available. Please install `openai` in the current environment."
        ) from exc

    api_key = os.getenv(qwen_api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing API key. Set environment variable: {qwen_api_key_env}"
        )
    if not keyframe_paths:
        raise RuntimeError("No keyframes available for single-pass label/category call.")

    print(f"[INFO] Using Qwen API model (single_pass): {qwen_api_model}")
    print(f"[INFO] API base URL: {qwen_api_base_url}")
    print(
        f"[INFO] Qwen API fallback candidates: "
        f"{_build_qwen_api_model_candidates(qwen_api_model, qwen_api_model_list)}"
    )
    client = OpenAI(api_key=api_key, base_url=qwen_api_base_url)
    prompt = _build_qwen_api_label_prompt(
        max_objects=max_objects,
        aggregate_threshold=aggregate_threshold,
        include_category=True,
    )
    frame_ids = [int(path.stem.split("_")[-1]) for path in keyframe_paths]
    print(f"[INFO] API single-pass keyframes: {frame_ids}")

    raw, used_model, attempted_models = _run_qwen_api_chat_with_fallback(
        client=client,
        model=qwen_api_model,
        fallback_models=qwen_api_model_list,
        image_paths=keyframe_paths,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
    )
    payload = _extract_json_payload(raw)
    if payload is None:
        _print_qwen_raw_debug("Qwen single-pass returned non-JSON content.", raw)
        raise RuntimeError("Qwen single-pass returned non-JSON content.")

    objs = _extract_label_objects_from_payload(
        payload=payload,
        max_objects=max_objects,
        keep_set=keep_set,
        drop_set=drop_set,
    )
    if not objs:
        # Fallback to old label extraction in non-strict mode.
        if strict:
            _print_qwen_raw_debug(
                "Qwen single-pass returned empty/invalid objects list.",
                raw,
                payload,
            )
            raise RuntimeError("Qwen single-pass returned empty/invalid objects list.")
        labels = _extract_labels_from_payload(payload, max_objects=max_objects)
        if not labels:
            labels = _extract_labels_from_text_fallback(raw, max_objects=max_objects)
        merged_labels = _merge_labels([labels], keep_set, drop_set)
        labels_per_keyframe = {fid: list(merged_labels) for fid in frame_ids}
        meta = {
            "mode": "qwen_single_pass",
            "qwen_api_model": used_model,
            "qwen_api_model_requested": qwen_api_model,
            "qwen_api_attempted_models": attempted_models,
            "qwen_api_base_url": qwen_api_base_url,
            "prompt": prompt,
            "raw_response": raw,
            "parsed_payload": payload,
            "label_categories": {},
            "label_category_reasons": {},
            "label_visual_descriptions": {},
            "strict": bool(strict),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return merged_labels, labels_per_keyframe, {}, {}, {}, meta

    merged_labels = [obj["name"] for obj in objs]
    label_categories = {obj["name"]: obj["category"] for obj in objs if obj["category"]}
    label_reasons = {obj["name"]: obj["reason"] for obj in objs if obj["reason"]}
    label_visuals = {
        obj["name"]: obj["visual_description"] for obj in objs if obj["visual_description"]
    }

    if strict:
        missing = [name for name in merged_labels if name not in label_categories]
        if missing:
            _print_qwen_raw_debug(
                "Qwen single-pass missing category for some labels.",
                raw,
                payload,
            )
            raise RuntimeError(
                "Qwen single-pass missing category for labels: " + ", ".join(missing[:5])
            )

    labels_per_keyframe = {fid: list(merged_labels) for fid in frame_ids}
    meta = {
        "mode": "qwen_single_pass",
        "qwen_api_model": used_model,
        "qwen_api_model_requested": qwen_api_model,
        "qwen_api_attempted_models": attempted_models,
        "qwen_api_base_url": qwen_api_base_url,
        "labels": merged_labels,
        "prompt": prompt,
        "raw_response": raw,
        "parsed_payload": payload,
        "label_categories": label_categories,
        "label_category_reasons": label_reasons,
        "label_visual_descriptions": label_visuals,
        "strict": bool(strict),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return merged_labels, labels_per_keyframe, label_categories, label_reasons, label_visuals, meta


def _run_qwen_label_categories_api(
    labels: List[str],
    qwen_api_model: str,
    qwen_api_model_list: str,
    qwen_api_base_url: str,
    qwen_api_key_env: str,
    max_new_tokens: int,
    strict: bool,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "OpenAI SDK not available. Please install `openai` in the current environment."
        ) from exc

    api_key = os.getenv(qwen_api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing API key. Set environment variable: {qwen_api_key_env}"
        )
    if not labels:
        raise RuntimeError("No labels available for Qwen category pass.")

    prompt = _build_qwen_api_category_prompt(labels)
    client = OpenAI(api_key=api_key, base_url=qwen_api_base_url)
    raw, used_model, attempted_models = _run_qwen_api_chat_with_fallback(
        client=client,
        model=qwen_api_model,
        fallback_models=qwen_api_model_list,
        image_paths=[],
        prompt=prompt,
        max_new_tokens=max_new_tokens,
    )
    payload = _extract_json_payload(raw)
    if payload is None:
        _print_qwen_raw_debug("Qwen category pass returned non-JSON content.", raw)
        raise RuntimeError("Qwen category pass returned non-JSON content.")
    try:
        mapping = _extract_label_category_mapping(payload, labels=labels, strict=strict)
    except Exception:
        _print_qwen_raw_debug("Qwen category pass payload validation failed.", raw, payload)
        raise
    meta = {
        "qwen_api_model": used_model,
        "qwen_api_model_requested": qwen_api_model,
        "qwen_api_attempted_models": attempted_models,
        "qwen_api_base_url": qwen_api_base_url,
        "labels": labels,
        "definitions": {
            "static": "world-space pose approximately unchanged over time",
            "rigid": "pose changes over time while shape stays rigid",
            "deform": "non-rigid shape deformation over time",
        },
        "prompt": prompt,
        "raw_response": raw,
        "parsed_payload": payload,
        "label_categories": mapping,
        "strict": bool(strict),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return mapping, meta


def _run_qwen_labels(
    keyframe_paths: List[Path],
    qwen_backend: str,
    qwen_model_path: str,
    qwen_api_model: str,
    qwen_api_model_list: str,
    qwen_api_base_url: str,
    qwen_api_key_env: str,
    max_new_tokens: int,
    max_objects: int,
    max_count_per_label: int,
    aggregate_threshold: int,
    keep_set: Optional[set],
    drop_set: Optional[set],
) -> Tuple[List[str], Dict[int, List[str]]]:
    if qwen_backend == "api":
        return _run_qwen_labels_api(
            keyframe_paths=keyframe_paths,
            qwen_api_model=qwen_api_model,
            qwen_api_model_list=qwen_api_model_list,
            qwen_api_base_url=qwen_api_base_url,
            qwen_api_key_env=qwen_api_key_env,
            max_new_tokens=max_new_tokens,
            max_objects=max_objects,
            aggregate_threshold=aggregate_threshold,
            keep_set=keep_set,
            drop_set=drop_set,
        )
    if qwen_backend == "local":
        return _run_qwen_labels_local(
            keyframe_paths=keyframe_paths,
            qwen_model_path=qwen_model_path,
            max_new_tokens=max_new_tokens,
            max_objects=max_objects,
            max_count_per_label=max_count_per_label,
            aggregate_threshold=aggregate_threshold,
            keep_set=keep_set,
            drop_set=drop_set,
        )
    raise ValueError(f"Unsupported qwen backend: {qwen_backend}")


def _run_qwen_motion_labels_local(
    keyframe_paths: List[Path],
    qwen_model_path: str,
    max_new_tokens: int,
) -> List[str]:
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore
        from PIL import Image  # type: ignore
    except Exception as exc:
        raise RuntimeError("Qwen dependencies not available for motion labels.") from exc

    prompt = (
        "你将看到一帧来自视频的图像。请判断哪些物体很可能是运动物体（会移动）。"
        "仅输出 JSON：{\"moving\": [\"car\", \"person\"]}。如果无法判断请输出空列表。"
    )

    model = AutoModelForImageTextToText.from_pretrained(
        qwen_model_path,
        dtype="auto",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    processor = AutoProcessor.from_pretrained(qwen_model_path)

    moving_sets: List[List[str]] = []
    for path in keyframe_paths:
        image = Image.open(path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        outputs = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if not outputs:
            continue
        raw = outputs[0].strip()
        moving = _parse_json_list(raw, "moving")
        if moving:
            moving_sets.append(moving)

    merged = _merge_labels(moving_sets, None, None)
    return merged


def _run_qwen_motion_labels_api(
    keyframe_paths: List[Path],
    qwen_api_model: str,
    qwen_api_model_list: str,
    qwen_api_base_url: str,
    qwen_api_key_env: str,
    max_new_tokens: int,
) -> List[str]:
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "OpenAI SDK not available. Please install `openai` in the current environment."
        ) from exc

    api_key = os.getenv(qwen_api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing API key. Set environment variable: {qwen_api_key_env}"
        )

    prompt = (
        "你将看到一帧来自视频的图像。请判断哪些物体很可能是运动物体（会移动）。"
        "仅输出 JSON：{\"moving\": [\"car\", \"person\"]}。如果无法判断请输出空列表。"
    )
    client = OpenAI(api_key=api_key, base_url=qwen_api_base_url)
    print(
        f"[INFO] Qwen API fallback candidates: "
        f"{_build_qwen_api_model_candidates(qwen_api_model, qwen_api_model_list)}"
    )

    moving_sets: List[List[str]] = []
    for path in keyframe_paths:
        raw, used_model, _attempted_models = _run_qwen_api_chat_with_fallback(
            client=client,
            model=qwen_api_model,
            fallback_models=qwen_api_model_list,
            image_paths=[path],
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        if used_model != qwen_api_model:
            print(f"[INFO] Qwen motion API resolved model: {used_model}")
        moving = _parse_json_list(raw, "moving")
        if moving:
            moving_sets.append(moving)
    return _merge_labels(moving_sets, None, None)


def _run_qwen_motion_labels(
    keyframe_paths: List[Path],
    qwen_backend: str,
    qwen_model_path: str,
    qwen_api_model: str,
    qwen_api_model_list: str,
    qwen_api_base_url: str,
    qwen_api_key_env: str,
    max_new_tokens: int,
) -> List[str]:
    if qwen_backend == "api":
        return _run_qwen_motion_labels_api(
            keyframe_paths=keyframe_paths,
            qwen_api_model=qwen_api_model,
            qwen_api_model_list=qwen_api_model_list,
            qwen_api_base_url=qwen_api_base_url,
            qwen_api_key_env=qwen_api_key_env,
            max_new_tokens=max_new_tokens,
        )
    if qwen_backend == "local":
        return _run_qwen_motion_labels_local(
            keyframe_paths=keyframe_paths,
            qwen_model_path=qwen_model_path,
            max_new_tokens=max_new_tokens,
        )
    raise ValueError(f"Unsupported qwen backend: {qwen_backend}")


# 常驻模型缓存:SAM3 video model 按 ckpt 路径缓存,跨视频复用(sam3_server 据此实现"只载一次")。
_SAM3_MODEL_CACHE: Dict[str, Any] = {}


def load_once(sam3_ckpt: Optional[str] = None):
    """一次性加载 SAM3 video model 并缓存;同一 ckpt 二次调用直接复用句柄。

    返回 (sam3_model, resolved_ckpt_path_or_None)。init_state 仍按视频单独调用。
    注:masks 模式下 Qwen 标签走 API(无需常驻本地模型),故此处只常驻 SAM3。
    """
    ckpt_path = Path(sam3_ckpt).resolve() if sam3_ckpt else None
    if ckpt_path is not None and not ckpt_path.exists():
        print(f"[WARN] SAM3 checkpoint not found: {ckpt_path}. Falling back to HF.")
        ckpt_path = None
    key = str(ckpt_path or "__HF__")
    model = _SAM3_MODEL_CACHE.get(key)
    if model is None:
        print(f"[INFO] Loading SAM3 checkpoint: {ckpt_path or 'HF default'}")
        try:
            from sam3.model_builder import build_sam3_video_model  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "SAM3 dependencies not available. Please run masks in the sam3 env."
            ) from exc
        model = build_sam3_video_model(
            checkpoint_path=str(ckpt_path) if ckpt_path else None,
            load_from_HF=ckpt_path is None,
        )
        _SAM3_MODEL_CACHE[key] = model
        print(f"[INFO] SAM3 model resident (cached): {ckpt_path or 'HF default'}")
    else:
        print(f"[INFO] Reuse resident SAM3 model: {ckpt_path or 'HF default'}")
    return model, ckpt_path


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Qwen + SAM3 video masks for 4D reconstruction")
    parser.add_argument("--video-path", type=Path, required=True, help="Input video path")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=("all", "labels", "masks"),
        help="Run labels only, masks only, or both",
    )
    parser.add_argument(
        "--labels-json",
        type=Path,
        default=None,
        help="Use existing labels json (for masks mode)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="",
        help="Comma-separated labels to bypass Qwen",
    )
    parser.add_argument(
        "--dynamic-source",
        type=str,
        default="motion",
        choices=("motion", "qwen", "hybrid"),
        help="How to decide dynamic objects",
    )
    parser.add_argument(
        "--qwen-motion",
        action="store_true",
        help="Use Qwen to infer moving labels (used with dynamic-source=qwen/hybrid)",
    )
    parser.add_argument(
        "--dynamic-labels",
        type=str,
        default="",
        help="Comma-separated dynamic labels (override)",
    )
    parser.add_argument(
        "--static-labels",
        type=str,
        default="",
        help="Comma-separated static labels (override)",
    )
    parser.add_argument(
        "--rigid-labels",
        type=str,
        default="",
        help="Comma-separated labels to force rigid category",
    )
    parser.add_argument(
        "--deform-labels",
        type=str,
        default="",
        help="Comma-separated labels to force deform category",
    )
    parser.add_argument(
        "--default-dynamic-category",
        type=str,
        default="rigid",
        choices=("rigid", "deform"),
        help="Category for dynamic objects not in rigid/deform lists",
    )
    parser.add_argument(
        "--qwen-backend",
        type=str,
        default="api",
        choices=("api", "local"),
        help="Qwen label backend: api (default) or local model",
    )
    parser.add_argument(
        "--qwen-model",
        type=str,
        default="@CKPTS@/public_ckpts/model/Qwen3-VL-32B-Instruct",
        help="Local Qwen model path or HF ID (used when backend=local)",
    )
    parser.add_argument(
        "--qwen-api-model",
        type=str,
        default=DEFAULT_QWEN_API_MODEL,
        help="Qwen API model name (used when backend=api)",
    )
    parser.add_argument(
        "--qwen-api-model-list",
        type=str,
        default=DEFAULT_QWEN_API_MODEL_LIST,
        help="Comma/space-separated fallback Qwen API models used when the primary model is unavailable or out of quota",
    )
    parser.add_argument(
        "--qwen-api-base-url",
        type=str,
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="DashScope OpenAI-compatible base URL (used when backend=api)",
    )
    parser.add_argument(
        "--qwen-api-key-env",
        type=str,
        default="DASHSCOPE_API_KEY",
        help="Environment variable name for API key",
    )
    parser.add_argument(
        "--qwen-category-pass",
        type=int,
        default=0,
        choices=(0, 1),
        help="Run a second Qwen API call to classify labels into static/rigid/deform",
    )
    parser.add_argument(
        "--qwen-category-pass-strict",
        type=int,
        default=1,
        choices=(0, 1),
        help="Fail if second-pass category payload is invalid or incomplete",
    )
    parser.add_argument(
        "--qwen-category-api-model",
        type=str,
        default="",
        help="Qwen API model for second-pass category classification (default: --qwen-api-model)",
    )
    parser.add_argument(
        "--qwen-category-max-new-tokens",
        type=int,
        default=512,
        help="Max new tokens for second-pass category classification",
    )
    parser.add_argument(
        "--qwen-label-category-mode",
        type=str,
        default="legacy",
        choices=("legacy", "single_pass", "dual_pass"),
        help="Category source mode: legacy rules, single-pass labels+category, or dual-pass category API",
    )
    parser.add_argument(
        "--qwen-label-category-strict",
        type=int,
        default=1,
        choices=(0, 1),
        help="Strict validation for qwen-label-category-mode (fail on invalid/missing category)",
    )
    parser.add_argument(
        "--qwen-label-category-model",
        type=str,
        default="",
        help="Model for qwen-label-category-mode (default: --qwen-api-model)",
    )
    parser.add_argument("--keyframe-count", type=int, default=5, help="Number of keyframes")
    parser.add_argument(
        "--keyframe-max-side",
        type=int,
        default=1280,
        help="Max side length for keyframe images (resize if larger). Set 0 to disable.",
    )
    parser.add_argument("--max-objects", type=int, default=15, help="Max labels per keyframe")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Qwen max new tokens")
    parser.add_argument(
        "--max-count-per-label",
        type=int,
        default=20,
        help="Max instances per label (Qwen post-processing)",
    )
    parser.add_argument(
        "--aggregate-threshold",
        type=int,
        default=10,
        help="Aggregate threshold for Qwen label counts",
    )
    parser.add_argument("--keep-labels", type=str, default="", help="Comma-separated keep list")
    parser.add_argument("--drop-labels", type=str, default="", help="Comma-separated drop list")
    parser.add_argument(
        "--sam3-ckpt",
        type=str,
        default="@SAM3_DIR@/checkpoints/sam3/sam3.pt",
        help="SAM3 checkpoint path",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs"),
        help="Output root directory",
    )
    parser.add_argument(
        "--min-obj-area",
        type=int,
        default=200,
        help="Minimum mask area to keep an instance",
    )
    parser.add_argument(
        "--static-iou-thresh",
        type=float,
        default=0.6,
        help="Mean IoU threshold for static classification",
    )
    parser.add_argument(
        "--static-motion-px",
        type=float,
        default=10.0,
        help="Mean centroid motion threshold (px) for static classification",
    )
    parser.add_argument(
        "--high-iou-static",
        type=float,
        default=0.8,
        help="If IoU >= this, allow a higher motion threshold",
    )
    parser.add_argument(
        "--high-iou-motion-mult",
        type=float,
        default=3.0,
        help="Motion multiplier for high-IoU static objects",
    )
    parser.add_argument(
        "--occlusion-area-ratio",
        type=float,
        default=0.6,
        help="Frames with area < median*ratio are treated as occluded",
    )
    parser.add_argument(
        "--occlusion-overlap-ratio",
        type=float,
        default=0.2,
        help="If overlap with dynamic union exceeds this ratio, treat as occluded",
    )
    parser.add_argument(
        "--min-valid-frames",
        type=int,
        default=10,
        help="Minimum valid frames to judge static",
    )
    parser.add_argument(
        "--dynamic-seed-motion-mult",
        type=float,
        default=3.0,
        help="Seed dynamic if motion >= static_motion * mult",
    )
    parser.add_argument(
        "--dynamic-seed-iou-ratio",
        type=float,
        default=0.5,
        help="Seed dynamic if IoU <= static_iou_thresh * ratio",
    )
    parser.add_argument(
        "--prompt-frame",
        type=int,
        default=0,
        help="Frame index to apply SAM3 text prompt",
    )
    parser.add_argument(
        "--post-only",
        action="store_true",
        help="Skip SAM3 inference and recompute summary/config from existing masks",
    )
    parser.add_argument(
        "--recon-root",
        type=Path,
        default=None,
        help="Output directory for recon-ready config (default: output_root/recon_ready/<video>)",
    )
    parser.add_argument(
        "--batch-config",
        type=Path,
        default=Path("@ENGINE_DIR@/config/batch_config_example.json"),
        help="Batch config path for pipeline config generation",
    )
    args = parser.parse_args(argv)
    run_masks(args)


def run_masks(args) -> None:
    """单视频 mask 生成主流程(已解析的 args)。模型经 load_once 常驻复用。"""
    video_path = args.video_path.resolve()
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    num_frames, fps, width, height = _video_info(video_path)
    video_name = video_path.stem

    output_root = args.output_root.resolve()
    keyframe_dir = output_root / "keyframes" / video_name
    mask_root = output_root / "masks" / video_name
    meta_dir = output_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    labels_per_keyframe: Dict[int, List[str]] = {}
    merged_labels: List[str] = []
    labels_json_used: Optional[Path] = None
    keyframes_out: List[int] = []
    moving_labels_from_qwen: List[str] = []
    label_categories_from_qwen: Dict[str, str] = {}
    label_category_reasons_from_qwen: Dict[str, str] = {}
    label_visual_descriptions_from_qwen: Dict[str, str] = {}
    label_prompt_aliases: Dict[str, str] = {}
    label_category_source = "legacy_rules"
    label_category_meta_path = meta_dir / f"{video_name}_label_categories_qwen.json"

    if args.labels:
        merged_labels = [x.strip() for x in args.labels.split(",") if x.strip()]

    labels_json_path = (
        args.labels_json.resolve()
        if args.labels_json
        else (output_root / "metadata" / f"{video_name}_labels.json")
    )

    qwen_backend = args.qwen_backend
    # If backend is not explicitly given, selecting a local model implies local inference.
    if not _arg_present("--qwen-backend") and _arg_present("--qwen-model"):
        qwen_backend = "local"
    print(f"[INFO] Qwen backend: {qwen_backend}")
    if qwen_backend == "api":
        print(f"[INFO] Qwen API model: {args.qwen_api_model}")
        print(
            "[INFO] Qwen API model candidates: "
            f"{_build_qwen_api_model_candidates(args.qwen_api_model, args.qwen_api_model_list)}"
        )
    else:
        print(f"[INFO] Qwen local model: {args.qwen_model}")

    qwen_category_pass_enabled = bool(int(args.qwen_category_pass))
    qwen_category_pass_strict = bool(int(args.qwen_category_pass_strict))
    qwen_category_api_model = args.qwen_category_api_model.strip() or args.qwen_api_model

    label_category_mode = str(args.qwen_label_category_mode)
    label_category_strict = bool(int(args.qwen_label_category_strict))
    label_category_model = args.qwen_label_category_model.strip() or args.qwen_api_model

    # Backward compatibility:
    # - legacy + --qwen-category-pass 1 -> dual_pass
    # - single_pass ignores old second-pass switch
    if label_category_mode == "legacy" and qwen_category_pass_enabled:
        label_category_mode = "dual_pass"
        print("[INFO] qwen-category-pass detected; switch qwen-label-category-mode to dual_pass.")
    if label_category_mode == "single_pass" and qwen_category_pass_enabled:
        print("[WARN] qwen-category-pass is ignored in single_pass mode.")

    if label_category_mode in ("single_pass", "dual_pass"):
        print(
            f"[INFO] Qwen label category mode: {label_category_mode} "
            f"(model={label_category_model if label_category_mode == 'single_pass' else qwen_category_api_model}, strict={int(label_category_strict)})"
        )

    if args.mode in ("labels", "all") and not merged_labels:
        keyframe_indices = _sample_keyframes(num_frames, args.keyframe_count)
        keyframe_paths = _extract_keyframes(
            video_path, keyframe_indices, keyframe_dir, args.keyframe_max_side
        )

        keep_set = {_simple_normalize(x) for x in args.keep_labels.split(",") if x.strip()}
        drop_set = {_simple_normalize(x) for x in args.drop_labels.split(",") if x.strip()}

        if label_category_mode == "single_pass":
            if qwen_backend != "api":
                raise RuntimeError("single_pass category mode currently requires --qwen-backend api.")
            (
                merged_labels,
                labels_per_keyframe,
                label_categories_from_qwen,
                label_category_reasons_from_qwen,
                label_visual_descriptions_from_qwen,
                category_meta,
            ) = _run_qwen_labels_and_categories_api(
                keyframe_paths=keyframe_paths,
                qwen_api_model=label_category_model,
                qwen_api_model_list=args.qwen_api_model_list,
                qwen_api_base_url=args.qwen_api_base_url,
                qwen_api_key_env=args.qwen_api_key_env,
                max_new_tokens=args.max_new_tokens,
                max_objects=args.max_objects,
                aggregate_threshold=args.aggregate_threshold,
                keep_set=keep_set if keep_set else None,
                drop_set=drop_set if drop_set else None,
                strict=label_category_strict,
            )
            label_category_source = "qwen_single_pass"
            _write_qwen_category_meta(label_category_meta_path, category_meta)
        else:
            merged_labels, labels_per_keyframe = _run_qwen_labels(
                keyframe_paths=keyframe_paths,
                qwen_backend=qwen_backend,
                qwen_model_path=args.qwen_model,
                qwen_api_model=args.qwen_api_model,
                qwen_api_model_list=args.qwen_api_model_list,
                qwen_api_base_url=args.qwen_api_base_url,
                qwen_api_key_env=args.qwen_api_key_env,
                max_new_tokens=args.max_new_tokens,
                max_objects=args.max_objects,
                max_count_per_label=args.max_count_per_label,
                aggregate_threshold=args.aggregate_threshold,
                keep_set=keep_set if keep_set else None,
                drop_set=drop_set if drop_set else None,
            )
            if args.qwen_motion and args.dynamic_source in ("qwen", "hybrid"):
                moving_labels_from_qwen = _run_qwen_motion_labels(
                        keyframe_paths=keyframe_paths,
                        qwen_backend=qwen_backend,
                        qwen_model_path=args.qwen_model,
                        qwen_api_model=args.qwen_api_model,
                        qwen_api_model_list=args.qwen_api_model_list,
                        qwen_api_base_url=args.qwen_api_base_url,
                        qwen_api_key_env=args.qwen_api_key_env,
                        max_new_tokens=args.max_new_tokens,
                )
        if not merged_labels:
            raise RuntimeError("No labels found from Qwen. Abort.")
        _write_labels_json(
            labels_json_path,
            video_path,
            num_frames,
            fps,
            width,
            height,
            keyframe_indices,
            merged_labels,
            labels_per_keyframe,
        )
        if moving_labels_from_qwen or label_categories_from_qwen:
            labels_payload = _load_labels_json(labels_json_path)
            if moving_labels_from_qwen:
                labels_payload["moving_labels"] = moving_labels_from_qwen
            if label_categories_from_qwen:
                labels_payload["label_categories"] = label_categories_from_qwen
                labels_payload["label_category_reasons"] = label_category_reasons_from_qwen
                labels_payload["label_visual_descriptions"] = label_visual_descriptions_from_qwen
                labels_payload["label_category_source"] = label_category_source
                labels_payload["label_category_meta"] = str(label_category_meta_path)
            with labels_json_path.open("w", encoding="utf-8") as f:
                json.dump(labels_payload, f, indent=2)
        labels_json_used = labels_json_path
        keyframes_out = keyframe_indices
        print(f"[OK] Labels saved: {labels_json_path}")
    elif args.mode in ("labels", "all") and merged_labels:
        if label_category_mode == "single_pass":
            raise RuntimeError(
                "single_pass category mode requires Qwen-generated labels; do not pass --labels manually."
            )
        _write_labels_json(
            labels_json_path,
            video_path,
            num_frames,
            fps,
            width,
            height,
            [],
            merged_labels,
            labels_per_keyframe,
        )
        labels_json_used = labels_json_path
        print(f"[OK] Labels saved: {labels_json_path}")

    dual_pass_strict = label_category_strict
    if _arg_present("--qwen-category-pass-strict"):
        dual_pass_strict = qwen_category_pass_strict

    if label_category_mode == "dual_pass" and args.mode in ("labels", "all"):
        if qwen_backend != "api":
            raise RuntimeError(
                "dual_pass category mode currently requires --qwen-backend api."
            )
        if not merged_labels:
            raise RuntimeError("dual_pass category mode requires non-empty labels.")
        try:
            label_categories_from_qwen, category_meta = _run_qwen_label_categories_api(
                labels=merged_labels,
                qwen_api_model=qwen_category_api_model,
                qwen_api_model_list=args.qwen_api_model_list,
                qwen_api_base_url=args.qwen_api_base_url,
                qwen_api_key_env=args.qwen_api_key_env,
                max_new_tokens=args.qwen_category_max_new_tokens,
                strict=dual_pass_strict,
            )
            label_category_source = "qwen_second_pass"
            _write_qwen_category_meta(label_category_meta_path, category_meta)
            if labels_json_path.exists():
                labels_payload = _load_labels_json(labels_json_path)
                labels_payload["label_categories"] = label_categories_from_qwen
                labels_payload["label_category_reasons"] = {}
                labels_payload["label_visual_descriptions"] = {}
                labels_payload["label_category_source"] = label_category_source
                labels_payload["label_category_meta"] = str(label_category_meta_path)
                with labels_json_path.open("w", encoding="utf-8") as f:
                    json.dump(labels_payload, f, indent=2)
            print(f"[OK] Qwen label categories saved: {label_category_meta_path}")
        except Exception:
            if dual_pass_strict:
                raise
            print("[WARN] Qwen category pass failed; fallback to legacy category rules.")

    if args.mode == "labels":
        return

    if not merged_labels:
        if labels_json_path.exists():
            labels_payload = _load_labels_json(labels_json_path)
            merged_labels = list(labels_payload.get("labels", []))
            labels_per_keyframe = {
                int(k): v for k, v in labels_payload.get("labels_per_keyframe", {}).items()
            }
            keyframes_out = list(labels_payload.get("keyframes", []))
            moving_labels_from_qwen = list(labels_payload.get("moving_labels", []))
            raw_prompt_aliases = labels_payload.get("label_prompt_aliases")
            if not isinstance(raw_prompt_aliases, dict):
                raw_prompt_aliases = labels_payload.get("sam3_prompt_aliases")
            if isinstance(raw_prompt_aliases, dict):
                label_prompt_aliases = {
                    _simple_normalize(str(k)): str(v).strip()
                    for k, v in raw_prompt_aliases.items()
                    if _simple_normalize(str(k)) and str(v).strip()
                }
            raw_label_categories = labels_payload.get("label_categories")
            if isinstance(raw_label_categories, dict):
                label_categories_from_qwen = _extract_label_category_mapping(
                    {"label_categories": raw_label_categories},
                    labels=merged_labels,
                    strict=label_category_strict,
                )
                if label_categories_from_qwen:
                    raw_reasons = labels_payload.get("label_category_reasons")
                    if isinstance(raw_reasons, dict):
                        label_category_reasons_from_qwen = {
                            _simple_normalize(str(k)): str(v)
                            for k, v in raw_reasons.items()
                            if _simple_normalize(str(k))
                        }
                    raw_visuals = labels_payload.get("label_visual_descriptions")
                    if isinstance(raw_visuals, dict):
                        label_visual_descriptions_from_qwen = {
                            _simple_normalize(str(k)): str(v)
                            for k, v in raw_visuals.items()
                            if _simple_normalize(str(k))
                        }
                    label_category_source = str(
                        labels_payload.get("label_category_source") or "qwen_second_pass"
                    )
                    meta_raw = labels_payload.get("label_category_meta")
                    if isinstance(meta_raw, str) and meta_raw.strip():
                        label_category_meta_path = Path(meta_raw)
            labels_json_used = labels_json_path
        else:
            raise RuntimeError(
                "Labels not found. Provide --labels, or run with --mode labels in qwen env."
            )

    if label_category_mode in ("single_pass", "dual_pass") and not label_categories_from_qwen:
        raise RuntimeError(
            f"{label_category_mode} category mode enabled but label_categories are missing. "
            "Run --mode labels (step 1) with the same qwen-label-category-mode first."
        )

    print(f"[INFO] Labels ({len(merged_labels)}): {merged_labels}")

    # SAM3 inference(模型经 load_once 常驻复用:同一进程内跨视频只构建一次,init_state 每视频新建)
    ckpt_path = Path(args.sam3_ckpt).resolve() if args.sam3_ckpt else None
    sam3_model = None
    inference_state = None
    if not args.post_only:
        sam3_model, ckpt_path = load_once(args.sam3_ckpt)
        inference_state = sam3_model.init_state(resource_path=str(video_path))

    objects_summary: List[Dict[str, object]] = []
    dynamic_overrides = {
        _simple_normalize(x) for x in args.dynamic_labels.split(",") if x.strip()
    }
    static_overrides = {
        _simple_normalize(x) for x in args.static_labels.split(",") if x.strip()
    }
    rigid_labels = {
        _simple_normalize(x) for x in args.rigid_labels.split(",") if x.strip()
    }
    deform_labels = {
        _simple_normalize(x) for x in args.deform_labels.split(",") if x.strip()
    }

    def _decide_category(
        label_norm: str,
        is_static_in: bool,
        force_static_in: bool,
        force_dynamic_in: bool,
    ) -> Tuple[bool, bool, bool, str, str]:
        if label_categories_from_qwen:
            qwen_cat = label_categories_from_qwen.get(label_norm)
            if qwen_cat is None:
                if label_category_mode in ("single_pass", "dual_pass") and label_category_strict:
                    raise RuntimeError(
                        f"Missing Qwen category for label '{label_norm}' while strict mode is enabled."
                    )
            else:
                if qwen_cat == "static":
                    return True, True, False, "static", label_category_source
                return False, False, True, qwen_cat, label_category_source

        is_static = bool(is_static_in)
        force_static = bool(force_static_in)
        force_dynamic = bool(force_dynamic_in)
        if args.dynamic_source in ("qwen", "hybrid") and moving_labels_from_qwen:
            if label_norm in moving_labels_from_qwen:
                force_dynamic = True
            elif args.dynamic_source == "qwen":
                force_static = True

        if force_static:
            is_static = True
        if force_dynamic:
            is_static = False

        if not is_static:
            if label_norm in deform_labels:
                category = "deform"
            elif label_norm in rigid_labels:
                category = "rigid"
            else:
                category = args.default_dynamic_category
        else:
            category = "static"
        return is_static, force_static, force_dynamic, category, "legacy_rules"

    if not args.post_only:
        assert sam3_model is not None and inference_state is not None
        for label in merged_labels:
            label_norm = _simple_normalize(label)
            prompt_label = label_prompt_aliases.get(label_norm, label)
            if prompt_label != label:
                print(f"[INFO] SAM3 prompt: {label} -> {prompt_label}")
            else:
                print(f"[INFO] SAM3 prompt: {label}")
            prompt_frame = min(max(0, args.prompt_frame), max(0, num_frames - 1))
            sam3_model.add_prompt(inference_state, frame_idx=prompt_frame, text_str=prompt_label)

            obj_masks: Dict[int, Dict[int, np.ndarray]] = {}
            obj_max_area: Dict[int, int] = {}

            for frame_idx, out in sam3_model.propagate_in_video(
                inference_state,
                start_frame_idx=0,
                max_frame_num_to_track=num_frames,
                reverse=False,
            ):
                if out is None:
                    continue
                obj_ids = out.get("out_obj_ids", [])
                masks = out.get("out_binary_masks", [])
                for obj_id, mask in zip(obj_ids, masks):
                    area = int(mask.sum())
                    if area <= 0:
                        continue
                    obj_masks.setdefault(int(obj_id), {})[int(frame_idx)] = mask
                    obj_max_area[int(obj_id)] = max(obj_max_area.get(int(obj_id), 0), area)

            # reset for next label
            sam3_model.reset_state(inference_state)

            # filter and save
            kept_obj_ids = [oid for oid, max_a in obj_max_area.items() if max_a >= args.min_obj_area]
            kept_obj_ids.sort()

            for inst_idx, obj_id in enumerate(kept_obj_ids, start=1):
                label_id = _safe_id(label)
                obj_name = f"{label_id}_{inst_idx:02d}"
                obj_dir = mask_root / obj_name
                masks_by_frame = obj_masks.get(obj_id, {})

                is_static, med_iou, med_motion, valid_frames, occluded_frames, area_med = _classify_static(
                    masks_by_frame,
                    args.static_iou_thresh,
                    args.static_motion_px,
                    args.occlusion_area_ratio,
                    args.min_valid_frames,
                    args.high_iou_static,
                    args.high_iou_motion_mult,
                )

                force_static = label_norm in static_overrides
                force_dynamic = label_norm in dynamic_overrides
                is_static, force_static, force_dynamic, category, category_source = _decide_category(
                    label_norm=label_norm,
                    is_static_in=is_static,
                    force_static_in=force_static,
                    force_dynamic_in=force_dynamic,
                )
                _save_masks(obj_dir, num_frames, masks_by_frame)

                objects_summary.append(
                    {
                        "name": obj_name,
                        "label": label,
                        "sam3_obj_id": int(obj_id),
                        "frames_with_mask": len(masks_by_frame),
                        "max_area": int(obj_max_area.get(obj_id, 0)),
                        "median_area": float(area_med),
                        "valid_frames": int(valid_frames),
                        "occluded_frames": int(occluded_frames),
                        "median_iou": float(med_iou),
                        "median_motion_px": float(med_motion),
                        "is_static": bool(is_static),
                        "category": category,
                        "category_source": category_source,
                        "force_static": force_static,
                        "force_dynamic": force_dynamic,
                    }
                )
    else:
        obj_dirs = _list_object_dirs(mask_root)
        for obj_dir in obj_dirs:
            obj_name = obj_dir.name
            label = _parse_label_from_dir(obj_name)
            masks_by_frame: Dict[int, np.ndarray] = {}
            max_area = 0
            for fid in range(num_frames):
                mask = _load_mask(obj_dir / f"frame_{fid:06d}.png")
                if mask is None:
                    continue
                area = int(mask.sum())
                if area <= 0:
                    continue
                masks_by_frame[fid] = mask
                max_area = max(max_area, area)
            if max_area < args.min_obj_area:
                continue
            is_static, med_iou, med_motion, valid_frames, occluded_frames, area_med = _classify_static(
                masks_by_frame,
                args.static_iou_thresh,
                args.static_motion_px,
                args.occlusion_area_ratio,
                args.min_valid_frames,
                args.high_iou_static,
                args.high_iou_motion_mult,
            )
            label_norm = _simple_normalize(label)
            force_static = label_norm in static_overrides
            force_dynamic = label_norm in dynamic_overrides
            is_static, force_static, force_dynamic, category, category_source = _decide_category(
                label_norm=label_norm,
                is_static_in=is_static,
                force_static_in=force_static,
                force_dynamic_in=force_dynamic,
            )
            objects_summary.append(
                {
                    "name": obj_name,
                    "label": label,
                    "sam3_obj_id": -1,
                    "frames_with_mask": len(masks_by_frame),
                    "max_area": int(max_area),
                    "median_area": float(area_med),
                    "valid_frames": int(valid_frames),
                    "occluded_frames": int(occluded_frames),
                    "median_iou": float(med_iou),
                    "median_motion_px": float(med_motion),
                    "is_static": bool(is_static),
                    "category": category,
                    "category_source": category_source,
                    "force_static": force_static,
                    "force_dynamic": force_dynamic,
                }
            )

    _refine_with_occlusion(
        objects_summary=objects_summary,
        mask_root=mask_root,
        num_frames=num_frames,
        static_iou_thresh=args.static_iou_thresh,
        static_motion_px=args.static_motion_px,
        occlusion_area_ratio=args.occlusion_area_ratio,
        occlusion_overlap_ratio=args.occlusion_overlap_ratio,
        min_valid_frames=args.min_valid_frames,
        dynamic_seed_motion_mult=args.dynamic_seed_motion_mult,
        dynamic_seed_iou_ratio=args.dynamic_seed_iou_ratio,
        high_iou_thresh=args.high_iou_static,
        high_iou_motion_mult=args.high_iou_motion_mult,
    )

    summary = {
        "video": str(video_path),
        "video_name": video_name,
        "num_frames": int(num_frames),
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "keyframes": keyframes_out or _sample_keyframes(num_frames, args.keyframe_count),
        "labels": merged_labels,
        "labels_per_keyframe": {str(k): v for k, v in labels_per_keyframe.items()},
        "moving_labels": moving_labels_from_qwen,
        "objects": objects_summary,
        "mask_root": str(mask_root),
        "labels_json": str(labels_json_used) if labels_json_used else None,
        "qwen_label_category_mode": label_category_mode,
        "label_category_source": label_category_source,
        "label_categories": label_categories_from_qwen,
        "label_category_reasons": label_category_reasons_from_qwen,
        "label_visual_descriptions": label_visual_descriptions_from_qwen,
        "label_prompt_aliases": {
            label: label_prompt_aliases.get(_simple_normalize(label), label)
            for label in merged_labels
            if label_prompt_aliases.get(_simple_normalize(label), label) != label
        },
        "label_category_meta": (
            str(label_category_meta_path)
            if label_category_meta_path.exists()
            else None
        ),
    }
    summary_path = meta_dir / f"{video_name}_mask_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Recon-ready config
    recon_root = (
        args.recon_root
        if args.recon_root is not None
        else (output_root / "recon_ready" / video_name)
    )
    recon_root = recon_root.resolve()
    recon_root.mkdir(parents=True, exist_ok=True)
    pipeline_cfg = {
        "batch_config": str(args.batch_config.resolve()),
        "video_path": str(video_path),
        "output_root": str(output_root.resolve()),
        "mask_glob": "frame_*.png",
        "tracker_mask_mode": "static",
        "objects": [
            {
                "name": obj["name"],
                "masks_dir": str(mask_root / obj["name"]),
                "category": obj.get("category", "static"),
            }
            for obj in objects_summary
        ],
    }
    with (recon_root / "pipeline_config.json").open("w", encoding="utf-8") as f:
        json.dump(pipeline_cfg, f, indent=2)

    print(f"[OK] Masks saved to: {mask_root}")
    print(f"[OK] Summary: {summary_path}")
    print(f"[OK] Recon config: {recon_root / 'pipeline_config.json'}")


if __name__ == "__main__":
    main()
