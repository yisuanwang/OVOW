#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge masks from exactly two source labels into one object label and "
            "update mask_summary / pipeline_config metadata."
        )
    )
    parser.add_argument("--workspace-root", type=Path, required=True, help="Workspace root, e.g. demo_video_output/demo10")
    parser.add_argument("--scene-name", type=str, required=True, help="Scene/video name, e.g. demo10")
    parser.add_argument(
        "--source-labels",
        type=str,
        required=True,
        help="Exactly two comma-separated source labels to merge",
    )
    parser.add_argument(
        "--merged-label",
        type=str,
        default="",
        help="Optional output label name (default: '<label_a> with <label_b>')",
    )
    parser.add_argument(
        "--category",
        type=str,
        required=True,
        choices=("static", "rigid", "deform"),
        help="Category for the merged object",
    )
    parser.add_argument(
        "--backup",
        type=int,
        choices=[0, 1],
        default=1,
        help="Create timestamped backups for JSON files before writing",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned changes without writing")
    return parser.parse_args()


def _simple_normalize(text: Any) -> str:
    raw = str(text or "").strip().lower()
    raw = raw.replace("-", " ").replace("_", " ")
    raw = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in raw)
    return " ".join(raw.split()).strip()


def _safe_id(name: str) -> str:
    out: List[str] = []
    for ch in str(name or "").lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in (" ", "-", "_"):
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "obj"


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_json(path: Path, payload: Dict[str, Any], dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _backup_file(path: Path, enabled: bool, dry_run: bool) -> Optional[Path]:
    if not enabled or dry_run or not path.exists():
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.name}.bak_{ts}")
    shutil.copy2(path, backup)
    return backup


def _next_instance_index(label: str, existing_names: Sequence[str], mask_root: Path) -> int:
    label_id = _safe_id(label)
    names = set(existing_names)
    if mask_root.exists():
        for child in mask_root.iterdir():
            if child.is_dir():
                names.add(child.name)
    prefix = f"{label_id}_"
    max_idx = 0
    for name in names:
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return max_idx + 1


def _load_mask(mask_path: Path) -> Optional[np.ndarray]:
    if not mask_path.exists():
        return None
    arr = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
    return arr > 0


def _save_masks(obj_dir: Path, num_frames: int, masks_by_frame: Dict[int, np.ndarray], dry_run: bool) -> None:
    if dry_run:
        return
    obj_dir.mkdir(parents=True, exist_ok=True)
    for stale in obj_dir.glob("frame_*.png"):
        stale.unlink(missing_ok=True)
    if masks_by_frame:
        sample = next(iter(masks_by_frame.values()))
        blank = np.zeros(sample.shape[:2], dtype=np.uint8)
    else:
        blank = np.zeros((1, 1), dtype=np.uint8)
    for fid in range(num_frames):
        mask = masks_by_frame.get(fid)
        out = (mask.astype(np.uint8) * 255) if mask is not None else blank
        Image.fromarray(out).save(obj_dir / f"frame_{fid:06d}.png")


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def _mask_centroid(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _classify_stats(
    masks_by_frame: Dict[int, np.ndarray],
    static_iou_thresh: float = 0.6,
    static_motion_px: float = 10.0,
    occlusion_area_ratio: float = 0.6,
    min_valid_frames: int = 10,
    high_iou_thresh: float = 0.8,
    high_iou_motion_mult: float = 3.0,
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

    valid_ids = [fid for fid, area in zip(frame_ids, areas) if area >= area_med * occlusion_area_ratio]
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


def _replace_labels(seq: Sequence[Any], source_norms: set[str], merged_label: str) -> List[str]:
    out: List[str] = []
    added = False
    seen = set()
    merged_norm = _simple_normalize(merged_label)
    for item in seq:
        label = str(item)
        norm = _simple_normalize(label)
        if not norm:
            continue
        if norm in source_norms or norm == merged_norm:
            if not added and merged_norm not in seen:
                out.append(merged_label)
                seen.add(merged_norm)
                added = True
            continue
        if norm not in seen:
            out.append(label)
            seen.add(norm)
    if not added and merged_norm not in seen:
        out.append(merged_label)
    return out


def _remove_mapping_keys(mapping: Any, remove_norms: set[str]) -> Dict[str, Any]:
    if not isinstance(mapping, dict):
        return {}
    return {str(k): v for k, v in mapping.items() if _simple_normalize(k) not in remove_norms}


def _collect_texts(mapping: Any, source_norms: set[str]) -> List[str]:
    if not isinstance(mapping, dict):
        return []
    vals: List[str] = []
    seen = set()
    for key, value in mapping.items():
        if _simple_normalize(key) not in source_norms:
            continue
        text = str(value or "").strip()
        if not text:
            continue
        norm = text.casefold()
        if norm in seen:
            continue
        seen.add(norm)
        vals.append(text)
    return vals


def _make_reason(src_labels: Sequence[str]) -> str:
    return "manual_mask_merge: " + " + ".join(src_labels)


def main() -> int:
    args = parse_args()

    workspace_root = args.workspace_root.expanduser().resolve()
    scene_name = str(args.scene_name).strip()
    if not workspace_root.is_dir():
        raise FileNotFoundError(f"workspace root not found: {workspace_root}")
    if not scene_name:
        raise RuntimeError("--scene-name cannot be empty")

    raw_src = [x.strip() for x in str(args.source_labels).split(",") if x.strip()]
    if len(raw_src) != 2:
        raise RuntimeError("--source-labels must contain exactly two labels")
    src_norms = {_simple_normalize(x) for x in raw_src}
    if len(src_norms) != 2:
        raise RuntimeError("The two source labels must be different")

    merged_label = str(args.merged_label).strip() or f"{raw_src[0]} with {raw_src[1]}"
    merged_norm = _simple_normalize(merged_label)
    if not merged_norm:
        raise RuntimeError("Merged label is empty after normalization")
    category = str(args.category).strip().lower()

    labels_json = workspace_root / "metadata" / f"{scene_name}_labels.json"
    summary_json = workspace_root / "metadata" / f"{scene_name}_mask_summary.json"
    cfg_main = workspace_root / "recon_ready" / scene_name / "pipeline_config.json"
    cfg_effective = workspace_root / "recon_ready" / scene_name / "pipeline_config_effective.json"

    if not labels_json.exists():
        raise FileNotFoundError(labels_json)
    if not summary_json.exists():
        raise FileNotFoundError(summary_json)
    if not cfg_main.exists():
        raise FileNotFoundError(cfg_main)

    labels_payload = _load_json(labels_json)
    summary_payload = _load_json(summary_json)
    cfg_main_payload = _load_json(cfg_main)
    cfg_effective_payload = _load_json(cfg_effective) if cfg_effective.exists() else None

    meta_path_raw = str(labels_payload.get("label_category_meta", "")).strip()
    meta_path = Path(meta_path_raw).expanduser()
    if meta_path_raw:
        if not meta_path.is_absolute():
            meta_path = (labels_json.parent / meta_path).resolve()
        else:
            meta_path = meta_path.resolve()
    else:
        meta_path = None
    meta_payload = _load_json(meta_path) if meta_path and meta_path.exists() else None

    mask_root = Path(str(summary_payload.get("mask_root", "")).strip() or (workspace_root / "masks" / scene_name))
    if not mask_root.is_absolute():
        mask_root = (workspace_root / mask_root).resolve()
    else:
        mask_root = mask_root.resolve()
    if not mask_root.exists():
        raise FileNotFoundError(f"mask_root not found: {mask_root}")

    summary_objects = list(summary_payload.get("objects", [])) if isinstance(summary_payload.get("objects"), list) else []
    if not summary_objects:
        raise RuntimeError(f"No objects found in summary: {summary_json}")
    source_objects = [obj for obj in summary_objects if _simple_normalize(obj.get("label", "")) in src_norms]
    if not source_objects:
        raise RuntimeError(f"No summary objects found for source labels: {raw_src}")

    existing_merged = [
        obj for obj in summary_objects
        if _simple_normalize(obj.get("label", "")) == merged_norm
        and obj.get("name") not in {o.get("name") for o in source_objects}
    ]
    if existing_merged:
        raise RuntimeError(
            f"Merged label '{merged_label}' already exists as {[obj.get('name') for obj in existing_merged]}; "
            "please remove it first or choose a different --merged-label."
        )

    num_frames = int(summary_payload.get("num_frames", 0) or 0)
    if num_frames <= 0:
        raise RuntimeError(f"Invalid num_frames in summary: {num_frames}")

    union_masks: Dict[int, np.ndarray] = {}
    shape: Optional[Tuple[int, int]] = None
    src_names = [str(obj.get("name")) for obj in source_objects if str(obj.get("name", "")).strip()]
    for obj_name in src_names:
        obj_dir = mask_root / obj_name
        if not obj_dir.exists():
            raise FileNotFoundError(f"Source mask dir missing: {obj_dir}")
        for fid in range(num_frames):
            mask = _load_mask(obj_dir / f"frame_{fid:06d}.png")
            if mask is None:
                continue
            if shape is None:
                shape = mask.shape[:2]
            if mask.any():
                union_masks[fid] = mask if fid not in union_masks else np.logical_or(union_masks[fid], mask)
            elif fid not in union_masks and shape is None:
                shape = mask.shape[:2]

    if shape is None or not union_masks:
        raise RuntimeError("Merged masks are empty; nothing to write.")

    kept_names = [str(obj.get("name")) for obj in summary_objects if str(obj.get("name")) not in src_names]
    new_idx = _next_instance_index(merged_label, kept_names, mask_root)
    merged_name = f"{_safe_id(merged_label)}_{new_idx:02d}"
    merged_dir = mask_root / merged_name

    _save_masks(merged_dir, num_frames, union_masks, dry_run=args.dry_run)

    _, med_iou, med_motion, valid_frames, occluded_frames, area_med = _classify_stats(union_masks)
    max_area = max(int(mask.sum()) for mask in union_masks.values()) if union_masks else 0

    merged_obj = {
        "name": merged_name,
        "label": merged_label,
        "sam3_obj_id": -1,
        "frames_with_mask": int(len(union_masks)),
        "max_area": int(max_area),
        "median_area": float(area_med),
        "valid_frames": int(valid_frames),
        "occluded_frames": int(occluded_frames),
        "median_iou": float(med_iou),
        "median_motion_px": float(med_motion),
        "is_static": bool(category == "static"),
        "category": category,
        "category_source": "manual_label_merge",
        "force_static": bool(category == "static"),
        "force_dynamic": bool(category != "static"),
        "seed_dynamic": bool(category != "static"),
    }

    first_src_index = min(
        idx for idx, obj in enumerate(summary_objects) if str(obj.get("name")) in src_names
    )
    new_summary_objects: List[Dict[str, Any]] = []
    inserted = False
    for idx, obj in enumerate(summary_objects):
        if idx == first_src_index and not inserted:
            new_summary_objects.append(merged_obj)
            inserted = True
        if str(obj.get("name")) in src_names:
            continue
        new_summary_objects.append(obj)
    if not inserted:
        new_summary_objects.append(merged_obj)

    combined_reason = _make_reason(raw_src)
    summary_visuals = summary_payload.get("label_visual_descriptions")
    source_visuals = _collect_texts(summary_visuals, src_norms)
    combined_visual = " + ".join(source_visuals)

    for payload in [labels_payload, summary_payload]:
        payload["labels"] = _replace_labels(payload.get("labels", []), src_norms, merged_label)
        lpk = payload.get("labels_per_keyframe")
        if isinstance(lpk, dict):
            payload["labels_per_keyframe"] = {
                str(k): _replace_labels(v if isinstance(v, list) else [], src_norms, merged_label)
                for k, v in lpk.items()
            }
        moving = payload.get("moving_labels")
        if isinstance(moving, list):
            new_moving = _replace_labels(moving, src_norms, merged_label)
            if category == "static":
                new_moving = [x for x in new_moving if _simple_normalize(x) != merged_norm]
            payload["moving_labels"] = new_moving

        categories = _remove_mapping_keys(payload.get("label_categories"), src_norms | {merged_norm})
        reasons = _remove_mapping_keys(payload.get("label_category_reasons"), src_norms | {merged_norm})
        visuals = _remove_mapping_keys(payload.get("label_visual_descriptions"), src_norms | {merged_norm})
        categories[merged_label] = category
        reasons[merged_label] = combined_reason
        visuals[merged_label] = combined_visual
        payload["label_categories"] = categories
        payload["label_category_reasons"] = reasons
        payload["label_visual_descriptions"] = visuals

    summary_payload["objects"] = new_summary_objects
    summary_payload["mask_root"] = str(mask_root)

    if meta_payload is not None:
        meta_payload["labels"] = _replace_labels(meta_payload.get("labels", []), src_norms, merged_label)
        categories = _remove_mapping_keys(meta_payload.get("label_categories"), src_norms | {merged_norm})
        reasons = _remove_mapping_keys(meta_payload.get("label_category_reasons"), src_norms | {merged_norm})
        visuals = _remove_mapping_keys(meta_payload.get("label_visual_descriptions"), src_norms | {merged_norm})
        categories[merged_label] = category
        reasons[merged_label] = combined_reason
        visuals[merged_label] = combined_visual
        meta_payload["label_categories"] = categories
        meta_payload["label_category_reasons"] = reasons
        meta_payload["label_visual_descriptions"] = visuals

        parsed_payload = meta_payload.get("parsed_payload")
        if not isinstance(parsed_payload, dict):
            parsed_payload = {}
            meta_payload["parsed_payload"] = parsed_payload
        parsed_objects = parsed_payload.get("objects")
        if not isinstance(parsed_objects, list):
            parsed_objects = []
        parsed_objects = [
            obj
            for obj in parsed_objects
            if _simple_normalize(obj.get("name", "")) not in src_norms | {merged_norm}
        ]
        parsed_objects.append(
            {
                "name": merged_label,
                "num": 1,
                "visual_description": combined_visual,
                "category": category,
                "reason": combined_reason,
                "is_occluded": False,
                "occluded_by": [],
            }
        )
        parsed_payload["objects"] = parsed_objects

    cfg_objects = list(cfg_main_payload.get("objects", [])) if isinstance(cfg_main_payload.get("objects"), list) else []
    cfg_main_payload["objects"] = [
        obj for obj in cfg_objects if str(obj.get("name")) not in src_names
    ] + [
        {
            "name": merged_name,
            "masks_dir": str((mask_root / merged_name).resolve()),
            "category": category,
        }
    ]

    if isinstance(cfg_effective_payload, dict):
        eff_objects = list(cfg_effective_payload.get("objects", [])) if isinstance(cfg_effective_payload.get("objects"), list) else []
        cfg_effective_payload["objects"] = [
            obj for obj in eff_objects if str(obj.get("name")) not in src_names
        ] + [
            {
                "name": merged_name,
                "masks_dir": str((mask_root / merged_name).resolve()),
                "category": category,
            }
        ]

    backup_enabled = bool(int(args.backup))
    for path in [labels_json, summary_json, cfg_main, cfg_effective if cfg_effective.exists() else None, meta_path]:
        if path is None:
            continue
        _backup_file(path, enabled=backup_enabled, dry_run=args.dry_run)

    _save_json(labels_json, labels_payload, dry_run=args.dry_run)
    _save_json(summary_json, summary_payload, dry_run=args.dry_run)
    _save_json(cfg_main, cfg_main_payload, dry_run=args.dry_run)
    if isinstance(cfg_effective_payload, dict) and cfg_effective.exists():
        _save_json(cfg_effective, cfg_effective_payload, dry_run=args.dry_run)
    if meta_path is not None and meta_payload is not None:
        _save_json(meta_path, meta_payload, dry_run=args.dry_run)

    print(f"[ok] merged labels: {raw_src[0]} + {raw_src[1]} -> {merged_label}")
    print(f"[ok] merged object: {merged_name}")
    print(f"[ok] category: {category}")
    print(f"[ok] source objects: {src_names}")
    print(f"[ok] output mask dir: {merged_dir}")
    print(f"[ok] updated labels json: {labels_json}")
    print(f"[ok] updated mask summary: {summary_json}")
    print(f"[ok] updated pipeline config: {cfg_main}")
    if meta_path is not None and meta_payload is not None:
        print(f"[ok] updated label category meta: {meta_path}")
    if args.dry_run:
        print("[dry-run] no files written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
