#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import traceback
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

import batch_scene_pipeline as bsp


@dataclass
class Motion324Config:
    enabled: bool = False
    script_path: Path = Path("@MOTION324_DIR@/scripts/4D_from_video.sh")
    backend: str = "hunyuan"
    split_only: bool = False


@dataclass
class PipelineObject:
    name: str
    masks_dir: Path
    category: str = "static"  # static | rigid | deform
    is_occluded: bool = False
    seed: Optional[int] = None
    anchor_frame: Optional[int] = None
    dynamic_backend: str = "motion324"
    run_dynamic: bool = False


@dataclass
class PipelineConfig:
    batch_config: Path
    video_path: Path
    objects: List[PipelineObject]
    output_root: Path = Path("temp_local")
    mask_glob: str = "frame_*.png"
    tracker_mask_mode: str = "none"  # none | static | all
    motion324: Motion324Config = field(default_factory=Motion324Config)


def _resolve_path(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()


def load_pipeline_config(path: Path) -> PipelineConfig:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    base = path.parent.resolve()
    batch_config = _resolve_path(base, data["batch_config"])
    video_path = _resolve_path(base, data["video_path"])
    output_root = _resolve_path(base, data.get("output_root", "temp_local"))
    mask_glob = str(data.get("mask_glob", "frame_*.png"))
    tracker_mask_mode = str(data.get("tracker_mask_mode", "none")).strip().lower()
    motion_cfg = Motion324Config(**data.get("motion324", {}))

    objects: List[PipelineObject] = []
    for entry in data.get("objects", []):
        name = entry.get("name") or entry.get("id")
        masks_dir = entry.get("masks_dir") or entry.get("masks")
        if not name or not masks_dir:
            raise ValueError("Each object needs name and masks_dir.")
        objects.append(
            PipelineObject(
                name=str(name),
                masks_dir=_resolve_path(base, str(masks_dir)),
                category=str(entry.get("category", "static")).strip().lower(),
                is_occluded=bool(entry.get("is_occluded", False)),
                seed=entry.get("seed"),
                anchor_frame=entry.get("anchor_frame"),
                dynamic_backend=str(entry.get("dynamic_backend", "motion324")).strip().lower(),
                run_dynamic=bool(entry.get("run_dynamic", False)),
            )
        )

    if tracker_mask_mode not in {"none", "static", "all"}:
        raise ValueError(f"tracker_mask_mode must be none/static/all, got {tracker_mask_mode}")
    if not objects:
        raise ValueError("Config must include objects.")

    return PipelineConfig(
        batch_config=batch_config,
        video_path=video_path,
        objects=objects,
        output_root=output_root,
        mask_glob=mask_glob,
        tracker_mask_mode=tracker_mask_mode,
        motion324=motion_cfg,
    )


def _parse_mask_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    if stem.startswith("frame_"):
        stem = stem[len("frame_") :]
    try:
        return int(stem)
    except Exception:
        return None


def _pick_nearest_frame(target: int, frames: Sequence[int]) -> int:
    import bisect

    pos = bisect.bisect_left(frames, target)
    cand: List[int] = []
    if pos < len(frames):
        cand.append(frames[pos])
    if pos > 0:
        cand.append(frames[pos - 1])
    return min(cand, key=lambda x: abs(x - target))


def _mask_shape_from_mapping(mapping: Dict[int, Path]) -> tuple[int, int]:
    for path in mapping.values():
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            return mask.shape[:2]
    raise FileNotFoundError("No readable mask image found.")


def _blank_mask_for_frame(masks_dir: Path, shape: tuple[int, int], frame_id: int) -> Path:
    blank_dir = masks_dir / "_generated_blank_masks"
    blank_dir.mkdir(parents=True, exist_ok=True)
    out_path = blank_dir / f"frame_{frame_id:06d}.png"
    if not out_path.exists():
        h, w = shape
        cv2.imwrite(str(out_path), np.zeros((h, w), dtype=np.uint8))
    return out_path


def _looks_like_sparse_manual_masks(frame_ids: Sequence[int], num_frames: int) -> bool:
    # Manual click segmentation stores only user-confirmed keyframe masks. In that
    # case, propagating the nearest mask to every sampled frame makes absent
    # objects appear before/after they are visible.
    return len(frame_ids) < max(3, num_frames // 2)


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
        raise FileNotFoundError(f"No masks found in {masks_dir} (glob={mask_glob})")
    frame_ids = sorted(mapping.keys())
    sparse_manual = _looks_like_sparse_manual_masks(frame_ids, num_frames)
    blank_shape = _mask_shape_from_mapping(mapping) if sparse_manual else None
    seq: List[Path] = []
    for i in range(num_frames):
        target = int(i * sample_stride)
        if sparse_manual:
            mask_path = mapping.get(target)
            if mask_path is None:
                if blank_shape is None:
                    raise FileNotFoundError("No readable mask image found.")
                mask_path = _blank_mask_for_frame(masks_dir, blank_shape, target)
        else:
            nearest = _pick_nearest_frame(target, frame_ids)
            mask_path = mapping[nearest]
        seq.append(mask_path.resolve())
    return seq


def maybe_write_tracker_union_mask(
    session_dir: Path,
    video_name: str,
    objects: Sequence[PipelineObject],
    object_mask_sequences: Dict[str, List[Path]],
    mode: str,
) -> Optional[Path]:
    if mode == "none":
        return None

    rgb0 = session_dir / "rgb" / "000000.jpg"
    frame = cv2.imread(str(rgb0))
    if frame is None:
        raise FileNotFoundError(f"Missing {rgb0}")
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


def _video_fps(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 1.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    return fps if fps > 0 else 1.0


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def write_masked_video(
    rgb_paths: Sequence[Path],
    mask_paths: Sequence[Path],
    out_path: Path,
    fps: float,
) -> None:
    if not rgb_paths:
        raise ValueError("rgb_paths is empty")
    first = cv2.imread(str(rgb_paths[0]))
    if first is None:
        raise FileNotFoundError(f"Missing {rgb_paths[0]}")
    h, w = first.shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    for rgb_path, mask_path in zip(rgb_paths, mask_paths):
        rgb = cv2.imread(str(rgb_path))
        if rgb is None:
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        masked = cv2.bitwise_and(rgb, rgb, mask=(mask > 0).astype(np.uint8) * 255)
        writer.write(masked)
    writer.release()


def run_motion324(masked_video: Path, cfg: Motion324Config) -> Optional[Path]:
    if not cfg.script_path.exists():
        raise FileNotFoundError(f"Motion324 script not found: {cfg.script_path}")
    cmd = ["bash", str(cfg.script_path), str(masked_video), "--backend", cfg.backend]
    if cfg.split_only:
        cmd.append("--split_only")
    subprocess.run(cmd, check=True)
    return masked_video.parent / f"{masked_video.stem}_processed" / "animation"


def run_pipeline(
    cfg: PipelineConfig,
    *,
    continue_on_object_error: bool = True,
    object_error_report: Optional[Path] = None,
) -> Path:
    base_cfg = bsp.load_batch_config(cfg.batch_config)

    state = bsp.prepare_session_from_video(str(cfg.video_path), base_cfg.tracker.sample_stride)

    run_root = cfg.output_root / f"video_pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_root.mkdir(parents=True, exist_ok=True)
    session_dir = Path(state.temp_dir).resolve()
    final_session_dir = (run_root / _safe_name(cfg.video_path.stem)).resolve()
    if final_session_dir.exists():
        shutil.rmtree(final_session_dir)
    final_session_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(session_dir), str(final_session_dir))
    session_dir = final_session_dir
    state.temp_dir = str(session_dir)

    rgb_paths = bsp.list_ordered_frames(session_dir / "rgb", "jpg")
    num_frames = len(rgb_paths)
    object_mask_sequences: Dict[str, List[Path]] = {}
    failed_objects: List[Dict[str, Any]] = []
    object_status: Dict[str, Dict[str, str]] = {}

    def _archive_failed_object_dir(obj_name: str) -> str:
        src = session_dir / "objects" / obj_name
        if not src.exists():
            return ""
        dst_root = session_dir / "objects_failed"
        dst_root.mkdir(parents=True, exist_ok=True)
        dst = dst_root / obj_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        return str(dst.resolve())

    def _record_object_failure(obj: PipelineObject, stage: str, exc: Exception) -> None:
        err_msg = str(exc)
        tb = traceback.format_exc()
        archived_dir = _archive_failed_object_dir(obj.name)
        failed_objects.append(
            {
                "name": obj.name,
                "category": obj.category,
                "stage": stage,
                "error": err_msg,
                "traceback": tb,
                "time": datetime.utcnow().isoformat() + "Z",
                "archived_dir": archived_dir or None,
            }
        )
        object_status[obj.name] = {
            "name": obj.name,
            "category": obj.category,
            "status": "failed",
            "stage": stage,
            "error": err_msg,
        }
        print(f"[Warn] Skip object {obj.name}: {err_msg}")

    for obj in cfg.objects:
        try:
            object_mask_sequences[obj.name] = build_object_mask_sequence(
                obj.masks_dir, cfg.mask_glob, num_frames, base_cfg.tracker.sample_stride
            )
        except Exception as exc:  # noqa: BLE001
            if not continue_on_object_error:
                raise
            _record_object_failure(obj, "build_mask_sequence", exc)

    maybe_write_tracker_union_mask(
        session_dir,
        state.video_name,
        cfg.objects,
        object_mask_sequences,
        cfg.tracker_mask_mode,
    )

    bsp.run_tracker_if_needed(state, base_cfg)
    rgb_paths, depth_paths, intrinsics = bsp.load_session_sequences(session_dir)

    static_results: List[bsp.ObjectResult] = []
    dynamic_results: List[Dict[str, Optional[str]]] = []
    succeeded_names: List[str] = []

    for obj in cfg.objects:
        if object_status.get(obj.name, {}).get("status") == "failed":
            continue
        masks = object_mask_sequences.get(obj.name, [])
        if not masks:
            if continue_on_object_error:
                _record_object_failure(obj, "build_mask_sequence", FileNotFoundError("Mask sequence is empty."))
                continue
            raise FileNotFoundError(f"Mask sequence is empty for {obj.name}")

        try:
            if obj.category in {"static", "rigid"}:
                obj_anchor = obj.anchor_frame
                scale_cfg = base_cfg.scale
                if obj_anchor is not None:
                    scale_cfg = replace(
                        base_cfg.scale,
                        anchor_frame=int(np.clip(int(obj_anchor), 0, max(0, len(rgb_paths) - 1))),
                        anchor_frame_mode="fixed",
                    )
                    mask_idx = int(np.clip(int(obj_anchor), 0, max(0, len(masks) - 1)))
                else:
                    mask_idx = 0
                scene_obj = bsp.SceneObject(
                    name=obj.name,
                    mask_path=masks[mask_idx],
                    is_occluded=obj.is_occluded,
                    seed=obj.seed,
                )
                result = bsp.process_object(
                    scene_obj,
                    masks,
                    session_dir,
                    session_dir,
                    rgb_paths,
                    depth_paths,
                    intrinsics,
                    base_cfg.generation,
                    scale_cfg,
                )
                static_results.append(result)
            elif obj.category == "deform":
                obj_dir = session_dir / "dynamic" / _safe_name(obj.name)
                obj_dir.mkdir(parents=True, exist_ok=True)
                fps = _video_fps(cfg.video_path)
                out_fps = max(1.0, fps / max(1, base_cfg.tracker.sample_stride))
                masked_video = obj_dir / f"{_safe_name(obj.name)}_masked.mp4"
                write_masked_video(rgb_paths, masks, masked_video, out_fps)
                motion_dir = None
                if obj.run_dynamic or cfg.motion324.enabled:
                    motion_cfg = cfg.motion324
                    if obj.run_dynamic and not motion_cfg.enabled:
                        motion_cfg = Motion324Config(
                            enabled=True,
                            script_path=motion_cfg.script_path,
                            backend=motion_cfg.backend,
                            split_only=motion_cfg.split_only,
                        )
                    motion_dir = run_motion324(masked_video, motion_cfg)
                dynamic_results.append(
                    {
                        "name": obj.name,
                        "category": obj.category,
                        "masked_video": str(masked_video),
                        "motion324_dir": str(motion_dir) if motion_dir else None,
                    }
                )
            else:
                raise ValueError(f"Unknown category: {obj.category}")
            object_status[obj.name] = {
                "name": obj.name,
                "category": obj.category,
                "status": "succeeded",
                "stage": "done",
                "error": "",
            }
            succeeded_names.append(obj.name)
        except Exception as exc:  # noqa: BLE001
            if not continue_on_object_error:
                raise
            _record_object_failure(obj, "process_object", exc)

    point_cloud = bsp.export_scene_point_cloud(session_dir, base_cfg.generation)
    combined_cloud = bsp.export_scene_objects_combined(
        session_dir, point_cloud, static_results, base_cfg.generation
    )

    report_path = object_error_report.resolve() if object_error_report is not None else session_dir / "object_errors_step6.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    failed_payload = {
        "video": str(cfg.video_path),
        "run_dir": str(session_dir),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "failed_objects": failed_objects,
        "failed_names": sorted({item["name"] for item in failed_objects}),
    }
    report_path.write_text(json.dumps(failed_payload, indent=2), encoding="utf-8")

    status_path = session_dir / "object_status_step6.json"
    ordered_status: List[Dict[str, str]] = []
    for obj in cfg.objects:
        if obj.name not in object_status:
            object_status[obj.name] = {
                "name": obj.name,
                "category": obj.category,
                "status": "skipped",
                "stage": "unknown",
                "error": "",
            }
        ordered_status.append(object_status[obj.name])
    status_payload = {
        "video": str(cfg.video_path),
        "run_dir": str(session_dir),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "objects": ordered_status,
        "succeeded_names": sorted(set(succeeded_names)),
        "failed_names": sorted({item["name"] for item in failed_objects}),
    }
    status_path.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")

    summary = {
        "video": str(cfg.video_path),
        "session_dir": str(session_dir),
        "scene_point_cloud": str(point_cloud) if point_cloud else None,
        "combined_cloud": str(combined_cloud) if combined_cloud else None,
        "object_error_report": str(report_path),
        "object_status_report": str(status_path),
        "failed_objects": failed_objects,
        "static_objects": [
            {
                "name": obj.name,
                "object_dir": str(obj.object_dir),
                "scaled_mesh": str(obj.scaled_mesh),
                "pose_json": str(obj.pose_json),
                "pose_video": str(obj.pose_video),
            }
            for obj in static_results
        ],
        "dynamic_objects": dynamic_results,
    }
    summary_path = run_root / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return run_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video pipeline for static + dynamic meshes.")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON")
    parser.add_argument(
        "--continue-on-object-error",
        type=int,
        choices=[0, 1],
        default=1,
        help="Continue processing remaining objects when one object fails (default: 1)",
    )
    parser.add_argument(
        "--object-error-report",
        type=Path,
        default=None,
        help="Optional output path for object-level error report JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_pipeline_config(args.config)
    run_root = run_pipeline(
        cfg,
        continue_on_object_error=bool(args.continue_on_object_error),
        object_error_report=args.object_error_report,
    )
    print(f"Done. Output: {run_root}")


if __name__ == "__main__":
    main()
