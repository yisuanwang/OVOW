#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import batch_scene_pipeline as bsp
from pipeline import _safe_name, build_object_mask_sequence, maybe_write_tracker_union_mask  # type: ignore
from pipeline_core_single_image import estimate_depth_intrinsic_from_image, prepare_session_from_image


@dataclass
class PipelineObject:
    name: str
    masks_dir: Path
    category: str = "static"
    is_occluded: bool = False
    seed: Optional[int] = None


@dataclass
class PipelineConfig:
    batch_config: Path
    image_path: Path
    objects: List[PipelineObject]
    output_root: Path = Path("temp_local")
    run_name: str = ""
    mask_glob: str = "frame_*.png"
    tracker_mask_mode: str = "static"


def _resolve_path(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()


def load_pipeline_config(path: Path) -> PipelineConfig:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    base = path.parent.resolve()
    batch_config = _resolve_path(base, data["batch_config"])
    image_raw = data.get("image_path") or data.get("video_path")
    if not image_raw:
        raise ValueError("Config must include image_path.")
    image_path = _resolve_path(base, image_raw)
    output_root = _resolve_path(base, data.get("output_root", "temp_local"))
    mask_glob = str(data.get("mask_glob", "frame_*.png"))
    tracker_mask_mode = str(data.get("tracker_mask_mode", "static")).strip().lower()
    run_name = str(data.get("run_name") or data.get("scene_name") or image_path.stem).strip()

    if tracker_mask_mode not in {"none", "static", "all"}:
        raise ValueError(f"tracker_mask_mode must be none/static/all, got {tracker_mask_mode}")

    objects: List[PipelineObject] = []
    for entry in data.get("objects", []):
        if not isinstance(entry, dict):
            continue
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
            )
        )
    if not objects:
        raise ValueError("Config must include objects.")

    return PipelineConfig(
        batch_config=batch_config,
        image_path=image_path,
        objects=objects,
        output_root=output_root,
        run_name=run_name,
        mask_glob=mask_glob,
        tracker_mask_mode=tracker_mask_mode,
    )


def run_pipeline(
    cfg: PipelineConfig,
    *,
    run_dir: Optional[Path] = None,
    continue_on_object_error: bool = True,
    object_error_report: Optional[Path] = None,
) -> Path:
    base_cfg = bsp.load_batch_config(cfg.batch_config)

    state = prepare_session_from_image(str(cfg.image_path), scene_name=cfg.run_name or cfg.image_path.stem)
    estimate_depth_intrinsic_from_image(
        state,
        base_cfg.tracker.grid_size,
        base_cfg.tracker.vo_points,
        base_cfg.tracker.processing_mode,
        tracker_cfg=base_cfg.tracker.__dict__,
    )

    source_session_dir = Path(state.temp_dir).resolve()
    if run_dir is not None:
        final_session_dir = run_dir.expanduser().resolve()
        if final_session_dir.exists():
            shutil.rmtree(final_session_dir)
        final_session_dir.parent.mkdir(parents=True, exist_ok=True)
    else:
        run_root = cfg.output_root / f"image_pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_root.mkdir(parents=True, exist_ok=True)
        final_session_dir = (run_root / _safe_name(cfg.run_name or cfg.image_path.stem)).resolve()
        if final_session_dir.exists():
            shutil.rmtree(final_session_dir)
        final_session_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source_session_dir), str(final_session_dir))
    state.temp_dir = str(final_session_dir)

    rgb_paths = bsp.list_ordered_frames(final_session_dir / "rgb", "jpg")
    num_frames = len(rgb_paths)
    object_mask_sequences: Dict[str, List[Path]] = {}
    failed_objects: List[Dict[str, Any]] = []
    object_status: Dict[str, Dict[str, str]] = {}

    def _archive_failed_object_dir(obj_name: str) -> str:
        src = final_session_dir / "objects" / obj_name
        if not src.exists():
            return ""
        dst_root = final_session_dir / "objects_failed"
        dst_root.mkdir(parents=True, exist_ok=True)
        dst = dst_root / obj_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        return str(dst.resolve())

    def _record_object_failure(obj: PipelineObject, stage: str, exc: Exception) -> None:
        err_msg = str(exc)
        archived_dir = _archive_failed_object_dir(obj.name)
        failed_objects.append(
            {
                "name": obj.name,
                "category": obj.category,
                "stage": stage,
                "error": err_msg,
                "traceback": traceback.format_exc(),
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
                obj.masks_dir,
                cfg.mask_glob,
                num_frames,
                max(1, int(base_cfg.tracker.sample_stride)),
            )
        except Exception as exc:  # noqa: BLE001
            if not continue_on_object_error:
                raise
            _record_object_failure(obj, "build_mask_sequence", exc)

    maybe_write_tracker_union_mask(
        final_session_dir,
        state.video_name,
        cfg.objects,
        object_mask_sequences,
        cfg.tracker_mask_mode,
    )

    rgb_paths, depth_paths, intrinsics = bsp.load_session_sequences(final_session_dir)
    static_results: List[bsp.ObjectResult] = []
    succeeded_names: List[str] = []

    for obj in cfg.objects:
        if object_status.get(obj.name, {}).get("status") == "failed":
            continue
        if obj.category not in {"static", "rigid"}:
            object_status[obj.name] = {
                "name": obj.name,
                "category": obj.category,
                "status": "skipped",
                "stage": "unsupported_category",
                "error": "single-image pipeline only supports static/rigid objects",
            }
            continue
        masks = object_mask_sequences.get(obj.name, [])
        if not masks:
            if continue_on_object_error:
                _record_object_failure(obj, "build_mask_sequence", FileNotFoundError("Mask sequence is empty."))
                continue
            raise FileNotFoundError(f"Mask sequence is empty for {obj.name}")
        try:
            scene_obj = bsp.SceneObject(
                name=obj.name,
                mask_path=masks[0],
                is_occluded=obj.is_occluded,
                seed=obj.seed,
            )
            result = bsp.process_object(
                scene_obj,
                masks,
                final_session_dir,
                final_session_dir,
                rgb_paths,
                depth_paths,
                intrinsics,
                base_cfg.generation,
                base_cfg.scale,
            )
            static_results.append(result)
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

    point_cloud = bsp.export_scene_point_cloud(final_session_dir, base_cfg.generation)
    combined_cloud = bsp.export_scene_objects_combined(
        final_session_dir,
        point_cloud,
        static_results,
        base_cfg.generation,
    )

    report_path = object_error_report.resolve() if object_error_report is not None else (final_session_dir / "object_errors_step6.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    failed_payload = {
        "image": str(cfg.image_path),
        "run_dir": str(final_session_dir),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "failed_objects": failed_objects,
        "failed_names": sorted({item["name"] for item in failed_objects}),
    }
    report_path.write_text(json.dumps(failed_payload, indent=2), encoding="utf-8")

    status_path = final_session_dir / "object_status_step6.json"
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
        "image": str(cfg.image_path),
        "run_dir": str(final_session_dir),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "objects": ordered_status,
        "succeeded_names": sorted(set(succeeded_names)),
        "failed_names": sorted({item["name"] for item in failed_objects}),
    }
    status_path.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")

    summary_path = final_session_dir / "summary.json"
    summary_payload = {
        "image": str(cfg.image_path),
        "run_dir": str(final_session_dir),
        "generated_at": datetime.utcnow().isoformat() + "Z",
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
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return final_session_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-image pipeline for static + rigid meshes.")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON")
    parser.add_argument("--run-dir", type=Path, default=None, help="Optional explicit run dir")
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
    run_dir = run_pipeline(
        cfg,
        run_dir=args.run_dir,
        continue_on_object_error=bool(args.continue_on_object_error),
        object_error_report=args.object_error_report,
    )
    print(f"Done. Output: {run_dir}")


if __name__ == "__main__":
    main()
