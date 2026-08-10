#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import batch_scene_pipeline as bsp


@dataclass
class ObjSpec:
    name: str
    masks_dir: Path
    category: str
    is_occluded: bool
    seed: Optional[int]
    ref_image: Optional[Path] = None


def _resolve_path(base: Path, raw: object) -> Path:
    p = Path(str(raw))
    return p if p.is_absolute() else (base / p).resolve()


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


def _build_object_mask_sequence(masks_dir: Path, mask_glob: str, num_frames: int, sample_stride: int) -> List[Path]:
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
    seq: List[Path] = []
    for i in range(num_frames):
        target = int(i * sample_stride)
        nearest = _pick_nearest_frame(target, frame_ids)
        seq.append(mapping[nearest].resolve())
    return seq


def _load_config(config_path: Path) -> tuple[Path, str, List[ObjSpec], dict]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent.resolve()
    batch_cfg = _resolve_path(base, payload["batch_config"])
    mask_glob = str(payload.get("mask_glob", "frame_*.png"))
    raw_objects = payload.get("objects", [])
    specs: List[ObjSpec] = []
    for entry in raw_objects:
        name = entry.get("name") or entry.get("id")
        masks_dir = entry.get("masks_dir") or entry.get("masks")
        if not name or not masks_dir:
            continue
        specs.append(
            ObjSpec(
                name=str(name),
                masks_dir=_resolve_path(base, masks_dir),
                category=str(entry.get("category", "static")).lower(),
                is_occluded=bool(entry.get("is_occluded", False)),
                seed=entry.get("seed"),
                ref_image=None,
            )
        )
    return batch_cfg, mask_glob, specs, payload


def _load_ref_map(ref_map_path: Path) -> Dict[str, Path]:
    payload = json.loads(ref_map_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"--ref-map must be a JSON object: {ref_map_path}")
    base = ref_map_path.parent.resolve()
    out: Dict[str, Path] = {}
    for raw_name, raw_cfg in payload.items():
        name = str(raw_name).strip()
        if not name:
            continue
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"--ref-map entry for '{name}' must be an object")
        ref_image_raw = str(raw_cfg.get("ref_image", "")).strip()
        if not ref_image_raw:
            raise ValueError(f"--ref-map entry for '{name}' is missing 'ref_image'")
        ref_image = _resolve_path(base, ref_image_raw)
        if not ref_image.exists():
            raise FileNotFoundError(f"ref_image not found for '{name}': {ref_image}")
        out[name] = ref_image.resolve()
    return out


def _pick_mesh_path(obj_dir: Path) -> Optional[Path]:
    candidates: List[Path] = []
    candidates.append(obj_dir / "mid_files" / "scaled_mesh.obj")
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for c in candidates:
        if c.exists():
            return c
    return None


def _pick_pose_json(obj_dir: Path) -> Optional[Path]:
    pose_dir = obj_dir / "pose_result"
    for c in [pose_dir / "poses.json", pose_dir / "poses_locked.json"]:
        if c.exists():
            return c
    return None


def _pick_pose_video(obj_dir: Path, fallback: Path) -> Path:
    pose_dir = obj_dir / "pose_result"
    for c in [pose_dir / "normal_video_converted.mp4", pose_dir / "normal_video.mp4"]:
        if c.exists():
            return c
    return fallback


def _collect_object_results(run_dir: Path, specs: List[ObjSpec]) -> List[bsp.ObjectResult]:
    results: List[bsp.ObjectResult] = []
    for spec in specs:
        if spec.category not in {"static", "rigid"}:
            continue
        obj_dir = run_dir / "objects" / spec.name
        if not obj_dir.exists():
            continue
        pose_json = _pick_pose_json(obj_dir)
        mesh_path = _pick_mesh_path(obj_dir)
        if pose_json is None or mesh_path is None:
            continue
        scaled_mesh = obj_dir / "mid_files" / "scaled_mesh.obj"
        if not scaled_mesh.exists():
            scaled_mesh = mesh_path
        pose_video = _pick_pose_video(obj_dir, pose_json)
        results.append(
            bsp.ObjectResult(
                name=spec.name,
                object_dir=obj_dir.resolve(),
                scaled_mesh=scaled_mesh.resolve(),
                high_mesh=mesh_path.resolve(),
                pose_json=pose_json.resolve(),
                pose_video=pose_video.resolve(),
            )
        )
    return results


def _load_failed_names(report_path: Path) -> Set[str]:
    if not report_path.exists():
        return set()
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    names = payload.get("failed_names", [])
    out = {str(x) for x in names if str(x)}
    if out:
        return out
    for item in payload.get("failed_objects", []):
        name = str(item.get("name", "")).strip()
        if name:
            out.add(name)
    return out


def _update_error_report(
    report_path: Path,
    run_dir: Path,
    success_names: Set[str],
    failed_entries: List[dict],
) -> None:
    payload: Dict[str, object]
    if report_path.exists():
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
    else:
        payload = {}

    existing = payload.get("failed_objects", [])
    if not isinstance(existing, list):
        existing = []
    kept = []
    for item in existing:
        name = str(item.get("name", "")).strip()
        if name and name not in success_names:
            kept.append(item)
    merged = {str(item.get("name", "")).strip(): item for item in kept if str(item.get("name", "")).strip()}
    for item in failed_entries:
        merged[str(item["name"])] = item

    failed_objects = list(merged.values())
    failed_names = sorted({str(item["name"]) for item in failed_objects})
    payload.update(
        {
            "run_dir": str(run_dir),
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "failed_objects": failed_objects,
            "failed_names": failed_names,
        }
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _update_effective_config(config_payload: dict, output_path: Path, failed_names: Set[str]) -> None:
    objects = config_payload.get("objects", [])
    if not isinstance(objects, list):
        objects = []
    filtered = []
    dropped = []
    for obj in objects:
        name = str(obj.get("name") or obj.get("id") or "").strip()
        if name and name in failed_names:
            dropped.append(name)
            continue
        filtered.append(obj)
    config_payload = dict(config_payload)
    config_payload["objects"] = filtered
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if dropped:
        print(f"[rerun] effective config dropped failed objects: {', '.join(sorted(set(dropped)))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerun failed Step-6 objects and refresh scene point clouds.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing run dir, e.g. .../video_pipeline_xxx/v15")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON (full config)")
    parser.add_argument(
        "--error-report",
        type=Path,
        default=None,
        help="object error report JSON (default: <run-dir>/object_errors_step6.json)",
    )
    parser.add_argument(
        "--objects",
        type=str,
        default="",
        help="Comma-separated object names to rerun (overrides --only-failed)",
    )
    parser.add_argument(
        "--only-failed",
        type=int,
        choices=[0, 1],
        default=1,
        help="When --objects is empty, rerun only failed objects from report (default: 1)",
    )
    parser.add_argument(
        "--output-effective-config",
        type=Path,
        default=None,
        help="Optional output path for updated effective pipeline config",
    )
    parser.add_argument(
        "--anchor-frame",
        type=int,
        default=-1,
        help="Override scale anchor frame for rerun object generation (-1 keeps batch config).",
    )
    parser.add_argument(
        "--ref-map",
        type=Path,
        default=None,
        help="Optional JSON map: object_name -> {'ref_image': '/path/to/image'} for external mesh generation input.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    report_path = args.error_report.resolve() if args.error_report else (run_dir / "object_errors_step6.json")
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if int(args.anchor_frame) < -1:
        raise ValueError(f"--anchor-frame must be >= -1, got {args.anchor_frame}")
    ref_map_path = args.ref_map.resolve() if args.ref_map else None
    if ref_map_path is not None and not ref_map_path.exists():
        raise FileNotFoundError(ref_map_path)

    batch_cfg_path, mask_glob, specs, config_payload = _load_config(config_path)
    ref_image_map: Dict[str, Path] = _load_ref_map(ref_map_path) if ref_map_path is not None else {}
    base_cfg = bsp.load_batch_config(batch_cfg_path)
    if int(args.anchor_frame) >= 0:
        base_cfg.scale.anchor_frame = int(args.anchor_frame)
        print(f"[rerun] anchor frame override: {base_cfg.scale.anchor_frame}")
    rgb_paths, depth_paths, intrinsics = bsp.load_session_sequences(run_dir)
    num_frames = len(rgb_paths)
    sample_stride = max(1, int(base_cfg.tracker.sample_stride))

    object_map = {spec.name: spec for spec in specs}
    for name, ref_image in ref_image_map.items():
        spec = object_map.get(name)
        if spec is None:
            print(f"[rerun] Warning: ref-map object not found in config, skip: {name}")
            continue
        spec.ref_image = ref_image

    explicit = {x.strip() for x in args.objects.split(",") if x.strip()}
    if explicit:
        target_names = sorted(name for name in explicit if name in object_map)
    elif args.only_failed == 1:
        failed_names = _load_failed_names(report_path)
        target_names = sorted(name for name in failed_names if name in object_map)
    else:
        target_names = sorted(object_map.keys())

    if not target_names:
        print("[rerun] No objects selected. Nothing to do.")
        return

    success_names: Set[str] = set()
    failed_entries: List[dict] = []
    generation_sources: Dict[str, dict] = {}
    for name in target_names:
        spec = object_map[name]
        if spec.category not in {"static", "rigid"}:
            print(f"[rerun] Skip {name}: category={spec.category}")
            continue
        source = "external_image" if spec.ref_image is not None else "anchor_frame"
        source_ref = str(spec.ref_image) if spec.ref_image is not None else None
        generation_sources[name] = {
            "source": source,
            "generation_image_path": source_ref,
        }
        print(f"[rerun] Reprocessing {name} (source={source})")
        obj_dir = run_dir / "objects" / name
        archived_dir = run_dir / "objects_failed" / name
        if obj_dir.exists():
            shutil.rmtree(obj_dir, ignore_errors=True)
        if archived_dir.exists():
            shutil.rmtree(archived_dir, ignore_errors=True)
        try:
            masks = _build_object_mask_sequence(spec.masks_dir, mask_glob, num_frames, sample_stride)
            scene_obj = bsp.SceneObject(
                name=spec.name,
                mask_path=masks[0],
                is_occluded=spec.is_occluded,
                seed=spec.seed,
            )
            bsp.process_object(
                scene_obj,
                masks,
                run_dir,
                run_dir,
                rgb_paths,
                depth_paths,
                intrinsics,
                base_cfg.generation,
                base_cfg.scale,
                generation_image_path=spec.ref_image,
            )
            success_names.add(name)
            print(f"[rerun] OK {name}")
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            failed_entries.append(
                {
                    "name": name,
                    "category": spec.category,
                    "stage": "rerun_process_object",
                    "error": err_msg,
                    "traceback": traceback.format_exc(),
                    "time": datetime.utcnow().isoformat() + "Z",
                    "generation_source": source,
                    "generation_image_path": source_ref,
                }
            )
            print(f"[rerun] FAIL {name}: {err_msg}")

    point_cloud = bsp.export_scene_point_cloud(run_dir, base_cfg.generation)
    object_results = _collect_object_results(run_dir, specs)
    combined_cloud = bsp.export_scene_objects_combined(run_dir, point_cloud, object_results, base_cfg.generation)

    _update_error_report(report_path, run_dir, success_names, failed_entries)
    latest_failed_names = _load_failed_names(report_path)
    if args.output_effective_config is not None:
        _update_effective_config(config_payload, args.output_effective_config.resolve(), latest_failed_names)

    rerun_summary = {
        "run_dir": str(run_dir),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "anchor_frame": int(base_cfg.scale.anchor_frame),
        "anchor_frame_override": int(args.anchor_frame) if int(args.anchor_frame) >= 0 else None,
        "selected": target_names,
        "succeeded": sorted(success_names),
        "failed": [entry["name"] for entry in failed_entries],
        "scene_point_cloud": str(point_cloud) if point_cloud else None,
        "combined_cloud": str(combined_cloud) if combined_cloud else None,
        "error_report": str(report_path),
        "ref_map": str(ref_map_path) if ref_map_path is not None else None,
        "generation_inputs": generation_sources,
    }
    summary_path = run_dir / "step6_rerun_summary.json"
    summary_path.write_text(json.dumps(rerun_summary, indent=2), encoding="utf-8")
    print(f"[rerun] Scene point cloud: {point_cloud}")
    print(f"[rerun] Combined cloud: {combined_cloud}")
    print(f"[rerun] Error report: {report_path}")
    print(f"[rerun] Summary: {summary_path}")

    if failed_entries:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
