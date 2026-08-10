#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

bsp = None


def _get_bsp():
    global bsp
    if bsp is None:
        import batch_scene_pipeline as bsp_mod

        bsp = bsp_mod
    return bsp


@dataclass
class ObjSpec:
    name: str
    masks_dir: Path
    category: str
    is_occluded: bool
    seed: Optional[int]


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


def _build_object_mask_sequence(
    masks_dir: Path,
    mask_glob: str,
    num_frames: int,
    sample_stride: int,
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
    seq: List[Path] = []
    for i in range(num_frames):
        target = int(i * sample_stride)
        nearest = _pick_nearest_frame(target, frame_ids)
        seq.append(mapping[nearest].resolve())
    return seq


def _load_config(config_path: Path) -> tuple[Path, str, Dict[str, ObjSpec], dict]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent.resolve()
    batch_cfg = _resolve_path(base, payload["batch_config"])
    mask_glob = str(payload.get("mask_glob", "frame_*.png"))
    raw_objects = payload.get("objects", [])
    specs: Dict[str, ObjSpec] = {}
    for entry in raw_objects:
        name = entry.get("name") or entry.get("id")
        masks_dir = entry.get("masks_dir") or entry.get("masks")
        if not name or not masks_dir:
            continue
        spec = ObjSpec(
            name=str(name),
            masks_dir=_resolve_path(base, masks_dir),
            category=str(entry.get("category", "static")).lower(),
            is_occluded=bool(entry.get("is_occluded", False)),
            seed=entry.get("seed"),
        )
        specs[spec.name] = spec
    return batch_cfg, mask_glob, specs, payload


def _infer_group_prefix(source_name: str) -> str:
    if "_" in source_name:
        prefix, suffix = source_name.rsplit("_", 1)
        if suffix.isdigit():
            return prefix + "_"
    return source_name


def _pick_scaled_mesh(obj_dir: Path) -> Optional[Path]:
    candidates = [
        obj_dir / "mid_files" / "scaled_mesh.obj",
        obj_dir / "model" / "model.obj",
    ]
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    for p in candidates:
        if p.exists():
            return p.resolve()
    return None


def _pick_high_mesh(obj_dir: Path, scaled_mesh: Path) -> Path:
    candidates = list(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for p in candidates:
        if p.exists():
            return p.resolve()
    return scaled_mesh.resolve()


def _pick_pose_json(obj_dir: Path) -> Optional[Path]:
    pose_dir = obj_dir / "pose_result"
    for p in [pose_dir / "poses.json", pose_dir / "poses_locked.json"]:
        if p.exists():
            return p.resolve()
    return None


def _has_source_ready(obj_dir: Path) -> bool:
    scaled = _pick_scaled_mesh(obj_dir)
    if scaled is None:
        return False
    pose = _pick_pose_json(obj_dir)
    return pose is not None


def _run_rerun_source(run_dir: Path, config_path: Path, source_object: str) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "tools" / "rerun_step6_objects.py"),
        "--run-dir",
        str(run_dir),
        "--config",
        str(config_path),
        "--objects",
        source_object,
        "--only-failed",
        "0",
    ]
    print("[reuse-mesh] Source not ready, run:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _prepare_target_dir(source_dir: Path, target_dir: Path, overwrite: bool) -> None:
    if target_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Target object dir exists: {target_dir}")
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Copy geometry assets only; masks/poses will be rewritten for each target.
    _copy_if_exists(source_dir / "model", target_dir / "model")
    _copy_if_exists(source_dir / "mid_files", target_dir / "mid_files")
    _copy_if_exists(source_dir / "anchor_file", target_dir / "anchor_file")
    _copy_if_exists(source_dir / "final_mask.png", target_dir / "final_mask.png")

    (target_dir / "masks").mkdir(parents=True, exist_ok=True)
    (target_dir / "pose_result").mkdir(parents=True, exist_ok=True)
    (target_dir / "pose_debug").mkdir(parents=True, exist_ok=True)


def _write_target_masks(
    mask_sequence: Sequence[Path],
    rgb_paths: Sequence[Path],
    out_dir: Path,
) -> List[Path]:
    ref = cv2.imread(str(rgb_paths[0]))
    if ref is None:
        raise FileNotFoundError(f"Missing RGB frame: {rgb_paths[0]}")
    h, w = ref.shape[:2]
    out_dir.mkdir(parents=True, exist_ok=True)

    out_paths: List[Path] = []
    for idx, src in enumerate(mask_sequence):
        mask = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing mask frame: {src}")
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        binary = np.zeros((h, w), dtype=np.uint8)
        binary[mask > 0] = 255
        out_path = out_dir / f"{idx:06d}.png"
        cv2.imwrite(str(out_path), binary)
        out_paths.append(out_path)
    return out_paths


def _run_pose_only(
    target_dir: Path,
    scaled_mesh: Path,
    high_mesh: Path,
    mask_paths: Sequence[Path],
    rgb_paths: Sequence[Path],
    depth_paths: Sequence[Path],
    intrinsics: Sequence[List[float]],
    run_dir: Path,
    mask_inputs: bool,
    render_video: bool,
) -> None:
    bsp_mod = _get_bsp()
    pose_dir = target_dir / "pose_result"
    debug_dir = target_dir / "pose_debug"
    pose_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    npz_path = run_dir / "results" / "result.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing session result: {npz_path}")

    intr_list = [intrinsics[i] for i in range(len(rgb_paths))]
    mask_list = [str(mask_paths[i]) for i in range(len(mask_paths))]
    poses = bsp_mod.estimate_poses(
        str(npz_path),
        [str(p) for p in rgb_paths],
        [str(p) for p in depth_paths],
        mask_list,
        intr_list,
        str(scaled_mesh),
        str(debug_dir),
        debug=0,
        est_refine_iter=5,
        mask_inputs=bool(mask_inputs),
    )

    pose_json = pose_dir / "poses.json"
    pose_json.write_text(
        json.dumps({str(i): poses[i].tolist() for i in range(len(poses))}, indent=2),
        encoding="utf-8",
    )

    if not render_video:
        return

    normal_video_path = pose_dir / "normal_video.mp4"
    bsp_mod.render_high_model_to_normal_video(
        poses,
        [str(p) for p in rgb_paths],
        intr_list,
        str(high_mesh),
        str(normal_video_path),
        fps=bsp_mod.VIDEO_FPS,
        device="cuda",
    )
    converted = pose_dir / "normal_video_converted.mp4"
    bsp_mod.convert_video_to_mp4(str(normal_video_path), str(converted))
    normal_video_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reuse one source object's mesh for repeated duplicate objects (e.g. chair_06 -> all chair_*)."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing step-6 run dir.")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON used by step-6.")
    parser.add_argument("--source-object", type=str, required=True, help="Source object name, e.g. chair_06.")
    parser.add_argument(
        "--targets",
        type=str,
        default="",
        help="Comma-separated target object names; empty means auto-select by prefix.",
    )
    parser.add_argument(
        "--target-prefix",
        type=str,
        default="",
        help="Auto-select targets by prefix (default: infer from source, e.g. chair_).",
    )
    parser.add_argument(
        "--auto-rerun-source",
        type=int,
        choices=[0, 1],
        default=1,
        help="If source mesh/pose is missing, run rerun_step6_objects.py for source first (default: 1).",
    )
    parser.add_argument(
        "--overwrite",
        type=int,
        choices=[0, 1],
        default=1,
        help="Overwrite existing target object dirs before pose-only rerun (default: 1).",
    )
    parser.add_argument(
        "--render-video",
        type=int,
        choices=[0, 1],
        default=1,
        help="Render pose_result/normal_video_converted.mp4 for each target (default: 1).",
    )
    parser.add_argument(
        "--continue-on-error",
        type=int,
        choices=[0, 1],
        default=1,
        help="Continue processing next target if one target fails (default: 1).",
    )
    parser.add_argument(
        "--dry-run",
        type=int,
        choices=[0, 1],
        default=0,
        help="Only print actions, do not write files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    source_object = str(args.source_object).strip()
    if not source_object:
        raise ValueError("--source-object cannot be empty")
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    batch_cfg_path, mask_glob, specs, _ = _load_config(config_path)
    if source_object not in specs:
        raise KeyError(f"source object not found in config: {source_object}")

    if args.targets.strip():
        targets = sorted({x.strip() for x in args.targets.split(",") if x.strip()})
    else:
        prefix = args.target_prefix.strip() or _infer_group_prefix(source_object)
        targets = sorted([name for name in specs if name.startswith(prefix)])
    targets = [name for name in targets if name != source_object]
    if not targets:
        print("[reuse-mesh] No target objects selected.")
        return

    source_dir = run_dir / "objects" / source_object
    source_ready = _has_source_ready(source_dir)
    if not source_ready:
        if int(args.auto_rerun_source) != 1:
            raise RuntimeError(
                f"source object is not ready (missing mesh or pose): {source_dir}. "
                "Enable --auto-rerun-source 1 or generate source first."
            )
        if int(args.dry_run) == 1:
            print(f"[dry-run] Would generate source object first: {source_object}")
            print("[dry-run] Source is currently missing mesh/pose; dry-run skips hard checks.")
        else:
            _run_rerun_source(run_dir, config_path, source_object)
            source_ready = _has_source_ready(source_dir)

    scaled_mesh = _pick_scaled_mesh(source_dir)
    if scaled_mesh is None:
        if int(args.dry_run) == 1:
            scaled_mesh = source_dir / "mid_files" / "scaled_mesh.obj"
        else:
            raise FileNotFoundError(f"source scaled mesh not found: {source_dir}")
    high_mesh = _pick_high_mesh(source_dir, scaled_mesh)

    if int(args.dry_run) == 1:
        print(f"[dry-run] source_ready={source_ready}")
        print(f"[dry-run] source_mesh={scaled_mesh}")
        for name in targets:
            spec = specs.get(name)
            if spec is None:
                continue
            print(f"[dry-run] target={name} masks_dir={spec.masks_dir}")
        summary = {
            "time": datetime.utcnow().isoformat() + "Z",
            "run_dir": str(run_dir),
            "config": str(config_path),
            "source_object": source_object,
            "source_scaled_mesh": str(scaled_mesh),
            "source_high_mesh": str(high_mesh),
            "targets": targets,
            "success": targets,
            "failed": [],
            "dry_run": True,
        }
        summary_path = run_dir / f"mesh_reuse_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[reuse-mesh] Dry-run summary: {summary_path}")
        return

    bsp_mod = _get_bsp()
    base_cfg = bsp_mod.load_batch_config(batch_cfg_path)
    rgb_paths, depth_paths, intrinsics = bsp_mod.load_session_sequences(run_dir)
    sample_stride = max(1, int(base_cfg.tracker.sample_stride))
    num_frames = len(rgb_paths)
    mask_inputs = (
        base_cfg.scale.pose_mask_inputs
        if base_cfg.scale.pose_mask_inputs is not None
        else (base_cfg.scale.mode != "legacy")
    )

    summary: Dict[str, object] = {
        "time": datetime.utcnow().isoformat() + "Z",
        "run_dir": str(run_dir),
        "config": str(config_path),
        "source_object": source_object,
        "source_scaled_mesh": str(scaled_mesh),
        "source_high_mesh": str(high_mesh),
        "targets": targets,
        "success": [],
        "failed": [],
        "dry_run": bool(args.dry_run),
    }

    for name in targets:
        spec = specs.get(name)
        if spec is None:
            summary["failed"].append({"name": name, "error": "missing_in_config"})
            continue
        if spec.category not in {"static", "rigid"}:
            msg = f"skip category={spec.category}"
            print(f"[reuse-mesh] {name}: {msg}")
            summary["failed"].append({"name": name, "error": msg})
            continue

        print(f"[reuse-mesh] Processing {name} with mesh from {source_object}")
        try:
            mask_sequence = _build_object_mask_sequence(
                spec.masks_dir, mask_glob, num_frames, sample_stride
            )
            target_dir = run_dir / "objects" / name

            if int(args.dry_run) == 1:
                print(f"[dry-run] target_dir={target_dir}")
                print(f"[dry-run] masks={spec.masks_dir} frames={len(mask_sequence)}")
                summary["success"].append(name)
                continue

            _prepare_target_dir(source_dir, target_dir, overwrite=bool(args.overwrite))
            written_masks = _write_target_masks(mask_sequence, rgb_paths, target_dir / "masks")
            _run_pose_only(
                target_dir=target_dir,
                scaled_mesh=(target_dir / "mid_files" / "scaled_mesh.obj")
                if (target_dir / "mid_files" / "scaled_mesh.obj").exists()
                else scaled_mesh,
                high_mesh=_pick_high_mesh(target_dir, scaled_mesh),
                mask_paths=written_masks,
                rgb_paths=rgb_paths,
                depth_paths=depth_paths,
                intrinsics=intrinsics,
                run_dir=run_dir,
                mask_inputs=bool(mask_inputs),
                render_video=bool(args.render_video),
            )
            summary["success"].append(name)
            print(f"[reuse-mesh] OK {name}")
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            print(f"[reuse-mesh] FAIL {name}: {err_msg}")
            summary["failed"].append(
                {"name": name, "error": err_msg, "traceback": traceback.format_exc()}
            )
            if int(args.continue_on_error) != 1:
                break

    summary_path = run_dir / f"mesh_reuse_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[reuse-mesh] Summary: {summary_path}")
    print(
        f"[reuse-mesh] Done. success={len(summary['success'])}, failed={len(summary['failed'])}"
    )


if __name__ == "__main__":
    main()
