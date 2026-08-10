#!@SAM3_PY@
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
ONEPOSE_ROOT = THIS_DIR.parent
PROJECT_ROOT = ONEPOSE_ROOT.parent
SINGLE_IMAGE_MASKS_SCRIPT = PROJECT_ROOT / "Grounded_SAM2" / "qwen" / "qwen_sam3_single_image_masks.py"
RERUN_STEP6_SCRIPT = ONEPOSE_ROOT / "tools" / "rerun_step6_objects.py"
DEFAULT_BATCH_CONFIG = ONEPOSE_ROOT / "config" / "batch_config_example_legacy.json"
DEFAULT_SAM3_CKPT = PROJECT_ROOT / "sam3" / "checkpoints" / "sam3" / "sam3.pt"
DEFAULT_OPG_PY = Path("@OPG_PY@")


def load_single_image_masks_module():
    spec = importlib.util.spec_from_file_location("qwen_sam3_single_image_masks", SINGLE_IMAGE_MASKS_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module: {SINGLE_IMAGE_MASKS_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = load_single_image_masks_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incrementally add single-image SAM3 masks for new labels and sync scene/config metadata."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing image-pipeline run dir")
    parser.add_argument("--labels", type=str, required=True, help="Comma-separated labels to add or retry")
    parser.add_argument(
        "--default-category",
        type=str,
        choices=("static", "rigid"),
        default="static",
        help="Category assigned to newly added labels",
    )
    parser.add_argument("--min-obj-area", type=int, default=200, help="Minimum accepted mask area")
    parser.add_argument(
        "--max-instances-per-label",
        type=int,
        default=20,
        help="Maximum kept instances for each new label",
    )
    parser.add_argument(
        "--sam3-confidence-threshold",
        type=float,
        default=0.35,
        help="SAM3 confidence threshold",
    )
    parser.add_argument(
        "--sam3-ckpt",
        type=Path,
        default=DEFAULT_SAM3_CKPT,
        help="SAM3 checkpoint path",
    )
    parser.add_argument(
        "--batch-config",
        type=Path,
        default=None,
        help="Optional batch config override; defaults to existing pipeline_config.json value",
    )
    parser.add_argument(
        "--rerun-step6",
        type=int,
        choices=[0, 1],
        default=0,
        help="1: immediately rerun newly added objects; if none were added, rerun existing objects matching the requested labels",
    )
    parser.add_argument(
        "--anchor-frame",
        type=int,
        default=-1,
        help="Optional anchor-frame override when --rerun-step6=1",
    )
    parser.add_argument(
        "--opg-python",
        type=Path,
        default=DEFAULT_OPG_PY,
        help="Python executable used for rerun_step6_objects.py",
    )
    parser.add_argument(
        "--backup",
        type=int,
        choices=[0, 1],
        default=1,
        help="1: create timestamped backups for modified JSON files before writing",
    )
    parser.add_argument("--dry-run", action="store_true", help="Analyze and print actions without writing files")
    return parser.parse_args()


def normalize_labels(raw: str) -> List[str]:
    labels = []
    seen = set()
    for piece in str(raw or "").split(","):
        name = M._simple_normalize(piece)
        if not name or name in seen:
            continue
        seen.add(name)
        labels.append(name)
    return labels


def ordered_union(*sequences: Sequence[str]) -> List[str]:
    out = []
    seen = set()
    for seq in sequences:
        for item in seq:
            name = M._simple_normalize(item)
            if not name or name in seen:
                continue
            seen.add(name)
            out.append(name)
    return out


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def resolve_image_path(scene_dir: Path, labels_json_path: Path) -> Path:
    try:
        return M._find_single_image(scene_dir)
    except RuntimeError:
        pass

    labels_payload = load_json(labels_json_path) if labels_json_path.exists() else {}
    for key in ("image", "video"):
        raw = str(labels_payload.get(key, "")).strip()
        if not raw:
            continue
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = (scene_dir / candidate).resolve()
        if candidate.is_file():
            return candidate

    raise RuntimeError(
        f"Cannot resolve scene image from {scene_dir}. "
        f"Tried scene.json / in-dir image discovery / labels json: {labels_json_path}"
    )


def save_json(path: Path, payload: Dict[str, Any], dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def backup_file(path: Path, dry_run: bool) -> None:
    if dry_run or not path.exists():
        return
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.name}.bak_{ts}")
    shutil.copy2(path, backup)


def resolve_context(run_dir: Path) -> Dict[str, Path | str]:
    run_dir = run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    scene_name = run_dir.name
    scene_dir = run_dir.parent.parent
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"scene dir not found from run dir: {scene_dir}")

    out_root = scene_dir
    labels_json = out_root / "metadata" / f"{scene_name}_labels.json"
    summary_json = out_root / "metadata" / f"{scene_name}_mask_summary.json"
    state_json = out_root / "metadata" / f"{scene_name}_image_step_state.json"
    cfg_main = out_root / "recon_ready" / scene_name / "pipeline_config.json"
    cfg_effective = out_root / "recon_ready" / scene_name / "pipeline_config_effective.json"
    scene_json = scene_dir / "scene.json"

    return {
        "run_dir": run_dir,
        "scene_dir": scene_dir,
        "scene_name": scene_name,
        "out_root": out_root,
        "labels_json": labels_json,
        "summary_json": summary_json,
        "state_json": state_json,
        "cfg_main": cfg_main,
        "cfg_effective": cfg_effective,
        "scene_json": scene_json,
    }


def infer_batch_config(cfg_main_path: Path, override: Path | None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    if cfg_main_path.exists():
        payload = load_json(cfg_main_path)
        raw = str(payload.get("batch_config", "")).strip()
        if raw:
            return Path(raw).expanduser().resolve()
    return DEFAULT_BATCH_CONFIG.resolve()


def load_existing_masks(scene_dir: Path, summary_objects: Sequence[Dict[str, Any]]) -> List[np.ndarray]:
    masks: List[np.ndarray] = []
    for obj in summary_objects:
        raw = str(obj.get("mask", "")).strip()
        if not raw:
            continue
        mask_path = (scene_dir / raw).resolve()
        if not mask_path.exists():
            continue
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        if mask.any():
            masks.append(mask)
    return masks


def next_instance_index(label: str, existing_names: Sequence[str]) -> int:
    label_id = M._safe_id(label)
    pattern = re.compile(rf"^{re.escape(label_id)}_(\d+)$")
    max_idx = 0
    for name in existing_names:
        match = pattern.match(str(name))
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def merge_dropped_objects(existing: Sequence[Dict[str, Any]], updates: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    for item in existing:
        label = M._simple_normalize(item.get("label", ""))
        if not label:
            continue
        merged[label] = dict(item)
    for label, item in updates.items():
        if item is None:
            merged.pop(label, None)
        else:
            merged[label] = dict(item)
    return list(merged.values())


def update_state_file(state_path: Path, updates: Dict[str, Any], dry_run: bool) -> None:
    payload = load_json(state_path) if state_path.exists() else {}
    for key, value in updates.items():
        payload[key] = value
    save_json(state_path, payload, dry_run=dry_run)


def collect_object_names_for_labels(objects: Sequence[Dict[str, Any]], labels: Sequence[str]) -> List[str]:
    wanted = {M._simple_normalize(label) for label in labels if M._simple_normalize(label)}
    names: List[str] = []
    seen = set()
    for obj in objects:
        label = M._simple_normalize(obj.get("label", ""))
        name = str(obj.get("name", "")).strip()
        if not name or label not in wanted or name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def main() -> None:
    args = parse_args()
    labels = normalize_labels(args.labels)
    if not labels:
        raise SystemExit("ERROR: at least one valid label is required.")
    if int(args.min_obj_area) <= 0:
        raise SystemExit(f"ERROR: --min-obj-area must be > 0 (got {args.min_obj_area})")
    if int(args.max_instances_per_label) <= 0:
        raise SystemExit(f"ERROR: --max-instances-per-label must be > 0 (got {args.max_instances_per_label})")
    if int(args.anchor_frame) < -1:
        raise SystemExit(f"ERROR: --anchor-frame must be >= -1 (got {args.anchor_frame})")

    ctx = resolve_context(args.run_dir)
    run_dir = ctx["run_dir"]
    scene_dir = ctx["scene_dir"]
    scene_name = str(ctx["scene_name"])
    out_root = ctx["out_root"]
    labels_json_path = ctx["labels_json"]
    summary_json_path = ctx["summary_json"]
    state_json_path = ctx["state_json"]
    cfg_main_path = ctx["cfg_main"]
    cfg_effective_path = ctx["cfg_effective"]
    scene_json_path = ctx["scene_json"]

    batch_config = infer_batch_config(cfg_main_path, args.batch_config)
    if not batch_config.exists():
        raise FileNotFoundError(f"batch config not found: {batch_config}")
    sam3_ckpt = args.sam3_ckpt.expanduser().resolve()
    if not sam3_ckpt.exists():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {sam3_ckpt}")

    image_path = resolve_image_path(scene_dir, labels_json_path)
    width, height = M._image_info(image_path)

    labels_payload = load_json(labels_json_path) if labels_json_path.exists() else {}
    existing_labels = [M._simple_normalize(x) for x in labels_payload.get("labels", []) if M._simple_normalize(x)]

    summary_payload = load_json(summary_json_path) if summary_json_path.exists() else {}
    existing_summary_objects = list(summary_payload.get("objects", [])) if isinstance(summary_payload.get("objects", []), list) else []
    existing_dropped = list(summary_payload.get("dropped_objects", [])) if isinstance(summary_payload.get("dropped_objects", []), list) else []

    scene_payload = load_json(scene_json_path) if scene_json_path.exists() else {}
    existing_scene_objects = list(scene_payload.get("objects", [])) if isinstance(scene_payload.get("objects", []), list) else []

    cfg_main_payload = load_json(cfg_main_path) if cfg_main_path.exists() else {}
    existing_cfg_objects = list(cfg_main_payload.get("objects", [])) if isinstance(cfg_main_payload.get("objects", []), list) else []

    all_labels = ordered_union(existing_labels, labels)
    label_to_candidates, mask_width, mask_height = M._collect_sam3_candidates(
        image_path=image_path,
        labels=labels,
        ckpt_path=str(sam3_ckpt),
        confidence_threshold=float(args.sam3_confidence_threshold),
    )

    existing_names = [str(obj.get("name", "")).strip() for obj in existing_summary_objects if str(obj.get("name", "")).strip()]
    existing_mask_arrays = load_existing_masks(scene_dir, existing_summary_objects)
    merged_masks = list(existing_mask_arrays)
    new_scene_objects: List[Dict[str, Any]] = []
    new_summary_objects: List[Dict[str, Any]] = []
    new_cfg_objects: List[Dict[str, Any]] = []
    dropped_updates: Dict[str, Dict[str, Any] | None] = {}
    created_names: List[str] = []

    for label in labels:
        selected = M._select_instances_for_label(
            candidates=label_to_candidates.get(label, []),
            min_obj_area=int(args.min_obj_area),
            max_instances_per_label=int(args.max_instances_per_label),
        )
        accepted = []
        for candidate in selected:
            mask = np.asarray(candidate["mask"]).astype(bool)
            if M._is_duplicate_mask(mask, merged_masks):
                continue
            merged_masks.append(mask)
            accepted.append(candidate)

        if not accepted:
            dropped_updates[label] = {"label": label, "reason": "no_valid_mask"}
            continue

        dropped_updates[label] = None
        next_idx = next_instance_index(label, existing_names + created_names)
        for candidate in accepted:
            obj_name = f"{M._safe_id(label)}_{next_idx:02d}"
            next_idx += 1
            created_names.append(obj_name)

            mask_rel = Path("masks") / obj_name / "frame_000000.png"
            mask_path = (scene_dir / mask_rel).resolve()
            area = int(candidate.get("area", 0))
            if not args.dry_run:
                area = M._save_mask(np.asarray(candidate["mask"]).astype(bool), mask_path)

            new_scene_objects.append(
                {
                    "id": obj_name,
                    "name": obj_name,
                    "label": label,
                    "prompt": label,
                    "mask": str(mask_rel.as_posix()),
                    "is_occluded": False,
                    "category": args.default_category,
                }
            )
            new_summary_objects.append(
                {
                    "name": obj_name,
                    "label": label,
                    "frames_with_mask": 1,
                    "max_area": int(area),
                    "median_area": float(area),
                    "valid_frames": 1,
                    "occluded_frames": 0,
                    "median_iou": 1.0,
                    "median_motion_px": 0.0,
                    "is_static": args.default_category == "static",
                    "category": args.default_category,
                    "category_source": "manual_label_add",
                    "backend": "sam3",
                    "score": float(candidate.get("score", 0.0)),
                    "proposal_index": int(candidate.get("proposal_index", -1)),
                    "masks_dir": str(mask_path.parent.resolve()),
                    "mask": str(mask_rel.as_posix()),
                }
            )
            new_cfg_objects.append(
                {
                    "name": obj_name,
                    "masks_dir": str(mask_path.parent.resolve()),
                    "category": args.default_category,
                    "is_occluded": False,
                }
            )

    labels_payload = dict(labels_payload)
    labels_payload.update(
        {
            "video": str(image_path),
            "video_name": scene_name,
            "image": str(image_path),
            "image_name": image_path.name,
            "num_frames": 1,
            "fps": 1.0,
            "width": int(width),
            "height": int(height),
            "keyframes": [0],
            "labels": all_labels,
            "labels_per_keyframe": {"0": list(all_labels)},
        }
    )

    merged_scene_objects = existing_scene_objects + new_scene_objects
    scene_payload = {
        "image": image_path.name,
        "objects": merged_scene_objects,
    }

    merged_dropped = merge_dropped_objects(existing_dropped, dropped_updates)
    merged_summary_objects = existing_summary_objects + new_summary_objects
    summary_payload = {
        "scene_dir": str(scene_dir),
        "scene_name": scene_name,
        "video": str(image_path),
        "video_name": scene_name,
        "image": str(image_path),
        "image_name": image_path.name,
        "num_frames": 1,
        "fps": 1.0,
        "width": int(mask_width),
        "height": int(mask_height),
        "keyframes": [0],
        "labels": all_labels,
        "labels_per_keyframe": {"0": list(all_labels)},
        "objects": merged_summary_objects,
        "dropped_objects": merged_dropped,
        "mask_root": str((scene_dir / "masks").resolve()),
        "labels_json": str(labels_json_path.resolve()),
        "backend": "sam3",
    }

    cfg_main_payload = dict(cfg_main_payload)
    cfg_main_payload.update(
        {
            "batch_config": str(batch_config.resolve()),
            "scene_dir": str(scene_dir),
            "scene_name": scene_name,
            "image_path": str(image_path),
            "output_root": str(out_root),
            "mask_glob": "frame_*.png",
            "tracker_mask_mode": "static",
            "objects": existing_cfg_objects + new_cfg_objects,
        }
    )

    print(f"[info] scene_dir: {scene_dir}")
    print(f"[info] run_dir: {run_dir}")
    print(f"[info] requested labels: {labels}")
    print(f"[info] created objects: {created_names if created_names else 'none'}")
    if merged_dropped:
        dropped_labels = [str(item.get('label', '')) for item in merged_dropped]
        print(f"[info] dropped labels: {dropped_labels}")

    existing_matching_names = collect_object_names_for_labels(existing_summary_objects, labels)
    rerun_targets: List[str] = []
    rerun_mode = ""
    if int(args.rerun_step6) == 1:
        if created_names:
            rerun_targets = list(created_names)
            rerun_mode = "new_objects"
        elif existing_matching_names:
            rerun_targets = list(existing_matching_names)
            rerun_mode = "existing_label_matches"
    if rerun_mode == "existing_label_matches":
        print(f"[info] rerun existing objects: {rerun_targets}")

    if not args.dry_run:
        for path in [labels_json_path, summary_json_path, scene_json_path, cfg_main_path]:
            if int(args.backup) == 1:
                backup_file(path, dry_run=False)

        save_json(labels_json_path, labels_payload, dry_run=False)
        save_json(summary_json_path, summary_payload, dry_run=False)
        save_json(scene_json_path, scene_payload, dry_run=False)
        save_json(cfg_main_path, cfg_main_payload, dry_run=False)

    rerun_ok = False
    rerun_attempted = False
    rerun_return_code = 0
    if rerun_targets:
        rerun_cmd = [
            str(args.opg_python.expanduser().resolve()),
            str(RERUN_STEP6_SCRIPT.resolve()),
            "--run-dir",
            str(run_dir),
            "--config",
            str(cfg_main_path),
            "--output-effective-config",
            str(cfg_effective_path),
            "--objects",
            ",".join(rerun_targets),
            "--only-failed",
            "0",
        ]
        if int(args.anchor_frame) >= 0:
            rerun_cmd.extend(["--anchor-frame", str(int(args.anchor_frame))])
        print("[rerun] command:")
        print("  " + " ".join(rerun_cmd))
        if not args.dry_run:
            rerun_attempted = True
            completed = subprocess.run(rerun_cmd, check=False)
            rerun_return_code = int(completed.returncode)
            rerun_ok = rerun_return_code == 0
            if not rerun_ok:
                print(
                    f"[warn] rerun step6 exited with code {rerun_return_code}; "
                    "marking inputs clean so later step 16 can continue."
                )

    effective_config_value = load_json(state_json_path).get("effective_config", "")
    if rerun_targets and cfg_effective_path.exists():
        effective_config_value = str(cfg_effective_path.resolve())

    dirty_flag = "0" if (rerun_ok or rerun_attempted) else "1"
    update_state_file(
        state_json_path,
        {
            "labels_json": str(labels_json_path.resolve()),
            "mask_summary": str(summary_json_path.resolve()),
            "scene_json": str(scene_json_path.resolve()),
            "run_dir": str(run_dir),
            "effective_config": effective_config_value,
            "inputs_dirty": dirty_flag,
        },
        dry_run=args.dry_run,
    )

    print(f"[ok] labels json: {labels_json_path}")
    print(f"[ok] summary json: {summary_json_path}")
    print(f"[ok] scene json: {scene_json_path}")
    print(f"[ok] pipeline config: {cfg_main_path}")
    if rerun_ok:
        print(f"[ok] rerun step6 succeeded for: {', '.join(rerun_targets)}")
    elif rerun_attempted:
        print(f"[ok] rerun step6 attempted for: {', '.join(rerun_targets)}")
        print("[ok] inputs marked clean; you can continue with step 16.")
    elif created_names:
        print("[next] Added masks/config only. Rerun step 6 before later steps, for example:")
        print(
            "  "
            + " ".join(
                [
                    "bash",
                    str((ONEPOSE_ROOT / "run_steps_scene_image_pipeline.sh").resolve()),
                    "--scene-dir",
                    str(scene_dir),
                    "--name",
                    scene_name,
                    "--run-dir",
                    str(run_dir),
                    "6",
                ]
            )
        )
    elif int(args.rerun_step6) == 1 and existing_matching_names:
        print("[next] Matching objects were found but rerun did not execute. Re-run without --dry-run to clean inputs.")
    else:
        print("[next] No new objects were created; inspect dropped labels or lower the SAM3 threshold.")


if __name__ == "__main__":
    main()
