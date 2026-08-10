#!@SAM3_PY@
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
ONEPOSE_ROOT = THIS_DIR.parent
PROJECT_ROOT = ONEPOSE_ROOT.parent
VIDEO_MASKS_SCRIPT = PROJECT_ROOT / "Grounded_SAM2" / "qwen" / "qwen_sam3_video_masks.py"
RERUN_STEP6_SCRIPT = ONEPOSE_ROOT / "tools" / "rerun_step6_objects.py"
DEFAULT_BATCH_CONFIG = ONEPOSE_ROOT / "config" / "batch_config_example_legacy.json"
DEFAULT_SAM3_CKPT = PROJECT_ROOT / "sam3" / "checkpoints" / "sam3" / "sam3.pt"
DEFAULT_OPG_PY = Path("@OPG_PY@")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incrementally add video SAM3 masks for new labels and optionally rerun step-6 objects."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing video-pipeline run dir")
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
        "--sam3-ckpt",
        type=Path,
        default=DEFAULT_SAM3_CKPT,
        help="SAM3 checkpoint path",
    )
    parser.add_argument(
        "--batch-config",
        type=Path,
        default=None,
        help="Optional batch config override; defaults to pipeline_config.json value",
    )
    parser.add_argument(
        "--rerun-step6",
        type=int,
        choices=[0, 1],
        default=0,
        help="1: rerun newly added objects; if none were added, rerun existing objects matching the requested labels",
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


def _simple_normalize(text: Any) -> str:
    raw = str(text or "").strip().lower()
    raw = raw.replace("-", " ").replace("_", " ")
    raw = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in raw)
    return " ".join(raw.split()).strip()


def _safe_id(name: str) -> str:
    out = []
    for ch in str(name or "").lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in (" ", "-", "_"):
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "obj"


def normalize_labels(raw: str) -> List[str]:
    labels: List[str] = []
    seen = set()
    for piece in str(raw or "").split(","):
        name = _simple_normalize(piece)
        if not name or name in seen:
            continue
        seen.add(name)
        labels.append(name)
    return labels


def ordered_union(*sequences: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for seq in sequences:
        for item in seq:
            name = _simple_normalize(item)
            if not name or name in seen:
                continue
            seen.add(name)
            out.append(name)
    return out


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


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


def resolve_workspace_root(run_dir: Path) -> Path:
    marker = run_dir / ".onepose_workspace_root"
    if marker.is_file():
        raw = marker.read_text(encoding="utf-8").strip()
        if raw:
            workspace = Path(raw).expanduser().resolve()
            if workspace.is_dir():
                return workspace

    scene_name = run_dir.name
    for cand in [run_dir, run_dir.parent, run_dir.parent.parent]:
        if not cand:
            continue
        meta = cand / "metadata" / f"{scene_name}_step_state.json"
        if meta.exists():
            return cand.resolve()
    raise FileNotFoundError(f"Cannot resolve workspace root from run dir: {run_dir}")


def resolve_context(run_dir: Path) -> Dict[str, Path | str]:
    run_dir = run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    scene_name = run_dir.name
    workspace_root = resolve_workspace_root(run_dir)
    labels_json = workspace_root / "metadata" / f"{scene_name}_labels.json"
    summary_json = workspace_root / "metadata" / f"{scene_name}_mask_summary.json"
    state_json = workspace_root / "metadata" / f"{scene_name}_step_state.json"
    cfg_main = workspace_root / "recon_ready" / scene_name / "pipeline_config.json"
    cfg_effective = workspace_root / "recon_ready" / scene_name / "pipeline_config_effective.json"

    if not cfg_main.exists():
        raise FileNotFoundError(f"pipeline config not found: {cfg_main}")

    cfg_payload = load_json(cfg_main)
    video_raw = str(cfg_payload.get("video_path", "")).strip()
    if not video_raw:
        labels_payload = load_json(labels_json)
        video_raw = str(labels_payload.get("video", "")).strip()
    if not video_raw:
        raise RuntimeError(f"Cannot resolve video path from {cfg_main} or {labels_json}")

    video_path = Path(video_raw).expanduser()
    if not video_path.is_absolute():
        video_path = (workspace_root / video_path).resolve()
    else:
        video_path = video_path.resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"video path not found: {video_path}")

    return {
        "run_dir": run_dir,
        "workspace_root": workspace_root,
        "scene_name": scene_name,
        "video_path": video_path,
        "labels_json": labels_json,
        "summary_json": summary_json,
        "state_json": state_json,
        "cfg_main": cfg_main,
        "cfg_effective": cfg_effective,
    }


def infer_batch_config(cfg_main_path: Path, override: Optional[Path]) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    payload = load_json(cfg_main_path)
    raw = str(payload.get("batch_config", "")).strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return DEFAULT_BATCH_CONFIG.resolve()


def next_instance_index(label: str, existing_names: Sequence[str], existing_mask_root: Path) -> int:
    label_id = _safe_id(label)
    max_idx = 0
    names = set(existing_names)
    if existing_mask_root.exists():
        for child in existing_mask_root.iterdir():
            if child.is_dir():
                names.add(child.name)
    prefix = f"{label_id}_"
    for name in names:
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return max_idx + 1


def _parse_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    if stem.startswith("frame_"):
        stem = stem[len("frame_") :]
    try:
        return int(stem)
    except Exception:
        return None


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    union = float(np.logical_or(mask_a, mask_b).sum())
    if union <= 0.0:
        return 0.0
    return inter / union


def _mask_cover(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    denom = float(min(mask_a.sum(), mask_b.sum()))
    if denom <= 0.0:
        return 0.0
    return inter / denom


def _sample_frame_ids(frame_ids: Sequence[int], max_samples: int = 7) -> List[int]:
    ids = sorted(set(int(x) for x in frame_ids))
    if len(ids) <= max_samples:
        return ids
    out = []
    for idx in np.linspace(0, len(ids) - 1, num=max_samples):
        out.append(ids[int(round(float(idx)))])
    return sorted(set(out))


def _load_mask(path: Path, cache: Dict[Path, np.ndarray]) -> Optional[np.ndarray]:
    cached = cache.get(path)
    if cached is not None:
        return cached
    if not path.exists():
        return None
    arr = np.asarray(Image.open(path).convert("L")) > 0
    cache[path] = arr
    return arr


def _list_mask_paths(mask_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    if not mask_dir.is_dir():
        return out
    for path in sorted(mask_dir.glob("frame_*.png")):
        fid = _parse_frame_id(path)
        if fid is not None:
            out[int(fid)] = path.resolve()
    return out


def _mask_dir_for_object(obj: Dict[str, Any], fallback_root: Path) -> Path:
    raw = str(obj.get("masks_dir", "")).strip()
    if raw:
        mask_dir = Path(raw).expanduser()
        return mask_dir.resolve() if mask_dir.is_absolute() else (fallback_root / mask_dir).resolve()
    return (fallback_root / str(obj.get("name", "")).strip()).resolve()


def is_duplicate_sequence(
    new_mask_dir: Path,
    existing_mask_dirs: Sequence[Path],
    cache: Dict[Path, np.ndarray],
    iou_thresh: float = 0.85,
    cover_thresh: float = 0.92,
) -> bool:
    new_paths = _list_mask_paths(new_mask_dir)
    if not new_paths:
        return False
    for existing_dir in existing_mask_dirs:
        existing_paths = _list_mask_paths(existing_dir)
        common = sorted(set(new_paths.keys()) & set(existing_paths.keys()))
        if not common:
            continue
        sample_ids = _sample_frame_ids(common)
        ious: List[float] = []
        covers: List[float] = []
        for fid in sample_ids:
            new_mask = _load_mask(new_paths[fid], cache)
            old_mask = _load_mask(existing_paths[fid], cache)
            if new_mask is None or old_mask is None:
                continue
            ious.append(_mask_iou(new_mask, old_mask))
            covers.append(_mask_cover(new_mask, old_mask))
        if not ious:
            continue
        if float(np.median(np.asarray(ious, dtype=np.float32))) >= iou_thresh:
            return True
        if float(np.median(np.asarray(covers, dtype=np.float32))) >= cover_thresh:
            return True
    return False


def collect_object_names_for_labels(objects: Sequence[Dict[str, Any]], labels: Sequence[str]) -> List[str]:
    wanted = {_simple_normalize(label) for label in labels if _simple_normalize(label)}
    names: List[str] = []
    seen = set()
    for obj in objects:
        label = _simple_normalize(obj.get("label", ""))
        name = str(obj.get("name", "")).strip()
        if not name or label not in wanted or name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def update_state_file(state_path: Path, updates: Dict[str, Any], dry_run: bool) -> None:
    payload = load_json(state_path) if state_path.exists() else {}
    for key, value in updates.items():
        payload[key] = value
    save_json(state_path, payload, dry_run=dry_run)


def update_category_meta(
    meta_path: Path,
    labels: Sequence[str],
    default_category: str,
    backup: bool,
    dry_run: bool,
) -> None:
    if not meta_path.exists():
        return
    payload = load_json(meta_path)
    existing_labels = payload.get("labels", [])
    payload["labels"] = ordered_union(existing_labels if isinstance(existing_labels, list) else [], labels)

    categories = payload.get("label_categories")
    if not isinstance(categories, dict):
        categories = {}
    reasons = payload.get("label_category_reasons")
    if not isinstance(reasons, dict):
        reasons = {}
    visuals = payload.get("label_visual_descriptions")
    if not isinstance(visuals, dict):
        visuals = {}
    objects = payload.get("parsed_payload", {}).get("objects")
    if not isinstance(objects, list):
        objects = []

    existing_object_names = {_simple_normalize(item.get("name")) for item in objects if isinstance(item, dict)}
    for label in labels:
        categories.setdefault(label, default_category)
        reasons.setdefault(label, "manual_label_add")
        visuals.setdefault(label, "")
        if label not in existing_object_names:
            objects.append(
                {
                    "name": label,
                    "num": 1,
                    "visual_description": "",
                    "category": default_category,
                    "reason": "manual_label_add",
                    "is_occluded": False,
                    "occluded_by": [],
                }
            )

    payload["label_categories"] = categories
    payload["label_category_reasons"] = reasons
    payload["label_visual_descriptions"] = visuals
    parsed_payload = payload.get("parsed_payload")
    if isinstance(parsed_payload, dict):
        parsed_payload["objects"] = objects
    else:
        payload["parsed_payload"] = {"objects": objects}
    payload["updated_at"] = datetime.utcnow().isoformat() + "Z"

    if backup:
        backup_file(meta_path, dry_run=dry_run)
    save_json(meta_path, payload, dry_run=dry_run)


def build_temp_mask_command(
    video_path: Path,
    temp_root: Path,
    labels: Sequence[str],
    default_category: str,
    min_obj_area: int,
    sam3_ckpt: Path,
    batch_config: Path,
) -> List[str]:
    labels_csv = ",".join(labels)
    cmd = [
        str(Path(sys.executable).resolve()),
        str(VIDEO_MASKS_SCRIPT.resolve()),
        "--video-path",
        str(video_path.resolve()),
        "--mode",
        "masks",
        "--labels",
        labels_csv,
        "--output-root",
        str(temp_root.resolve()),
        "--qwen-label-category-mode",
        "legacy",
        "--qwen-label-category-strict",
        "0",
        "--min-obj-area",
        str(int(min_obj_area)),
        "--sam3-ckpt",
        str(sam3_ckpt.resolve()),
        "--batch-config",
        str(batch_config.resolve()),
    ]
    if default_category == "static":
        cmd.extend(["--static-labels", labels_csv])
    else:
        cmd.extend(
            [
                "--dynamic-labels",
                labels_csv,
                "--rigid-labels",
                labels_csv,
                "--default-dynamic-category",
                "rigid",
            ]
        )
    return cmd


def main() -> None:
    args = parse_args()
    labels = normalize_labels(args.labels)
    if not labels:
        raise SystemExit("ERROR: at least one valid label is required.")
    if int(args.min_obj_area) <= 0:
        raise SystemExit(f"ERROR: --min-obj-area must be > 0 (got {args.min_obj_area})")
    if int(args.anchor_frame) < -1:
        raise SystemExit(f"ERROR: --anchor-frame must be >= -1 (got {args.anchor_frame})")

    ctx = resolve_context(args.run_dir)
    run_dir = Path(ctx["run_dir"])
    workspace_root = Path(ctx["workspace_root"])
    scene_name = str(ctx["scene_name"])
    video_path = Path(ctx["video_path"])
    labels_json_path = Path(ctx["labels_json"])
    summary_json_path = Path(ctx["summary_json"])
    state_json_path = Path(ctx["state_json"])
    cfg_main_path = Path(ctx["cfg_main"])
    cfg_effective_path = Path(ctx["cfg_effective"])

    batch_config = infer_batch_config(cfg_main_path, args.batch_config)
    if not batch_config.exists():
        raise FileNotFoundError(f"batch config not found: {batch_config}")
    sam3_ckpt = args.sam3_ckpt.expanduser().resolve()
    if not sam3_ckpt.exists():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {sam3_ckpt}")
    if not labels_json_path.exists():
        raise FileNotFoundError(f"labels json not found: {labels_json_path}")
    if not summary_json_path.exists():
        raise FileNotFoundError(f"mask summary not found: {summary_json_path}")

    labels_payload = load_json(labels_json_path)
    summary_payload = load_json(summary_json_path)
    cfg_main_payload = load_json(cfg_main_path)
    state_payload = load_json(state_json_path) if state_json_path.exists() else {}

    existing_labels = [
        _simple_normalize(x) for x in labels_payload.get("labels", []) if _simple_normalize(x)
    ]
    existing_summary_objects = (
        list(summary_payload.get("objects", []))
        if isinstance(summary_payload.get("objects", []), list)
        else []
    )
    existing_cfg_objects = (
        list(cfg_main_payload.get("objects", []))
        if isinstance(cfg_main_payload.get("objects", []), list)
        else []
    )
    existing_names = [
        str(obj.get("name", "")).strip()
        for obj in existing_summary_objects
        if str(obj.get("name", "")).strip()
    ]
    existing_mask_root = Path(str(summary_payload.get("mask_root", "")).strip() or (workspace_root / "masks" / scene_name))
    existing_mask_root = existing_mask_root.expanduser()
    if not existing_mask_root.is_absolute():
        existing_mask_root = (workspace_root / existing_mask_root).resolve()
    else:
        existing_mask_root = existing_mask_root.resolve()
    existing_mask_dirs = [
        _mask_dir_for_object(obj, existing_mask_root) for obj in existing_summary_objects
    ]

    created_names: List[str] = []
    new_summary_objects: List[Dict[str, Any]] = []
    new_cfg_objects: List[Dict[str, Any]] = []
    mask_cache: Dict[Path, np.ndarray] = {}

    with tempfile.TemporaryDirectory(prefix="augment_video_masks_") as temp_dir_raw:
        temp_root = Path(temp_dir_raw).resolve()
        cmd = build_temp_mask_command(
            video_path=video_path,
            temp_root=temp_root,
            labels=labels,
            default_category=str(args.default_category),
            min_obj_area=int(args.min_obj_area),
            sam3_ckpt=sam3_ckpt,
            batch_config=batch_config,
        )
        print("[sam3] command:")
        print("  " + " ".join(cmd))
        subprocess.run(cmd, check=True)

        temp_summary_path = temp_root / "metadata" / f"{video_path.stem}_mask_summary.json"
        if not temp_summary_path.exists():
            raise FileNotFoundError(f"Temporary mask summary not found: {temp_summary_path}")
        temp_summary = load_json(temp_summary_path)
        temp_objects = (
            list(temp_summary.get("objects", []))
            if isinstance(temp_summary.get("objects", []), list)
            else []
        )
        temp_mask_root = Path(str(temp_summary.get("mask_root", "")).strip() or (temp_root / "masks" / video_path.stem))
        temp_mask_root = temp_mask_root.expanduser()
        if not temp_mask_root.is_absolute():
            temp_mask_root = (temp_root / temp_mask_root).resolve()
        else:
            temp_mask_root = temp_mask_root.resolve()

        for obj in temp_objects:
            label = _simple_normalize(obj.get("label", ""))
            if not label:
                continue
            temp_mask_dir = _mask_dir_for_object(obj, temp_mask_root)
            if is_duplicate_sequence(temp_mask_dir, existing_mask_dirs, mask_cache):
                continue

            next_idx = next_instance_index(label, existing_names + created_names, existing_mask_root)
            new_name = f"{_safe_id(label)}_{next_idx:02d}"
            while (existing_mask_root / new_name).exists():
                next_idx += 1
                new_name = f"{_safe_id(label)}_{next_idx:02d}"

            target_mask_dir = existing_mask_root / new_name
            if not args.dry_run:
                target_mask_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(temp_mask_dir, target_mask_dir)

            created_names.append(new_name)
            existing_names.append(new_name)
            existing_mask_dirs.append(target_mask_dir)

            new_obj = dict(obj)
            new_obj["name"] = new_name
            new_obj["label"] = label
            new_obj["category"] = str(args.default_category)
            new_obj["category_source"] = "manual_label_add"
            if str(args.default_category) == "static":
                new_obj["is_static"] = True
                new_obj["force_static"] = True
                new_obj["force_dynamic"] = False
            else:
                new_obj["is_static"] = False
                new_obj["force_static"] = False
                new_obj["force_dynamic"] = True
            new_summary_objects.append(new_obj)
            new_cfg_objects.append(
                {
                    "name": new_name,
                    "masks_dir": str(target_mask_dir.resolve()),
                    "category": str(args.default_category),
                }
            )

    all_labels = ordered_union(existing_labels, labels)
    existing_lpk = labels_payload.get("labels_per_keyframe", {})
    if not isinstance(existing_lpk, dict):
        existing_lpk = {}
    keyframes = labels_payload.get("keyframes")
    if not isinstance(keyframes, list):
        keyframes = summary_payload.get("keyframes", [])
    labels_per_keyframe: Dict[str, List[str]] = {}
    for raw_key, value in existing_lpk.items():
        labels_per_keyframe[str(raw_key)] = ordered_union(value if isinstance(value, list) else [], labels)
    for keyframe in keyframes:
        key = str(int(keyframe))
        labels_per_keyframe.setdefault(key, list(all_labels))
        if key not in existing_lpk:
            labels_per_keyframe[key] = list(all_labels)

    label_categories = labels_payload.get("label_categories")
    if not isinstance(label_categories, dict):
        label_categories = {}
    label_reasons = labels_payload.get("label_category_reasons")
    if not isinstance(label_reasons, dict):
        label_reasons = {}
    label_visuals = labels_payload.get("label_visual_descriptions")
    if not isinstance(label_visuals, dict):
        label_visuals = {}
    for label in labels:
        label_categories.setdefault(label, str(args.default_category))
        label_reasons.setdefault(label, "manual_label_add")
        label_visuals.setdefault(label, "")

    labels_payload = dict(labels_payload)
    labels_payload["labels"] = list(all_labels)
    labels_payload["labels_per_keyframe"] = labels_per_keyframe
    labels_payload["label_categories"] = label_categories
    labels_payload["label_category_reasons"] = label_reasons
    labels_payload["label_visual_descriptions"] = label_visuals
    labels_payload.setdefault("video", str(video_path.resolve()))
    labels_payload.setdefault("video_name", scene_name)
    labels_payload.setdefault("keyframes", keyframes)

    summary_payload = dict(summary_payload)
    summary_payload["labels"] = list(all_labels)
    summary_payload["labels_per_keyframe"] = labels_per_keyframe
    summary_payload["objects"] = existing_summary_objects + new_summary_objects
    summary_payload["labels_json"] = str(labels_json_path.resolve())
    summary_payload["label_categories"] = label_categories
    summary_payload["label_category_reasons"] = label_reasons
    summary_payload["label_visual_descriptions"] = label_visuals
    summary_payload["mask_root"] = str(existing_mask_root.resolve())

    cfg_main_payload = dict(cfg_main_payload)
    cfg_main_payload["objects"] = existing_cfg_objects + new_cfg_objects
    cfg_main_payload.setdefault("batch_config", str(batch_config.resolve()))
    cfg_main_payload.setdefault("video_path", str(video_path.resolve()))
    cfg_main_payload.setdefault("output_root", str(workspace_root.resolve()))
    cfg_main_payload.setdefault("mask_glob", "frame_*.png")

    print(f"[info] workspace_root: {workspace_root}")
    print(f"[info] run_dir: {run_dir}")
    print(f"[info] video_path: {video_path}")
    print(f"[info] requested labels: {labels}")
    print(f"[info] created objects: {created_names if created_names else 'none'}")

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
    if rerun_mode:
        print(f"[info] rerun mode: {rerun_mode}")
        print(f"[info] rerun targets: {rerun_targets}")

    meta_path_raw = str(labels_payload.get("label_category_meta", "")).strip()
    meta_path = None
    if meta_path_raw:
        meta_path = Path(meta_path_raw).expanduser()
        if not meta_path.is_absolute():
            meta_path = (workspace_root / meta_path).resolve()
        else:
            meta_path = meta_path.resolve()

    if not args.dry_run:
        for path in [labels_json_path, summary_json_path, cfg_main_path, state_json_path]:
            if int(args.backup) == 1:
                backup_file(path, dry_run=False)
        save_json(labels_json_path, labels_payload, dry_run=False)
        save_json(summary_json_path, summary_payload, dry_run=False)
        save_json(cfg_main_path, cfg_main_payload, dry_run=False)
        if meta_path is not None and meta_path.exists():
            update_category_meta(
                meta_path=meta_path,
                labels=labels,
                default_category=str(args.default_category),
                backup=bool(int(args.backup)),
                dry_run=False,
            )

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
                    "rerun step 16 manually before later rendering steps."
                )

    effective_config_value = str(state_payload.get("effective_config", "")).strip()
    if rerun_targets and cfg_effective_path.exists():
        effective_config_value = str(cfg_effective_path.resolve())

    dirty_flag = "1" if created_names and not (rerun_ok or rerun_attempted) else "0"
    updates: Dict[str, Any] = {
        "labels_json": str(labels_json_path.resolve()),
        "mask_summary": str(summary_json_path.resolve()),
        "run_dir": str(run_dir.resolve()),
        "inputs_dirty": dirty_flag,
    }
    if effective_config_value:
        updates["effective_config"] = effective_config_value
    err_json = run_dir / "object_errors_step6.json"
    if err_json.exists():
        updates["step6_error_report"] = str(err_json.resolve())
    update_state_file(state_json_path, updates, dry_run=args.dry_run)

    print(f"[ok] labels json: {labels_json_path}")
    print(f"[ok] summary json: {summary_json_path}")
    print(f"[ok] pipeline config: {cfg_main_path}")
    if rerun_ok:
        print(f"[ok] rerun step6 succeeded for: {', '.join(rerun_targets)}")
    elif rerun_attempted:
        print(f"[ok] rerun step6 attempted for: {', '.join(rerun_targets)}")
        print("[ok] rerun step6 failed; rerun step 16 manually when ready.")
    elif created_names:
        print("[next] Added masks/config only. Rerun step 16 before later steps, for example:")
        print(
            "  "
            + " ".join(
                [
                    "bash",
                    str((ONEPOSE_ROOT / "run_steps_scene_pipeline.sh").resolve()),
                    "--video",
                    str(video_path.resolve()),
                    "--run-dir",
                    str(run_dir.resolve()),
                    "--rerun-objects",
                    ",".join(created_names),
                    "16",
                ]
            )
        )
    elif int(args.rerun_step6) == 1 and existing_matching_names:
        print("[next] Matching objects were found but rerun did not execute. Re-run without --dry-run.")
    else:
        print("[next] No new objects were created; check whether the requested labels duplicate existing objects.")


if __name__ == "__main__":
    main()
