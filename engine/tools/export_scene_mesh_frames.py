#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-frame scene OBJ sequence by composing static/rigid objects with deform world-mesh frames."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Run dir, e.g. .../video_pipeline_xxx/V1")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output scene frame directory")
    parser.add_argument(
        "--alignment",
        type=Path,
        default=None,
        help="Optional alignment json with 4x4 transform matrix T",
    )
    parser.add_argument(
        "--pose-name",
        type=str,
        default="",
        help="Preferred pose filename for static/rigid objects under pose_result",
    )
    parser.add_argument("--use-locked-static", action="store_true", help="Fallback to poses_locked.json for static")
    parser.add_argument(
        "--deform-root",
        type=Path,
        default=None,
        help="Motion output root (e.g., outputs/motion324_outputs)",
    )
    parser.add_argument(
        "--deform-manifest",
        type=Path,
        default=None,
        help="Optional deform manifest.json",
    )
    parser.add_argument(
        "--deform-frames-dir",
        type=str,
        default="world_mesh_frames",
        help="Deform mesh directory name under each object",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=-1,
        help="Optional max frames; <=0 uses result.npz length",
    )
    parser.add_argument(
        "--mapping-name",
        type=str,
        default="scene_mesh_frames_manifest.json",
        help="Output mapping json filename under output-dir",
    )
    return parser.parse_args()


def _parse_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    for part in reversed(stem.split("_")):
        if part.isdigit():
            return int(part)
    digits = "".join(ch if ch.isdigit() else " " for ch in stem).split()
    if digits:
        return int(digits[-1])
    return None


def _nearest_key(target: int, keys: List[int]) -> int:
    return min(keys, key=lambda x: abs(x - target))


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def _mesh_from_path(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geos = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geos:
            raise RuntimeError(f"No geometry in mesh scene: {path}")
        mesh = trimesh.util.concatenate(geos)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    return mesh


def _pick_mesh_path(obj_dir: Path) -> Path:
    candidates: List[Path] = []
    candidates.append(obj_dir / "mid_files" / "scaled_mesh.obj")
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"No mesh found in {obj_dir}")


def _pick_pose_json(obj_dir: Path, category: str, pose_name: str, use_locked_static: bool) -> Path:
    pose_dir = obj_dir / "pose_result"
    if pose_name:
        preferred = pose_dir / pose_name
        if preferred.exists():
            return preferred
    if use_locked_static and category == "static":
        locked = pose_dir / "poses_locked.json"
        if locked.exists():
            return locked
    default = pose_dir / "poses.json"
    if default.exists():
        return default
    locked = pose_dir / "poses_locked.json"
    if locked.exists():
        return locked
    raise FileNotFoundError(f"No pose json found under {pose_dir}")


def _load_pose_map(path: Path) -> Dict[int, np.ndarray]:
    payload = json.loads(path.read_text())
    out: Dict[int, np.ndarray] = {}
    for k, v in payload.items():
        try:
            fid = int(k)
        except Exception:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.shape != (4, 4):
            continue
        out[fid] = arr
    if not out:
        raise ValueError(f"No valid poses in {path}")
    return out


def _load_alignment(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text())
    T = np.asarray(payload.get("T"), dtype=np.float32)
    if T.shape != (4, 4):
        raise ValueError(f"Alignment T must be 4x4, got {T.shape}")
    return T


def _transform_points(T: np.ndarray, verts: np.ndarray) -> np.ndarray:
    ones = np.ones((verts.shape[0], 1), dtype=np.float32)
    verts_h = np.concatenate([verts, ones], axis=1)
    return (T @ verts_h.T).T[:, :3]


def _load_deform_mesh_map(mesh_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for p in sorted(mesh_dir.glob("frame_*.obj")):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        out[fid] = p
    return out


def _load_visible_mask_frames(mask_dir: Optional[Path]) -> Optional[set[int]]:
    """
    Return frame ids whose mask has non-zero foreground.
    If mask directory is missing or unreadable, return None (no visibility gating).
    """
    if mask_dir is None or not mask_dir.exists():
        return None
    visible: set[int] = set()
    has_any = False
    for p in sorted(mask_dir.glob("*.png")):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        has_any = True
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if int(np.count_nonzero(m)) > 0:
            visible.add(int(fid))
    if not has_any:
        return None
    return visible


def main() -> None:
    args = parse_args()

    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    output_dir = args.output_dir.resolve()

    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    align_T = _load_alignment(args.alignment.resolve() if args.alignment else None)

    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    categories = {o["name"]: str(o.get("category", "")).lower() for o in cfg.get("objects", [])}
    config_base = config_path.parent.resolve()
    mask_dirs: Dict[str, Path] = {}
    for obj in cfg.get("objects", []):
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or obj.get("id") or "").strip()
        masks_raw = str(obj.get("masks_dir") or obj.get("masks") or "").strip()
        if not name or not masks_raw:
            continue
        mask_path = Path(masks_raw)
        mask_dirs[name] = mask_path if mask_path.is_absolute() else (config_base / mask_path).resolve()

    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)
    data = np.load(result_npz)
    extrinsics = data["extrinsics"]  # world->camera
    num_frames = int(extrinsics.shape[0])
    if args.max_frames > 0:
        num_frames = min(num_frames, int(args.max_frames))

    # Static/rigid objects from run_dir/objects
    rigid_objects: List[Dict[str, object]] = []
    objects_root = run_dir / "objects"
    if objects_root.exists():
        for obj_dir in sorted([d for d in objects_root.iterdir() if d.is_dir()]):
            name = obj_dir.name
            category = categories.get(name, "")
            if category == "deform":
                continue
            try:
                mesh_path = _pick_mesh_path(obj_dir)
                pose_json = _pick_pose_json(
                    obj_dir,
                    category=category,
                    pose_name=args.pose_name,
                    use_locked_static=args.use_locked_static,
                )
            except Exception as exc:
                print(f"[Warn] Skip rigid/static {name}: {exc}")
                continue

            mesh = _mesh_from_path(mesh_path)
            verts_local = np.asarray(mesh.vertices, dtype=np.float32)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            pose_map = _load_pose_map(pose_json)

            rigid_objects.append(
                {
                    "name": name,
                    "category": category,
                    "verts_local": verts_local,
                    "faces": faces,
                    "pose_map": pose_map,
                    "pose_ids": sorted(pose_map.keys()),
                    "visible_frames": _load_visible_mask_frames(obj_dir / "masks"),
                }
            )

    # Deform objects from manifest
    deform_objects: List[Dict[str, object]] = []
    if args.deform_root is not None:
        deform_root = args.deform_root.resolve()
        video_name = run_dir.name
        manifest_path = (
            args.deform_manifest.resolve()
            if args.deform_manifest is not None
            else (deform_root / video_name / "manifest.json")
        )
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            for obj in manifest.get("objects", []):
                name = str(obj.get("name", "")).strip()
                if not name:
                    continue
                obj_root = deform_root / video_name / name
                frames_dir = obj_root / args.deform_frames_dir
                if not frames_dir.exists():
                    continue
                mesh_map = _load_deform_mesh_map(frames_dir)
                if not mesh_map:
                    continue
                deform_objects.append(
                    {
                        "name": name,
                        "root": obj_root,
                        "mesh_map": mesh_map,
                        "mesh_ids": sorted(mesh_map.keys()),
                        "visible_frames": _load_visible_mask_frames(mask_dirs.get(name)),
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)

    mapping: Dict[str, object] = {
        "run_dir": str(run_dir),
        "config": str(config_path),
        "alignment": str(args.alignment) if args.alignment else None,
        "pose_name": args.pose_name or "auto",
        "deform_frames_dir": args.deform_frames_dir,
        "num_frames": num_frames,
        "frames": {},
    }

    for frame in range(num_frames):
        meshes_frame: List[trimesh.Trimesh] = []
        frame_info = {"rigid": [], "deform": []}

        # Static/rigid composition
        for robj in rigid_objects:
            visible_frames = robj.get("visible_frames")
            if visible_frames is not None and frame not in visible_frames:
                # Strict mask-gated render: render this object only on frames with foreground mask.
                continue
            pose_map = robj["pose_map"]
            pose_ids = robj["pose_ids"]
            pf = frame if frame in pose_map else _nearest_key(frame, pose_ids)
            c_T_o = pose_map[pf]
            w_T_o = np.linalg.inv(extrinsics[frame]) @ c_T_o
            if align_T is not None:
                w_T_o = align_T @ w_T_o

            verts_world = _transform_points(w_T_o, robj["verts_local"])
            mesh_obj = trimesh.Trimesh(vertices=verts_world, faces=robj["faces"], process=False)
            meshes_frame.append(mesh_obj)
            frame_info["rigid"].append({"name": robj["name"], "pose_frame": int(pf)})

        # Deform world meshes (already world, only optional alignment)
        for dobj in deform_objects:
            visible_frames = dobj.get("visible_frames")
            if visible_frames is not None and frame not in visible_frames:
                continue
            mesh_map = dobj["mesh_map"]
            mesh_ids = dobj["mesh_ids"]
            mf = frame if frame in mesh_map else _nearest_key(frame, mesh_ids)
            mesh_path = mesh_map[mf]
            mesh = _mesh_from_path(mesh_path)

            if align_T is not None:
                verts = _transform_points(align_T, np.asarray(mesh.vertices, dtype=np.float32))
                mesh = mesh.copy()
                mesh.vertices = verts

            meshes_frame.append(mesh)
            frame_info["deform"].append(
                {
                    "name": dobj["name"],
                    "mesh_frame": int(mf),
                    "mesh_path": str(mesh_path),
                }
            )

        if not meshes_frame:
            continue

        if len(meshes_frame) == 1:
            merged = meshes_frame[0]
        else:
            merged = trimesh.util.concatenate(meshes_frame)

        out_path = output_dir / f"frame_{frame:06d}.obj"
        merged.export(out_path)
        frame_info["output"] = str(out_path)
        mapping["frames"][str(frame)] = frame_info

    mapping_path = output_dir / args.mapping_name
    mapping_path.write_text(json.dumps(mapping, indent=2))
    print(f"[OK] Wrote scene mesh sequence: {output_dir}")
    print(f"[OK] Mapping: {mapping_path}")


if __name__ == "__main__":
    main()
