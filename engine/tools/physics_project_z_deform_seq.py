#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

try:
    from scipy.spatial import cKDTree  # type: ignore
except Exception:
    cKDTree = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply plane/contact physics projection to deform world-mesh sequences."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Run dir, e.g. .../video_pipeline_xxx/V1")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON (for object categories)")
    parser.add_argument("--alignment", type=Path, required=True, help="alignment_plane.json")
    parser.add_argument(
        "--motion-output-root",
        type=Path,
        required=True,
        help="Motion324 output root, e.g. .../outputs/motion324_outputs",
    )
    parser.add_argument("--video-name", type=str, default="", help="Video name; default: run-dir basename")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest path (default: <motion-output-root>/<video-name>/manifest.json)",
    )
    parser.add_argument(
        "--deform-frames-dir",
        type=str,
        default="world_mesh_frames",
        help="Input deform world mesh dir under each object",
    )
    parser.add_argument(
        "--deform-pose-world-name",
        type=str,
        default="poses_fp_world.json",
        help="Input world pose filename under each deform object",
    )
    parser.add_argument(
        "--deform-output-pose-name",
        type=str,
        default="poses_physics.json",
        help="Output camera-pose filename under each deform object",
    )
    parser.add_argument(
        "--deform-output-world-name",
        type=str,
        default="poses_physics_world.json",
        help="Output world-pose filename under each deform object",
    )
    parser.add_argument(
        "--deform-output-frames-dir",
        type=str,
        default="world_mesh_frames_physics",
        help="Output deform world mesh directory after physics projection",
    )
    parser.add_argument(
        "--rigid-pose-name",
        type=str,
        default="poses_physics.json",
        help="Preferred rigid/static pose filename under run_dir/objects/*/pose_result",
    )
    parser.add_argument("--use-locked-static", action="store_true", help="Fallback to poses_locked.json for static")
    parser.add_argument(
        "--plane-z",
        type=str,
        default="zero",
        choices=("zero", "minz", "static_minz"),
        help="Plane offset mode",
    )
    parser.add_argument("--bottom-percent", type=float, default=0.03, help="Bottom vertex fraction")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Contact tolerance; <=0 uses auto")
    parser.add_argument(
        "--max-drop",
        type=float,
        default=0.0,
        help="Max downward correction; <=0 uses auto (2%% scene diag)",
    )
    parser.add_argument("--contact-objects", action="store_true", help="Enable object-object contact")
    parser.add_argument(
        "--contact-dist",
        type=float,
        default=0.0,
        help="Max 3D distance for contact; <=0 uses auto (3%% scene diag)",
    )
    parser.add_argument("--max-verts", type=int, default=20000, help="Max sampled verts per object/frame")
    parser.add_argument(
        "--max-contact-verts",
        type=int,
        default=2000,
        help="Max sampled verts for contact queries",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--allow-down", action="store_true", help="Allow downward settle")
    parser.add_argument("--iters", type=int, default=1, help="Projection iterations per frame")
    parser.add_argument(
        "--mapping-name",
        type=str,
        default="physics_mapping.json",
        help="Per-object mapping output filename",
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


def _pick_mesh_path(obj_dir: Path) -> Path:
    candidates: List[Path] = []
    candidates.append(obj_dir / "mid_files" / "scaled_mesh.obj")
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"No mesh found in {obj_dir}")


def _pick_rigid_pose_json(
    obj_dir: Path,
    category: str,
    preferred_name: str,
    use_locked_static: bool,
) -> Optional[Path]:
    pose_dir = obj_dir / "pose_result"
    preferred = pose_dir / preferred_name
    if preferred_name and preferred.exists():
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
    return None


def _load_pose_map(path: Path) -> Dict[int, np.ndarray]:
    data = json.loads(path.read_text())
    out: Dict[int, np.ndarray] = {}
    for k, v in data.items():
        try:
            fid = int(k)
        except Exception:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.shape != (4, 4):
            continue
        out[fid] = arr
    return out


def _mesh_from_path(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geos = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geos:
            raise RuntimeError(f"No mesh geometry: {path}")
        mesh = trimesh.util.concatenate(geos)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    return mesh


def _sample_points(verts: np.ndarray, max_count: int, rng: np.random.Generator) -> np.ndarray:
    if verts.shape[0] <= max_count:
        return verts
    idx = rng.choice(verts.shape[0], size=max_count, replace=False)
    return verts[idx]


def _transform_points(T: np.ndarray, verts: np.ndarray) -> np.ndarray:
    ones = np.ones((verts.shape[0], 1), dtype=np.float32)
    verts_h = np.concatenate([verts, ones], axis=1)
    return (T @ verts_h.T).T[:, :3]


def _closest_points_from_verts(
    points: np.ndarray,
    verts: np.ndarray,
    tree: "cKDTree | None",
    chunk: int = 256,
) -> np.ndarray:
    if points.shape[0] == 0:
        return points
    if tree is not None:
        _, idx = tree.query(points, k=1)
        return verts[idx]

    out = []
    for i in range(0, points.shape[0], chunk):
        p = points[i : i + chunk]
        diff = p[:, None, :] - verts[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        idx = np.argmin(d2, axis=1)
        out.append(verts[idx])
    return np.vstack(out)


def _load_alignment_plane(path: Path) -> Tuple[np.ndarray, float]:
    payload = json.loads(path.read_text())
    plane = np.asarray(payload["plane"], dtype=np.float32)
    n = plane[:3]
    d = float(plane[3])
    n = n / max(1e-8, np.linalg.norm(n))
    return n, d


def _load_mesh_map(mesh_dir: Path) -> Dict[int, Path]:
    mesh_map: Dict[int, Path] = {}
    for p in sorted(mesh_dir.glob("frame_*.obj")):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        mesh_map[fid] = p
    return mesh_map


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    align_path = args.alignment.resolve()

    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not align_path.exists():
        raise FileNotFoundError(align_path)

    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    categories = {o["name"]: str(o.get("category", "")).lower() for o in cfg.get("objects", [])}
    static_names = {n for n, c in categories.items() if c == "static"}

    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)
    data = np.load(result_npz)
    extrinsics = data["extrinsics"]  # world->camera
    num_frames = int(extrinsics.shape[0])

    video_name = args.video_name or run_dir.name
    motion_video_root = (args.motion_output_root / video_name).resolve()
    manifest_path = args.manifest.resolve() if args.manifest else (motion_video_root / "manifest.json")

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text())

    # Build rigid/static support objects from run_dir/objects
    support_objects: List[Dict[str, object]] = []
    objects_root = run_dir / "objects"
    if objects_root.exists():
        for obj_dir in sorted([d for d in objects_root.iterdir() if d.is_dir()]):
            name = obj_dir.name
            category = categories.get(name, "")
            if category == "deform":
                continue
            pose_json = _pick_rigid_pose_json(
                obj_dir,
                category=category,
                preferred_name=args.rigid_pose_name,
                use_locked_static=args.use_locked_static,
            )
            if pose_json is None:
                continue
            pose_map = _load_pose_map(pose_json)
            if not pose_map:
                continue
            mesh_path = _pick_mesh_path(obj_dir)
            mesh = _mesh_from_path(mesh_path)
            verts_full = np.asarray(mesh.vertices, dtype=np.float32)
            verts_sample = _sample_points(verts_full, max(1, int(args.max_verts)), rng)
            verts_contact = _sample_points(verts_full, max(1, int(args.max_contact_verts)), rng)
            support_objects.append(
                {
                    "name": name,
                    "category": category,
                    "pose_map": pose_map,
                    "pose_ids": sorted(pose_map.keys()),
                    "verts_sample": verts_sample,
                    "verts_contact": verts_contact,
                }
            )

    # Build deform objects from manifest + motion output dirs
    deform_objects: List[Dict[str, object]] = []
    for obj in manifest.get("objects", []):
        name = str(obj.get("name", "")).strip()
        if not name:
            continue
        obj_root = motion_video_root / name
        pose_world_path = obj_root / args.deform_pose_world_name
        frames_dir = obj_root / args.deform_frames_dir
        if not pose_world_path.exists() or not frames_dir.exists():
            print(f"[Warn] Skip deform {name}: missing {pose_world_path} or {frames_dir}")
            continue

        pose_world_map = _load_pose_map(pose_world_path)
        if not pose_world_map:
            print(f"[Warn] Skip deform {name}: no valid world poses in {pose_world_path}")
            continue
        mesh_map = _load_mesh_map(frames_dir)
        if not mesh_map:
            print(f"[Warn] Skip deform {name}: no mesh frames under {frames_dir}")
            continue

        deform_objects.append(
            {
                "name": name,
                "root": obj_root,
                "pose_world_map": pose_world_map,
                "pose_world_ids": sorted(pose_world_map.keys()),
                "mesh_map": mesh_map,
                "mesh_ids": sorted(mesh_map.keys()),
                "poses_cam_out": {},
                "poses_world_out": {},
                "mapping": {},
            }
        )

    if not deform_objects:
        print("[Warn] No deform objects available for sequence physics projection.")
        return

    n, d = _load_alignment_plane(align_path)

    # Build reference points (frame 0) to orient plane and auto thresholds
    def collect_reference_points(static_only: bool) -> np.ndarray:
        pts: List[np.ndarray] = []

        # rigid/static points from frame 0
        for sup in support_objects:
            if static_only and sup["name"] not in static_names:
                continue
            pose_ids = sup["pose_ids"]
            pose_map = sup["pose_map"]
            fid = 0 if 0 in pose_map else _nearest_key(0, pose_ids)
            c_T_o = pose_map[fid]
            w_T_o = np.linalg.inv(extrinsics[0]) @ c_T_o
            pts.append(_transform_points(w_T_o, sup["verts_sample"]))

        # deform points from frame 0 only for non-static set
        if not static_only:
            for dobj in deform_objects:
                mesh_ids = dobj["mesh_ids"]
                mf = 0 if 0 in dobj["mesh_map"] else _nearest_key(0, mesh_ids)
                mesh = _mesh_from_path(dobj["mesh_map"][mf])
                verts = np.asarray(mesh.vertices, dtype=np.float32)
                verts = _sample_points(verts, max(1, int(args.max_verts)), rng)
                pts.append(verts)

        if not pts:
            return np.empty((0, 3), dtype=np.float32)
        return np.vstack(pts)

    static_pts = collect_reference_points(static_only=True)
    all_pts_ref = collect_reference_points(static_only=False)
    # Keep plane normal from alignment as source-of-truth to avoid accidental sign flips.

    if args.plane_z in ("minz", "static_minz"):
        pts = static_pts if args.plane_z == "static_minz" and static_pts.shape[0] > 0 else all_pts_ref
        if pts.shape[0] > 0:
            min_dist = float(np.min(pts @ n + d))
            d = d - min_dist

    if all_pts_ref.shape[0] == 0:
        raise RuntimeError("Failed to compute scene bbox for auto thresholds")

    bbox_diag = float(np.linalg.norm(all_pts_ref.max(axis=0) - all_pts_ref.min(axis=0)))
    epsilon = float(args.epsilon) if args.epsilon > 0.0 else 0.002 * bbox_diag
    max_drop = float(args.max_drop) if args.max_drop > 0.0 else 0.02 * bbox_diag
    contact_dist = float(args.contact_dist) if args.contact_dist > 0.0 else 0.03 * bbox_diag
    bottom_percent = min(max(float(args.bottom_percent), 1e-4), 0.5)

    # Main frame loop
    for frame in range(num_frames):
        # Rigid/static support states for this frame (fixed in this script)
        support_states: Dict[str, Dict[str, np.ndarray]] = {}
        for sup in support_objects:
            pose_map = sup["pose_map"]
            pose_ids = sup["pose_ids"]
            pf = frame if frame in pose_map else _nearest_key(frame, pose_ids)
            c_T_o = pose_map[pf]
            w_T_o = np.linalg.inv(extrinsics[frame]) @ c_T_o
            verts_world = _transform_points(w_T_o, sup["verts_sample"])
            contact_world = _transform_points(w_T_o, sup["verts_contact"])
            support_states[sup["name"]] = {
                "verts_world": verts_world,
                "contact_world": contact_world,
            }

        # Deform states for this frame
        deform_states: Dict[str, Dict[str, object]] = {}
        for dobj in deform_objects:
            mesh_ids = dobj["mesh_ids"]
            mesh_f = frame if frame in dobj["mesh_map"] else _nearest_key(frame, mesh_ids)
            mesh_path = dobj["mesh_map"][mesh_f]
            mesh = _mesh_from_path(mesh_path)
            verts_full = np.asarray(mesh.vertices, dtype=np.float32)
            verts_sample = _sample_points(verts_full, max(1, int(args.max_verts)), rng)
            verts_contact = _sample_points(verts_full, max(1, int(args.max_contact_verts)), rng)

            pose_world_map = dobj["pose_world_map"]
            pose_world_ids = dobj["pose_world_ids"]
            pose_f = frame if frame in pose_world_map else _nearest_key(frame, pose_world_ids)
            w_T_o = pose_world_map[pose_f].copy()

            deform_states[dobj["name"]] = {
                "mesh": mesh,
                "verts_full": verts_full,
                "verts_sample": verts_sample,
                "verts_contact": verts_contact,
                "mesh_frame": int(mesh_f),
                "mesh_path": mesh_path,
                "pose_frame": int(pose_f),
                "pose_world": w_T_o,
                "offset": 0.0,
            }

        # Physics projection iterations
        for _ in range(max(1, int(args.iters))):
            order: List[Tuple[float, str, str]] = []

            for name, state in support_states.items():
                dist = state["verts_world"] @ n + d
                order.append((float(np.min(dist)), "support", name))

            for name, state in deform_states.items():
                verts_curr = state["verts_sample"] + n[None, :] * float(state["offset"])
                dist = verts_curr @ n + d
                order.append((float(np.min(dist)), "deform", name))

            order.sort(key=lambda x: x[0])

            processed: List[Dict[str, object]] = []
            for _, kind, name in order:
                if kind == "support":
                    contact_points = support_states[name]["contact_world"]
                    tree = cKDTree(contact_points) if cKDTree is not None else None
                    processed.append(
                        {
                            "name": name,
                            "contact_points": contact_points,
                            "contact_tree": tree,
                        }
                    )
                    continue

                state = deform_states[name]
                offset = float(state["offset"])
                verts_curr = state["verts_sample"] + n[None, :] * offset
                dist = verts_curr @ n + d

                k = max(1, int(len(dist) * bottom_percent))
                kth = np.partition(dist, k - 1)[k - 1]
                bottom_mask = dist <= kth
                bottom = dist[bottom_mask]
                min_dist = float(np.min(bottom)) if bottom.size > 0 else float(np.min(dist))
                min_pos = float(np.min(dist[dist > epsilon])) if np.any(dist > epsilon) else float("inf")

                if args.contact_objects and np.any(bottom_mask):
                    bottom_pts = verts_curr[bottom_mask]
                    if bottom_pts.shape[0] > 2000:
                        idx = rng.choice(bottom_pts.shape[0], size=2000, replace=False)
                        bottom_pts = bottom_pts[idx]

                    for proc in processed:
                        contact_points = proc["contact_points"]
                        if contact_points.shape[0] == 0:
                            continue
                        closest = _closest_points_from_verts(bottom_pts, contact_points, proc["contact_tree"])
                        delta_vec = bottom_pts - closest
                        dist3 = np.linalg.norm(delta_vec, axis=1)
                        near_mask = dist3 <= contact_dist
                        if not np.any(near_mask):
                            continue
                        s = np.dot(delta_vec[near_mask], n)
                        if s.size == 0:
                            continue
                        min_dist = min(min_dist, float(np.min(s)))
                        pos_mask = s > epsilon
                        if np.any(pos_mask):
                            min_pos = min(min_pos, float(np.min(s[pos_mask])))

                delta = 0.0
                if min_dist < -epsilon:
                    delta = -(min_dist + epsilon)
                elif args.allow_down and min_pos < float("inf"):
                    drop = min_pos - epsilon
                    drop = min(drop, max_drop)
                    delta = -drop

                if abs(delta) > 1e-8:
                    state["offset"] = float(state["offset"] + delta)

                # Add updated deform to processed set
                contact_points = state["verts_contact"] + n[None, :] * float(state["offset"])
                tree = cKDTree(contact_points) if cKDTree is not None else None
                processed.append(
                    {
                        "name": name,
                        "contact_points": contact_points,
                        "contact_tree": tree,
                    }
                )

        # Export frame outputs per deform object
        for dobj in deform_objects:
            name = dobj["name"]
            state = deform_states[name]
            offset = float(state["offset"])

            w_T_o = np.asarray(state["pose_world"], dtype=np.float32).copy()
            w_T_o[:3, 3] = w_T_o[:3, 3] + n * offset
            c_T_o = extrinsics[frame] @ w_T_o

            dobj["poses_world_out"][str(frame)] = w_T_o.astype(np.float32).tolist()
            dobj["poses_cam_out"][str(frame)] = c_T_o.astype(np.float32).tolist()

            out_dir = dobj["root"] / args.deform_output_frames_dir
            out_dir.mkdir(parents=True, exist_ok=True)

            mesh_out = state["mesh"].copy()
            verts_out = np.asarray(state["verts_full"], dtype=np.float32) + n[None, :] * offset
            mesh_out.vertices = verts_out
            out_path = out_dir / f"frame_{frame:06d}.obj"
            mesh_out.export(out_path)

            dobj["mapping"][str(frame)] = {
                "mesh_frame": int(state["mesh_frame"]),
                "mesh_path": str(state["mesh_path"]),
                "pose_frame": int(state["pose_frame"]),
                "normal_offset": float(offset),
                "output": str(out_path),
            }

    # Persist per-object outputs
    for dobj in deform_objects:
        root = dobj["root"]
        cam_path = root / args.deform_output_pose_name
        world_path = root / args.deform_output_world_name
        mapping_path = root / args.mapping_name

        cam_path.write_text(json.dumps(dobj["poses_cam_out"], indent=2))
        world_path.write_text(json.dumps(dobj["poses_world_out"], indent=2))

        mapping_payload = {
            "input_mesh_dir": str(root / args.deform_frames_dir),
            "output_mesh_dir": str(root / args.deform_output_frames_dir),
            "plane_normal": n.tolist(),
            "plane_d": float(d),
            "epsilon": float(epsilon),
            "max_drop": float(max_drop),
            "contact_dist": float(contact_dist),
            "frames": dobj["mapping"],
        }
        mapping_path.write_text(json.dumps(mapping_payload, indent=2))

        print(f"[OK] {dobj['name']}: {cam_path}")
        print(f"[OK] {dobj['name']}: {root / args.deform_output_frames_dir}")

    print(
        f"[Plane] n={n.tolist()} d={d:.6f} eps={epsilon:.6f} max_drop={max_drop:.6f} contact_dist={contact_dist:.6f}"
    )


if __name__ == "__main__":
    main()
