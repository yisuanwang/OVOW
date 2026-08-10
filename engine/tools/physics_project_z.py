#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

try:
    from scipy.spatial import cKDTree  # type: ignore
except Exception:
    cKDTree = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project poses to table plane with Z-only correction.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Run dir, e.g. .../video_pipeline_xxx/V1")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON for categories")
    parser.add_argument("--alignment", type=Path, required=True, help="alignment_plane.json with plane and T")
    parser.add_argument(
        "--output-name",
        type=str,
        default="poses_physics.json",
        help="Output pose filename under pose_result/",
    )
    parser.add_argument(
        "--plane-z",
        type=str,
        default="zero",
        choices=("zero", "minz", "static_minz"),
        help="Plane offset: zero=original, minz=all objects min, static_minz=static objects min",
    )
    parser.add_argument("--use-locked-static", action="store_true", help="Use poses_locked.json for static input")
    parser.add_argument("--bottom-percent", type=float, default=0.03, help="Bottom vertex fraction for contact")
    parser.add_argument("--epsilon", type=float, default=0.0, help="Contact tolerance; <=0 uses auto")
    parser.add_argument(
        "--max-drop",
        type=float,
        default=0.0,
        help="Max downward correction; <=0 uses auto (2% scene diag)",
    )
    parser.add_argument(
        "--contact-objects",
        action="store_true",
        help="Enable object-object contact using nearest surface distance",
    )
    parser.add_argument(
        "--contact-dist",
        type=float,
        default=0.0,
        help="Max 3D distance to treat as contact; <=0 uses auto (3% scene diag)",
    )
    parser.add_argument(
        "--targets",
        type=str,
        default="all",
        choices=("all", "dynamic", "static"),
        help="Which objects to adjust",
    )
    parser.add_argument("--max-verts", type=int, default=20000, help="Max vertices sampled per object")
    parser.add_argument("--max-contact-verts", type=int, default=2000, help="Max vertices for contact queries")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--allow-down", action="store_true", help="Allow downward settle within max-drop")
    parser.add_argument("--iters", type=int, default=1, help="Contact projection iterations per frame")
    return parser.parse_args()


def _pick_mesh_path(obj_dir: Path) -> Path:
    candidates: List[Path] = []
    candidates.append(obj_dir / "mid_files" / "scaled_mesh.obj")
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"No mesh found in {obj_dir}")


def _load_pose_json(obj_dir: Path, use_locked: bool) -> Path:
    pose_dir = obj_dir / "pose_result"
    locked = pose_dir / "poses_locked.json"
    default = pose_dir / "poses.json"
    if use_locked and locked.exists():
        return locked
    if default.exists():
        return default
    raise FileNotFoundError(f"No poses.json under {pose_dir}")


def _load_pose_map(pose_json: Path) -> Dict[int, np.ndarray]:
    data = json.loads(pose_json.read_text())
    pose_map: Dict[int, np.ndarray] = {}
    for k, v in data.items():
        try:
            idx = int(k)
        except Exception:
            continue
        pose_map[idx] = np.asarray(v, dtype=np.float32)
    return pose_map


def _nearest_pose(frame: int, pose_map: Dict[int, np.ndarray], frames: List[int]) -> np.ndarray:
    if frame in pose_map:
        return pose_map[frame]
    nearest = min(frames, key=lambda x: abs(x - frame))
    return pose_map[nearest]


def _transform_points(T: np.ndarray, verts: np.ndarray) -> np.ndarray:
    ones = np.ones((verts.shape[0], 1), dtype=np.float32)
    verts_h = np.concatenate([verts, ones], axis=1)
    return (T @ verts_h.T).T[:, :3]


def _closest_points_from_verts(
    points: np.ndarray, verts: np.ndarray, tree: "cKDTree | None", chunk: int = 256
) -> np.ndarray:
    if points.shape[0] == 0:
        return points
    if tree is not None:
        _, idx = tree.query(points, k=1)
        return verts[idx]
    # brute-force fallback
    out = []
    for i in range(0, points.shape[0], chunk):
        p = points[i : i + chunk]
        diff = p[:, None, :] - verts[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        idx = np.argmin(d2, axis=1)
        out.append(verts[idx])
    return np.vstack(out)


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

    align = json.loads(align_path.read_text())
    plane = np.asarray(align["plane"], dtype=np.float32)
    n = plane[:3]
    d = float(plane[3])
    n = n / max(1e-8, np.linalg.norm(n))

    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)
    data = np.load(result_npz)
    extrinsics = data["extrinsics"]  # world->camera
    num_frames = extrinsics.shape[0]

    objects_root = run_dir / "objects"
    objects = []
    for obj_dir in sorted([d for d in objects_root.iterdir() if d.is_dir()]):
        name = obj_dir.name
        if name not in categories:
            # Ignore helper folders (e.g. objects/fluxoutput) that are not real scene objects.
            print(f"[Warn] Skip unknown object dir not in config: {name}")
            continue
        category = categories.get(name, "")
        pose_json = _load_pose_json(obj_dir, use_locked=(args.use_locked_static and category == "static"))
        pose_map = _load_pose_map(pose_json)
        if not pose_map:
            continue
        mesh_path = _pick_mesh_path(obj_dir)
        mesh = trimesh.load(mesh_path, force="mesh")
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        if verts.shape[0] > args.max_verts:
            idx = rng.choice(verts.shape[0], size=args.max_verts, replace=False)
            verts = verts[idx]
        frame_ids = sorted(pose_map.keys())
        verts_contact = verts
        if verts_contact.shape[0] > args.max_contact_verts:
            idx2 = rng.choice(verts_contact.shape[0], size=args.max_contact_verts, replace=False)
            verts_contact = verts_contact[idx2]
        tree = cKDTree(verts_contact) if cKDTree is not None else None
        objects.append(
            {
                "name": name,
                "category": category,
                "pose_map": pose_map,
                "frame_ids": frame_ids,
                "verts": verts,
                "contact_verts": verts_contact,
                "contact_tree": tree,
            }
        )

    if not objects:
        raise RuntimeError("No objects found for physics projection")

    # Orient plane normal so most static points are above
    def collect_world_points(filter_static: bool) -> np.ndarray:
        pts = []
        for obj in objects:
            if filter_static and obj["name"] not in static_names:
                continue
            pose = _nearest_pose(0, obj["pose_map"], obj["frame_ids"])
            w_T_o = np.linalg.inv(extrinsics[0]) @ pose
            pts.append(_transform_points(w_T_o, obj["verts"]))
        if not pts:
            return np.empty((0, 3), dtype=np.float32)
        return np.vstack(pts)

    static_pts = collect_world_points(True)
    # Keep plane normal from alignment as source-of-truth to avoid accidental sign flips.

    # Adjust plane offset
    if args.plane_z in ("minz", "static_minz"):
        pts = static_pts if args.plane_z == "static_minz" and static_pts.shape[0] > 0 else collect_world_points(False)
        if pts.shape[0] > 0:
            min_dist = float(np.min(pts @ n + d))
            d = d - min_dist

    # Auto epsilon and max_drop
    all_pts = collect_world_points(False)
    if all_pts.shape[0] == 0:
        raise RuntimeError("Failed to compute scene bbox for auto thresholds")
    bbox_diag = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)))
    epsilon = args.epsilon if args.epsilon > 0.0 else 0.002 * bbox_diag
    max_drop = args.max_drop if args.max_drop > 0.0 else 0.02 * bbox_diag
    contact_dist = args.contact_dist if args.contact_dist > 0.0 else 0.03 * bbox_diag

    bottom_percent = min(max(args.bottom_percent, 1e-4), 0.5)

    def _is_target(obj: Dict[str, object]) -> bool:
        if args.targets == "all":
            return True
        if args.targets == "dynamic":
            return obj["category"] != "static"
        if args.targets == "static":
            return obj["category"] == "static"
        return True

    pose_out: Dict[str, Dict[str, List[List[float]]]] = {obj["name"]: {} for obj in objects}

    for f in range(num_frames):
        # initialize world transforms
        w_T: Dict[str, np.ndarray] = {}
        for obj in objects:
            pose = _nearest_pose(f, obj["pose_map"], obj["frame_ids"])
            w_T[obj["name"]] = np.linalg.inv(extrinsics[f]) @ pose

        iters = max(1, int(args.iters))
        for _ in range(iters):
            # order by current bottom distance to plane (lower first)
            order = []
            for obj in objects:
                verts_w = _transform_points(w_T[obj["name"]], obj["verts"])
                dist = verts_w @ n + d
                order.append((float(np.min(dist)), obj))
            order.sort(key=lambda x: x[0])

            processed = set()
            for _, obj in order:
                name = obj["name"]
                if not _is_target(obj):
                    processed.add(name)
                    continue

                w_T_o = w_T[name]
                verts_w = _transform_points(w_T_o, obj["verts"])
                dist = verts_w @ n + d

                k = max(1, int(len(dist) * bottom_percent))
                kth = np.partition(dist, k - 1)[k - 1]
                bottom_mask = dist <= kth
                bottom = dist[bottom_mask]
                min_dist = float(np.min(bottom)) if bottom.size > 0 else float(np.min(dist))

                min_pos = float(np.min(dist[dist > epsilon])) if np.any(dist > epsilon) else float("inf")

                if args.contact_objects and np.any(bottom_mask):
                    bottom_pts = verts_w[bottom_mask]
                    if bottom_pts.shape[0] > 0:
                        if bottom_pts.shape[0] > 2000:
                            idx = rng.choice(bottom_pts.shape[0], size=2000, replace=False)
                            bottom_pts = bottom_pts[idx]
                        for other in objects:
                            if other["name"] == name:
                                continue
                            if other["name"] not in processed:
                                continue
                            w_T_b = w_T[other["name"]]
                            o_T_w_b = np.linalg.inv(w_T_b)
                            pts_b = _transform_points(o_T_w_b, bottom_pts)
                            closest_b = _closest_points_from_verts(
                                pts_b, other["contact_verts"], other["contact_tree"]
                            )
                            closest_w = _transform_points(w_T_b, closest_b)
                            delta_vec = bottom_pts - closest_w
                            dist3 = np.linalg.norm(delta_vec, axis=1)
                            near_mask = dist3 <= contact_dist
                            if np.any(near_mask):
                                s = np.dot(delta_vec[near_mask], n)
                                if s.size > 0:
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
                    w_T_o = w_T_o.copy()
                    w_T_o[:3, 3] = w_T_o[:3, 3] + n * delta
                    w_T[name] = w_T_o

                processed.add(name)

        for obj in objects:
            c_T_o = extrinsics[f] @ w_T[obj["name"]]
            pose_out[obj["name"]][str(f)] = c_T_o.astype(np.float32).tolist()

    for obj in objects:
        out_path = run_dir / "objects" / obj["name"] / "pose_result" / args.output_name
        out_path.write_text(json.dumps(pose_out[obj["name"]], indent=2))

    print(f"[OK] Wrote {args.output_name} for {len(objects)} objects.")
    print(
        f"[Plane] n={n.tolist()} d={d:.6f} eps={epsilon:.6f} max_drop={max_drop:.6f} contact_dist={contact_dist:.6f}"
    )


if __name__ == "__main__":
    main()
