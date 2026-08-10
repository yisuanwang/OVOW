#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit tabletop plane from point cloud candidates and static mesh geometry."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Run dir, e.g. .../video_pipeline_xxx/V1")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config JSON for static objects")
    parser.add_argument(
        "--pcd",
        type=Path,
        default=None,
        help="Point cloud path (default: run-dir/scene_point_cloud_frame_all.ply)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output alignment JSON (default: run-dir/alignment_plane.json)",
    )
    parser.add_argument("--static-only", action="store_true", help="Use static objects only for mesh evaluation")
    parser.add_argument("--num-planes", type=int, default=5, help="Number of candidate planes to extract")
    parser.add_argument("--max-iter", type=int, default=2000, help="RANSAC iterations per plane")
    parser.add_argument("--dist-th", type=float, default=0.0, help="RANSAC inlier distance threshold")
    parser.add_argument("--downsample", type=float, default=0.0, help="Voxel size for point cloud downsample")
    parser.add_argument(
        "--bottom-percent",
        type=float,
        default=0.03,
        help="Percent (0-1) of closest mesh points to evaluate plane proximity",
    )
    parser.add_argument(
        "--camera-up-prior",
        type=int,
        default=1,
        choices=(0, 1),
        help="If enabled, prefer plane normal pointing to image-up in camera coords (OpenCV -Y).",
    )
    parser.add_argument(
        "--camera-up-samples",
        type=int,
        default=5,
        help="Number of frames sampled for camera-up prior sign check.",
    )
    parser.add_argument(
        "--gravity-sign-mode",
        type=str,
        default="camera_up",
        choices=("camera_up", "object_region", "auto", "none"),
        help=(
            "How to disambiguate the fitted plane normal sign: "
            "camera_up=legacy image-up prior, object_region=use object masks and the "
            "camera plane perpendicular to the fitted plane, auto=object_region then "
            "fallback to camera_up, none=keep mesh-above sign only."
        ),
    )
    parser.add_argument(
        "--gravity-sign-samples",
        type=int,
        default=5,
        help="Number of frames sampled for object-region gravity sign voting.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    return parser.parse_args()


def _extract_points(obj: trimesh.Trimesh | trimesh.PointCloud | trimesh.Scene) -> np.ndarray:
    if isinstance(obj, trimesh.Scene):
        pts = []
        for geom in obj.geometry.values():
            if hasattr(geom, "vertices"):
                pts.append(np.asarray(geom.vertices))
        if not pts:
            raise ValueError("No vertices found in scene geometry")
        return np.vstack(pts)
    if hasattr(obj, "vertices"):
        return np.asarray(obj.vertices)
    raise ValueError("Unsupported point cloud type")


def _voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if voxel <= 0.0:
        return points
    scaled = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(scaled, axis=0, return_index=True)
    return points[idx]


def _fit_plane_ransac(
    points: np.ndarray, max_iter: int, dist_th: float, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    best_inliers = None
    best_count = -1
    best_plane = None
    n_points = points.shape[0]
    if n_points < 3:
        raise ValueError("Not enough points for plane fitting")

    for _ in range(max_iter):
        ids = rng.choice(n_points, size=3, replace=False)
        p1, p2, p3 = points[ids]
        v1 = p2 - p1
        v2 = p3 - p1
        n = np.cross(v1, v2)
        norm = np.linalg.norm(n)
        if norm < 1e-8:
            continue
        n = n / norm
        d = -float(np.dot(n, p1))
        dist = np.abs(points @ n + d)
        inliers = dist <= dist_th
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_plane = (n, d)
            best_inliers = inliers

    if best_inliers is None or best_plane is None:
        raise RuntimeError("RANSAC failed to find a plane")

    inlier_pts = points[best_inliers]
    if inlier_pts.shape[0] < 3:
        n_ref, d_ref = best_plane
        return np.asarray([*n_ref, d_ref], dtype=np.float32), best_inliers
    centroid = inlier_pts.mean(axis=0)
    cov = np.cov((inlier_pts - centroid).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    n_ref = eigvecs[:, 0]
    n_ref = n_ref / max(1e-8, np.linalg.norm(n_ref))
    if np.dot(n_ref, best_plane[0]) < 0.0:
        n_ref = -n_ref
    d_ref = -float(np.dot(n_ref, centroid))
    return np.asarray([*n_ref, d_ref], dtype=np.float32), best_inliers


def _rotation_to_z(n: np.ndarray) -> np.ndarray:
    n = n / max(1e-8, np.linalg.norm(n))
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if np.allclose(n, target, atol=1e-6):
        return np.eye(3, dtype=np.float32)
    if np.allclose(n, -target, atol=1e-6):
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return _axis_angle_to_matrix(axis, np.pi)
    v = np.cross(n, target)
    s = np.linalg.norm(v)
    c = float(np.dot(n, target))
    vx = _skew(v)
    r = np.eye(3, dtype=np.float32) + vx + (vx @ vx) * ((1.0 - c) / max(1e-8, s * s))
    return r.astype(np.float32)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float32,
    )


def _axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / max(1e-8, np.linalg.norm(axis))
    v = axis * angle
    s = np.sin(angle)
    c = np.cos(angle)
    vx = _skew(axis)
    return np.eye(3, dtype=np.float32) + s * vx + (1.0 - c) * (vx @ vx)


def _pick_mesh_path(obj_dir: Path) -> Path:
    candidates: List[Path] = []
    candidates.append(obj_dir / "mid_files" / "scaled_mesh.obj")
    candidates.extend(sorted((obj_dir / "model" / "middle_file").glob("*_high_mesh.obj")))
    candidates.append(obj_dir / "model" / "model.obj")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"No mesh found in {obj_dir}")


def _load_pose_json(obj_dir: Path) -> Path:
    pose_dir = obj_dir / "pose_result"
    locked = pose_dir / "poses_locked.json"
    default = pose_dir / "poses.json"
    if locked.exists():
        return locked
    if default.exists():
        return default
    raise FileNotFoundError(f"No poses.json under {pose_dir}")


def _load_pose_sequence(pose_json: Path) -> Dict[int, np.ndarray]:
    data = json.loads(pose_json.read_text())
    pose_map: Dict[int, np.ndarray] = {}
    for k, v in data.items():
        try:
            idx = int(k)
        except Exception:
            continue
        pose_map[idx] = np.asarray(v, dtype=np.float32)
    return pose_map


def _collect_static_mesh_points(
    run_dir: Path, config_path: Path, rng: np.random.Generator, max_points_per_obj: int = 20000
) -> np.ndarray:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    static_names = {o["name"] for o in cfg.get("objects", []) if str(o.get("category", "")).lower() == "static"}

    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        raise FileNotFoundError(result_npz)
    data = np.load(result_npz)
    extrinsics = data["extrinsics"]  # world->camera

    points: List[np.ndarray] = []
    objects_root = run_dir / "objects"
    if not objects_root.exists():
        return np.empty((0, 3), dtype=np.float32)

    for obj_dir in sorted([d for d in objects_root.iterdir() if d.is_dir()]):
        if static_names and obj_dir.name not in static_names:
            continue
        try:
            mesh_path = _pick_mesh_path(obj_dir)
            pose_json = _load_pose_json(obj_dir)
        except FileNotFoundError:
            continue

        pose_map = _load_pose_sequence(pose_json)
        if not pose_map:
            continue
        frame_ids = sorted(pose_map.keys())
        frame_id = frame_ids[0]
        pose = pose_map[frame_id]
        if frame_id >= extrinsics.shape[0]:
            frame_id = 0
            pose = pose_map[frame_ids[0]]

        w_T_o = np.linalg.inv(extrinsics[frame_id]) @ pose

        mesh = trimesh.load(mesh_path, force="mesh")
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        if verts.shape[0] > max_points_per_obj:
            idx = rng.choice(verts.shape[0], size=max_points_per_obj, replace=False)
            verts = verts[idx]

        ones = np.ones((verts.shape[0], 1), dtype=np.float32)
        verts_h = np.concatenate([verts, ones], axis=1)
        verts_w = (w_T_o @ verts_h.T).T[:, :3]
        points.append(verts_w)

    if not points:
        return np.empty((0, 3), dtype=np.float32)
    return np.vstack(points)


def _parse_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    for part in reversed(stem.split("_")):
        if part.isdigit():
            return int(part)
    digits = "".join(ch if ch.isdigit() else " " for ch in stem).split()
    if digits:
        return int(digits[-1])
    return None


def _build_mask_frame_map(mask_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for p in sorted(mask_dir.glob("*.png")):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        out[fid] = p
    return out


def _nearest_frame_path(frame_map: Dict[int, Path], frame_id: int) -> Optional[Path]:
    if frame_id in frame_map:
        return frame_map[frame_id]
    if not frame_map:
        return None
    nearest = min(frame_map.keys(), key=lambda x: abs(x - frame_id))
    return frame_map.get(nearest)


def _load_mask_centroid(mask_path: Path) -> Tuple[float, float, int]:
    try:
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    except Exception:
        return 0.0, 0.0, 0
    ys, xs = np.nonzero(mask > 0)
    area = int(xs.size)
    if area <= 0:
        return 0.0, 0.0, 0
    return float(xs.mean()), float(ys.mean()), area


def _load_mask_specs(config_path: Path) -> List[Dict[str, object]]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    out: List[Dict[str, object]] = []
    for obj in payload.get("objects", []):
        name = str(obj.get("name", "")).strip()
        mask_dir_raw = str(obj.get("masks_dir", "")).strip()
        if not name or not mask_dir_raw:
            continue
        mask_dir = Path(mask_dir_raw).resolve()
        if not mask_dir.exists():
            continue
        frame_map = _build_mask_frame_map(mask_dir)
        if not frame_map:
            continue
        out.append({"name": name, "mask_dir": mask_dir, "frame_map": frame_map})
    return out


def _evaluate_plane(
    plane: np.ndarray, mesh_points: np.ndarray, dist_eps: float, near_percent: float
) -> Dict[str, float | np.ndarray]:
    n = plane[:3].astype(np.float32)
    d = float(plane[3])
    dist = mesh_points @ n + d
    if float(np.median(dist)) < 0.0:
        n = -n
        d = -d
        dist = -dist

    ratio_above = float(np.mean(dist >= -dist_eps))
    abs_dist = np.abs(dist)
    k = max(1, int(len(abs_dist) * max(1e-6, near_percent)))
    closest = np.partition(abs_dist, k - 1)[:k]
    median_close = float(np.median(closest))
    return {"n": n, "d": d, "ratio_above": ratio_above, "median_close": median_close}


def _maybe_flip_normal_by_camera_up(
    run_dir: Path, n: np.ndarray, d: float, samples: int
) -> Tuple[np.ndarray, float, Optional[float], bool]:
    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        return n, d, None, False
    data = np.load(result_npz)
    if "extrinsics" not in data:
        return n, d, None, False
    extrinsics = data["extrinsics"]
    if extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4) or extrinsics.shape[0] == 0:
        return n, d, None, False

    num = max(1, min(int(samples), int(extrinsics.shape[0])))
    frame_ids = np.linspace(0, extrinsics.shape[0] - 1, num=num, dtype=np.int32)
    ys: List[float] = []
    for idx in frame_ids:
        r_wc = extrinsics[int(idx), :3, :3]
        n_cam = r_wc @ n
        ys.append(float(n_cam[1]))

    median_y = float(np.median(np.asarray(ys, dtype=np.float32)))
    # OpenCV camera coords: +Y points down in image, so upward normal should have y < 0.
    if median_y > 0.0:
        return -n, -float(d), median_y, True
    return n, d, median_y, False


def _maybe_flip_normal_by_object_region(
    run_dir: Path,
    config_path: Path,
    n: np.ndarray,
    d: float,
    samples: int,
) -> Tuple[np.ndarray, float, Optional[float], int, bool]:
    result_npz = run_dir / "results" / "result.npz"
    if not result_npz.exists():
        return n, d, None, 0, False

    mask_specs = _load_mask_specs(config_path)
    if not mask_specs:
        return n, d, None, 0, False

    data = np.load(result_npz)
    if "extrinsics" not in data or "intrinsics" not in data:
        return n, d, None, 0, False
    extrinsics = data["extrinsics"]
    intrinsics = data["intrinsics"]
    if extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4) or extrinsics.shape[0] == 0:
        return n, d, None, 0, False
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        return n, d, None, 0, False

    num = max(1, min(int(samples), int(extrinsics.shape[0])))
    frame_ids = np.linspace(0, extrinsics.shape[0] - 1, num=num, dtype=np.int32)
    total_score = 0.0
    valid_frames = 0

    for idx in frame_ids:
        frame_id = int(idx)
        try:
            line = np.linalg.inv(intrinsics[frame_id]).T @ (extrinsics[frame_id, :3, :3] @ n)
        except np.linalg.LinAlgError:
            continue
        denom = float(np.linalg.norm(line[:2]))
        if denom <= 1e-8:
            continue
        line = line / denom

        frame_score = 0.0
        frame_weight = 0.0
        for spec in mask_specs:
            frame_map = spec["frame_map"]
            if not isinstance(frame_map, dict):
                continue
            mask_path = _nearest_frame_path(frame_map, frame_id)
            if mask_path is None:
                continue
            cx, cy, area = _load_mask_centroid(mask_path)
            if area <= 0:
                continue
            # Use sqrt(area) so one large support mask does not dominate the vote.
            weight = float(np.sqrt(area))
            signed_side = float(line[0] * cx + line[1] * cy + line[2])
            frame_score += weight * signed_side
            frame_weight += weight
        if frame_weight <= 0.0:
            continue
        total_score += frame_score
        valid_frames += 1

    if valid_frames <= 0:
        return n, d, None, 0, False
    if total_score < 0.0:
        return -n, -float(d), total_score, valid_frames, True
    return n, d, total_score, valid_frames, False


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    if args.pcd is None:
        pcd_path = run_dir / "scene_point_cloud_frame_all.ply"
    else:
        pcd_path = args.pcd.resolve()
    out_path = args.out.resolve() if args.out is not None else run_dir / "alignment_plane.json"

    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not pcd_path.exists():
        raise FileNotFoundError(pcd_path)

    pcd_obj = trimesh.load(pcd_path, force="mesh")
    pcd_points = _extract_points(pcd_obj).astype(np.float32)
    if pcd_points.shape[0] < 3:
        raise ValueError("Point cloud is empty")

    bbox_diag = float(np.linalg.norm(pcd_points.max(axis=0) - pcd_points.min(axis=0)))
    dist_th = args.dist_th if args.dist_th > 0.0 else 0.005 * bbox_diag
    downsample = args.downsample if args.downsample > 0.0 else 0.01 * bbox_diag

    pcd_points = _voxel_downsample(pcd_points, downsample)
    if pcd_points.shape[0] < 3:
        raise ValueError("Point cloud too small after downsample")

    mesh_points = _collect_static_mesh_points(run_dir, config_path, rng) if args.static_only else np.empty((0, 3))

    candidates: List[Dict[str, object]] = []
    remaining = pcd_points
    for i in range(max(1, args.num_planes)):
        if remaining.shape[0] < 3:
            break
        plane, inliers = _fit_plane_ransac(remaining, args.max_iter, dist_th, rng)
        candidates.append({"plane": plane, "inliers": int(inliers.sum())})
        remaining = remaining[~inliers]

    if not candidates:
        raise RuntimeError("No plane candidates found")

    chosen = candidates[0]
    selection_stats: Dict[str, object] = {}
    if mesh_points.shape[0] > 0:
        evals = []
        for idx, cand in enumerate(candidates):
            res = _evaluate_plane(cand["plane"], mesh_points, dist_th, args.bottom_percent)
            evals.append(
                {
                    "idx": idx,
                    "n": np.asarray(res["n"], dtype=np.float32).tolist(),
                    "d": float(res["d"]),
                    "ratio_above": float(res["ratio_above"]),
                    "median_close": float(res["median_close"]),
                    "inliers": int(cand["inliers"]),
                }
            )
        evals.sort(key=lambda x: (-x["ratio_above"], x["median_close"], -x["inliers"]))
        best = evals[0]
        chosen = candidates[int(best["idx"])]
        chosen["plane"] = np.asarray([*best["n"], best["d"]], dtype=np.float32)
        selection_stats = best

    plane = chosen["plane"].astype(np.float32)
    n = plane[:3]
    n = n / max(1e-8, np.linalg.norm(n))
    d = float(plane[3])
    gravity_sign_mode = str(args.gravity_sign_mode).strip().lower()
    gravity_sign_source = "mesh_above"
    gravity_sign_score: Optional[float] = None
    gravity_sign_valid_frames = 0
    gravity_sign_flipped = False
    camera_up_median_y: Optional[float] = None
    camera_up_flipped = False

    if gravity_sign_mode in {"object_region", "auto"}:
        n_new, d_new, gravity_sign_score, gravity_sign_valid_frames, gravity_sign_flipped = (
            _maybe_flip_normal_by_object_region(
                run_dir,
                config_path,
                n,
                d,
                args.gravity_sign_samples,
            )
        )
        if gravity_sign_valid_frames > 0:
            n, d = n_new, d_new
            gravity_sign_source = "object_region"

    if (
        gravity_sign_source == "mesh_above"
        and gravity_sign_mode in {"camera_up", "auto"}
        and int(args.camera_up_prior) == 1
    ):
        n, d, camera_up_median_y, camera_up_flipped = _maybe_flip_normal_by_camera_up(
            run_dir, n, d, args.camera_up_samples
        )
        if camera_up_median_y is not None:
            gravity_sign_source = "camera_up"
            gravity_sign_flipped = bool(camera_up_flipped)

    plane = np.asarray([float(n[0]), float(n[1]), float(n[2]), float(d)], dtype=np.float32)

    r = _rotation_to_z(n)
    n_rot = r @ n
    t = (d * n_rot).astype(np.float32)

    t_mat = np.eye(4, dtype=np.float32)
    t_mat[:3, :3] = r
    t_mat[:3, 3] = t

    out = {
        "plane": plane.tolist(),
        "R": r.tolist(),
        "t": t.tolist(),
        "T": t_mat.tolist(),
        "stats": {
            "bbox_diag": bbox_diag,
            "dist_th": dist_th,
            "downsample": downsample,
            "num_planes": len(candidates),
            "selected_inliers": int(chosen["inliers"]),
            "gravity_sign_mode": gravity_sign_mode,
            "gravity_sign_source": gravity_sign_source,
            "gravity_sign_samples": int(args.gravity_sign_samples),
            "gravity_sign_score": gravity_sign_score,
            "gravity_sign_valid_frames": int(gravity_sign_valid_frames),
            "gravity_sign_flipped": bool(gravity_sign_flipped),
            "camera_up_prior": int(args.camera_up_prior),
            "camera_up_samples": int(args.camera_up_samples),
            "camera_up_median_y": camera_up_median_y,
            "camera_up_flipped": bool(camera_up_flipped),
        },
    }
    if selection_stats:
        out["selection"] = selection_stats

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[OK] Wrote: {out_path}")
    print(f"[Plane] n={plane[:3].tolist()} d={plane[3]:.6f}")
    if selection_stats:
        print(
            f"[Select] ratio_above={selection_stats['ratio_above']:.3f} "
            f"median_close={selection_stats['median_close']:.6f} inliers={selection_stats['inliers']}"
        )


if __name__ == "__main__":
    main()
