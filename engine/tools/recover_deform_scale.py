#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import cv2
import numpy as np

# Import pipeline_core to reuse the exact legacy scale recovery path
import sys

# Ensure fpose is importable without pulling full pipeline_core (which loads large models).
_ROOT = Path(__file__).resolve().parents[1]  # OnePoseviaGen
_FPOSE = _ROOT / "oneposeviagen" / "fpose"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if _FPOSE.exists() and str(_FPOSE) not in sys.path:
    sys.path.insert(0, str(_FPOSE))

from fpose.recover_scale import recover_scale


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recover true scale for deform objects (same as static/rigid legacy path)."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="OPG run dir (video_pipeline_*/<NAME>)")
    parser.add_argument("--mask-summary", type=Path, required=True, help="mask summary json (metadata/*_mask_summary.json)")
    parser.add_argument("--object-name", type=str, required=True, help="deform object name (e.g., rhinoceros_01)")
    parser.add_argument("--ref-mesh", type=Path, required=True, help="reference mesh path (Motion324 ref mesh)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="output directory for scale.json and scaled_ref_mesh.obj",
    )
    parser.add_argument(
        "--anchor-frame",
        type=int,
        default=-1,
        help="optional run-frame index (default: use max aligned mask area)",
    )
    parser.add_argument(
        "--mask-stride",
        type=int,
        default=1,
        help="Mask frame stride relative to run frames (e.g., 3 means run frame f uses mask ~3*f)",
    )
    return parser.parse_args()


def _load_summary(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text())


def _find_mask_dir(summary: Dict[str, object], obj_name: str) -> Path:
    mask_root = Path(str(summary.get("mask_root", "")))
    for obj in summary.get("objects", []):
        if not isinstance(obj, dict):
            continue
        if str(obj.get("name", "")) != obj_name:
            continue
        mdir_raw = str(obj.get("masks_dir", "") or "").strip()
        mdir = Path(mdir_raw) if mdir_raw else Path("")
        if not mdir_raw or mdir_raw == "." or not mdir.exists():
            mdir = mask_root / obj_name
        if not mdir.exists():
            raise FileNotFoundError(f"Mask dir not found for {obj_name}: {mdir}")
        return mdir
    raise ValueError(f"Object {obj_name} not found in mask summary")


def _mask_area(mask_path: Path) -> int:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return 0
    return int((mask > 0).sum())


def _parse_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    if stem.startswith("frame_"):
        stem = stem[len("frame_") :]
    try:
        return int(stem)
    except Exception:
        return None


def _build_mask_map(mask_dir: Path) -> Dict[int, Path]:
    mapping: Dict[int, Path] = {}
    for p in sorted(mask_dir.glob("frame_*.png")):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        mapping[int(fid)] = p
    return mapping


def _pick_nearest_frame(target: int, frames: List[int]) -> int:
    if not frames:
        raise ValueError("Empty frame list")
    return min(frames, key=lambda x: abs(x - target))


def _pick_mask_for_run_frame(
    mask_map: Dict[int, Path],
    mask_ids: List[int],
    run_frame: int,
    mask_stride: int,
) -> Tuple[int, Path]:
    target = int(run_frame * max(1, int(mask_stride)))
    mask_fid = target if target in mask_map else _pick_nearest_frame(target, mask_ids)
    return mask_fid, mask_map[mask_fid]


def _infer_num_run_frames(run_dir: Path) -> int:
    npz = run_dir / "results" / "result.npz"
    if npz.exists():
        with np.load(npz) as data:
            if "video" in data:
                return int(data["video"].shape[0])
    rgb_dir = run_dir / "rgb"
    ids: List[int] = []
    for ext in (".jpg", ".png", ".jpeg"):
        for p in rgb_dir.glob(f"*{ext}"):
            try:
                ids.append(int(p.stem))
            except Exception:
                continue
    if ids:
        return max(ids) + 1
    raise RuntimeError(f"Cannot infer run frame count from {run_dir}")


def _pick_anchor_run_frame(
    run_num_frames: int,
    mask_map: Dict[int, Path],
    mask_ids: List[int],
    mask_stride: int,
    override: int,
) -> int:
    if override is not None and override >= 0:
        return int(max(0, min(run_num_frames - 1, override)))

    best_run = None
    best_area = -1
    for run_f in range(run_num_frames):
        _, mp = _pick_mask_for_run_frame(mask_map, mask_ids, run_f, mask_stride)
        area = _mask_area(mp)
        if area > best_area:
            best_area, best_run = area, run_f
    if best_run is None:
        raise RuntimeError("Failed to pick anchor run frame")
    return int(best_run)


def _load_intrinsic(run_dir: Path, frame_id: int) -> np.ndarray:
    intr_path = run_dir / "intrinsics.json"
    if not intr_path.exists():
        raise FileNotFoundError(intr_path)
    data = json.loads(intr_path.read_text())
    if isinstance(data, dict):
        key = str(frame_id)
        if key not in data:
            # fall back to first key
            key = sorted(data.keys())[0]
        return np.asarray(data[key], dtype=np.float32)
    if isinstance(data, list) and data:
        idx = min(frame_id, len(data) - 1)
        return np.asarray(data[idx], dtype=np.float32)
    raise ValueError("Invalid intrinsics.json format")


def _pick_rgb_path(run_dir: Path, frame_id: int) -> Path:
    rgb_dir = run_dir / "rgb"
    for ext in (".jpg", ".png", ".jpeg"):
        p = rgb_dir / f"{frame_id:06d}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"RGB frame not found: {rgb_dir}/{frame_id:06d}.[jpg|png]")


def _pick_depth_path(run_dir: Path, frame_id: int) -> Path:
    depth_dir = run_dir / "depth"
    p = depth_dir / f"{frame_id:06d}.png"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def run(args) -> None:
    """可进程内调用(复用常驻 romav2/FoundationPose,避免子进程冷加载)。"""
    summary = _load_summary(args.mask_summary)
    mask_dir = _find_mask_dir(summary, args.object_name)
    mask_map = _build_mask_map(mask_dir)
    if not mask_map:
        raise RuntimeError(f"No valid masks found in {mask_dir}")
    mask_ids = sorted(mask_map.keys())
    mask_stride = max(1, int(args.mask_stride))
    run_num_frames = _infer_num_run_frames(args.run_dir)
    anchor_run_frame = _pick_anchor_run_frame(
        run_num_frames=run_num_frames,
        mask_map=mask_map,
        mask_ids=mask_ids,
        mask_stride=mask_stride,
        override=args.anchor_frame,
    )
    anchor_mask_frame, anchor_mask = _pick_mask_for_run_frame(
        mask_map=mask_map,
        mask_ids=mask_ids,
        run_frame=anchor_run_frame,
        mask_stride=mask_stride,
    )

    anchor_rgb = _pick_rgb_path(args.run_dir, anchor_run_frame)
    anchor_depth = _pick_depth_path(args.run_dir, anchor_run_frame)
    intrinsic = _load_intrinsic(args.run_dir, anchor_run_frame)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    intrinsic_path = args.output_dir / "anchor_file"
    intrinsic_path.mkdir(parents=True, exist_ok=True)
    intrinsic_file = intrinsic_path / "intrinsic.txt"
    np.savetxt(intrinsic_file, intrinsic, fmt="%.6f")
    mid_dir = args.output_dir / "mid_files"
    mid_dir.mkdir(parents=True, exist_ok=True)

    # Ensure mask size matches rgb/depth size
    anchor_mask_original = anchor_mask
    mask_path_use = anchor_mask
    rgb_img = cv2.imread(str(anchor_rgb))
    mask_img = cv2.imread(str(anchor_mask), cv2.IMREAD_GRAYSCALE)
    if rgb_img is None or mask_img is None:
        raise RuntimeError("Failed to load anchor rgb or mask.")
    h, w = rgb_img.shape[:2]
    if mask_img.shape[0] != h or mask_img.shape[1] != w:
        mask_resized = cv2.resize(mask_img, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_path_use = mid_dir / "anchor_mask_resized.png"
        cv2.imwrite(str(mask_path_use), mask_resized)
    anchor_mask_used = mask_path_use
    anchor_mask_used_copy = mid_dir / "anchor_mask_used.png"
    if anchor_mask_used.exists():
        shutil.copyfile(anchor_mask_used, anchor_mask_used_copy)

    scaled_mesh, _, scale = recover_scale(
        str(args.ref_mesh),
        str(anchor_depth),
        str(anchor_rgb),
        str(mask_path_use),
        str(intrinsic_file),
        "deform",
        str(mid_dir),
    )
    scaled_mesh_path = mid_dir / "scaled_mesh.obj"
    scaled_mesh.export(scaled_mesh_path)
    scaled_ref = args.output_dir / "scaled_ref_mesh.obj"
    if scaled_mesh_path.exists() and scaled_mesh_path != scaled_ref:
        scaled_ref.write_bytes(scaled_mesh_path.read_bytes())

    # 把最后一轮成功的 PnP 位姿换算到规范 scaled_ref 坐标系，作为锚帧初始位姿保存。
    # PnP 求解时网格已被 recover_scale 逐轮旋转/缩放；用顶点对应的 Kabsch(带尺度) 求出
    # scaled_ref -> PnP求解网格 的相似变换，再与 PnP 刚体位姿复合。
    pnp_npz = mid_dir / "anchor_pose_pnp.npz"
    if pnp_npz.exists():
        try:
            import trimesh as _tm
            data = np.load(str(pnp_npz), allow_pickle=True)
            M = np.asarray(data["M"], dtype=np.float64)
            s_pnp = float(data["scale"])
            mesh_state = str(data["mesh_state"])
            R_pnp = M[:3, :3] / s_pnp
            t_pnp = M[:3, 3] / s_pnp

            def _verts(p):
                m = _tm.load(str(p), force="mesh", process=False, maintain_order=True)
                return np.asarray(m.vertices, dtype=np.float64)

            if mesh_state == "rotated":
                # 多迭代路径：PnP 解的是 rotated_model.obj（已逐轮旋转/缩放）。用 scaled_ref
                # 与该网格的带尺度 Kabsch 求 scaled_ref -> 求解网格 的相似变换，再复合刚体位姿。
                X = _verts(scaled_ref)
                src = mid_dir / "rotated_model.obj"
                Y = _verts(src) if src.exists() else X
                ok = len(X) == len(Y)
                if ok:
                    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
                    U, S, Vt = np.linalg.svd(Yc.T @ Xc)
                    D = np.eye(3)
                    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
                    R_cum = U @ D @ Vt
                    s_rel = float(np.trace(np.diag(S) @ D) / (Xc ** 2).sum())
            else:
                # 零迭代路径（mesh_state='initial'）：PnP 直接解原始 ref_mesh，
                # scaled_ref = s0 * ref_mesh（仅缩放、无旋转），相似变换解析已知：
                # R_cum=I, s_rel=1/s0 -> 等价 static 同款 [R=M[:3,:3]/s | t=M[:3,3]]。
                # 不走 Kabsch：原始 ref_mesh 顶点与 trimesh 处理后的 scaled_ref 顶点数/顺序可能不一致。
                R_cum = np.eye(3)
                s_rel = 1.0 / max(s_pnp, 1e-9)
                ok = True
            if ok:
                T_init = np.eye(4)
                T_init[:3, :3] = R_pnp @ R_cum
                T_init[:3, 3] = t_pnp / max(s_rel, 1e-6)
                out_pose = {
                    "anchor_run_frame": int(anchor_run_frame),
                    "pose_cam": T_init.tolist(),
                    "K_render": np.asarray(data["K"], dtype=np.float64).tolist(),
                    "mesh_state": mesh_state,
                    "s_rel": s_rel,
                    "note": "PnP anchor pose in canonical scaled_ref coords; K is renderer-approx, use for init only",
                }
                (args.output_dir / "pnp_anchor_pose.json").write_text(json.dumps(out_pose, indent=2))
                print(f"[recover-scale] saved PnP anchor init pose (state={mesh_state}, s_rel={s_rel:.3f})")
            else:
                print("[recover-scale] skip PnP anchor pose: vertex count mismatch")
        except Exception as ex:  # noqa: BLE001
            print(f"[recover-scale] skip PnP anchor pose: {ex}")

    out = {
        "object": args.object_name,
        "scale": float(scale),
        "anchor_frame": int(anchor_run_frame),
        "anchor_run_frame": int(anchor_run_frame),
        "anchor_mask_frame": int(anchor_mask_frame),
        "mask_stride": int(mask_stride),
        "anchor_rgb": str(anchor_rgb),
        "anchor_depth": str(anchor_depth),
        "anchor_mask": str(anchor_mask_used),
        "anchor_mask_original": str(anchor_mask_original),
        "anchor_mask_used": str(anchor_mask_used),
        "anchor_mask_used_copy": str(anchor_mask_used_copy),
        "anchor_rgb_shape": [int(h), int(w)],
        "anchor_mask_original_shape": [int(mask_img.shape[0]), int(mask_img.shape[1])],
        "anchor_mask_used_shape": [int(h), int(w)],
        "scaled_mesh": str(scaled_ref if scaled_ref.exists() else scaled_mesh_path),
        "ref_mesh": str(args.ref_mesh),
    }
    (args.output_dir / "scale.json").write_text(json.dumps(out, indent=2))
    print(str(args.output_dir / "scale.json"))


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
