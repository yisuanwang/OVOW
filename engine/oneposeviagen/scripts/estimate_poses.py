from fpose.estimater import *

import json as _json
from pathlib import Path

from scipy.spatial.transform import Rotation as _Rot


def _load_frame(rgb_path, depth_path, mask_path, mask_inputs):
    color = cv2.imread(rgb_path)
    depth = cv2.imread(depth_path, -1) / 1e3
    mask = cv2.imread(mask_path, -1)
    if len(mask.shape) == 3:
        for c in range(3):
            if mask[..., c].sum() > 0:
                mask = mask[..., c]
                break
    mask = mask.astype(bool)
    if mask_inputs:
        # 强约束：只在 mask 内保留 RGB/Depth，避免多实例相似物体时漂移到 mask 外目标
        color = color.copy()
        color[~mask] = 0
        depth = depth.copy()
        depth[~mask] = 0
    return color, depth, mask


def _smooth_pose_list(poses, window=5):
    """Sliding-window smoothing on SE(3): mean translation + normalized mean quaternion."""
    n = len(poses)
    if n < 3 or window < 3:
        return list(poses)
    ts = np.stack([p[:3, 3] for p in poses])
    quats = _Rot.from_matrix(np.stack([p[:3, :3] for p in poses])).as_quat()
    for i in range(1, n):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]
    half = max(1, int(window) // 2)
    out = []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        t = ts[lo:hi].mean(axis=0)
        q = quats[lo:hi].mean(axis=0)
        norm = np.linalg.norm(q)
        if norm < 1e-8:
            q = quats[i]
            norm = np.linalg.norm(q)
        q = q / norm
        m = np.eye(4)
        m[:3, :3] = _Rot.from_quat(q).as_matrix()
        m[:3, 3] = t
        out.append(m)
    return out


def _pose_mask_bbox_iou(pose, verts, K, mask):
    """Project mesh verts with pose, compare projected bbox vs mask bbox. Returns (iou, center_err_px)."""
    P = (pose[:3, :3] @ verts.T).T + pose[:3, 3]
    z = P[:, 2]
    if (z <= 1e-6).all():
        return 0.0, 1e9
    uv = (K @ P.T).T
    uv = uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0.0, 1e9
    pb = np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])
    mb = np.array([xs.min(), ys.min(), xs.max(), ys.max()])
    ix1, iy1 = max(pb[0], mb[0]), max(pb[1], mb[1])
    ix2, iy2 = min(pb[2], mb[2]), min(pb[3], mb[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
    a2 = max(0.0, (mb[2] - mb[0]) * (mb[3] - mb[1]))
    iou = inter / max(a1 + a2 - inter, 1e-6)
    pc = uv.mean(0)
    mc = np.array([xs.mean(), ys.mean()])
    return float(iou), float(np.linalg.norm(pc - mc))


def estimate_poses(
    npz_path,
    query_image_names,
    query_depth_names,
    query_mask_names,
    query_intrinsics,
    scaled_model_path,
    output_dir,
    debug=0,
    est_refine_iter=5,
    mask_inputs: bool = False,
    anchor_idx: int = None,
    track_refine_iter: int = 3,
    smooth_window: int = 0,
    reinit_jump_frac: float = 0.5,
    quality_gate: bool = True,
    quality_iou_th: float = 0.3,
    min_mask_pix: int = 50,
    pnp_anchor_pose=None,
):
    """Estimate per-frame object poses.

    Register once at the anchor frame, then propagate with track_one()
    forward and backward. Quality gate: per-frame projected-bbox IoU vs
    mask; below-threshold frames are re-registered with mask-gated inputs,
    and frames that still fail (or have no mask) are flagged in
    pose_quality.json next to poses.json. Optional SE(3) smoothing
    (smooth_window>=3) runs on gate-passing frames only.
    """
    debug_dir = output_dir
    mesh = trimesh.load(scaled_model_path, force='mesh')

    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

    scorer = get_cached_scorer()
    refiner = get_cached_refiner()
    glctx = get_cached_glctx()
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer, refiner=refiner, debug_dir=debug_dir, debug=debug, glctx=glctx)

    num_frames = len(query_image_names)
    verts = np.asarray(mesh.vertices)

    mask_areas = []
    for mp in query_mask_names:
        m = cv2.imread(mp, -1)
        mask_areas.append(int((m > 0).sum()) if m is not None else 0)

    if anchor_idx is None or not (0 <= int(anchor_idx) < num_frames) or mask_areas[int(anchor_idx)] <= 0:
        anchor_idx = int(np.argmax(mask_areas))
    anchor_idx = int(anchor_idx)

    jump_th = max(float(reinit_jump_frac) * float(est.diameter), 1e-3)

    poses = [None] * num_frames
    quality = [None] * num_frames

    def _gate(i, pose, color, depth, mask, source):
        """Evaluate pose; retry with mask-gated register if poor. Returns (pose, record)."""
        K = np.array(query_intrinsics[i])
        npix = int(mask.sum())
        if npix < min_mask_pix:
            return pose, {"frame": i, "mask_pix": npix, "status": "no_mask", "source": source,
                          "iou": None, "center_err_px": None}
        iou, cerr = _pose_mask_bbox_iou(pose, verts, K, mask)
        rec = {"frame": i, "mask_pix": npix, "source": source, "iou": round(iou, 3),
               "center_err_px": round(cerr, 1)}
        if not quality_gate or iou >= quality_iou_th:
            rec["status"] = "ok"
            return pose, rec
        # 质量门不过：用 mask 门控输入重新 register
        pl_backup = est.pose_last.clone() if torch.is_tensor(est.pose_last) else est.pose_last
        c2 = color.copy(); c2[~mask] = 0
        d2 = depth.copy(); d2[~mask] = 0
        pose2 = np.asarray(
            est.register(K=K, rgb=c2, depth=d2, ob_mask=mask, iteration=est_refine_iter)
        ).reshape(4, 4)
        iou2, cerr2 = _pose_mask_bbox_iou(pose2, verts, K, mask)
        rec["iou_reregister"] = round(iou2, 3)
        rec["center_err_px_reregister"] = round(cerr2, 1)
        if iou2 >= max(iou, quality_iou_th * 0.5):
            rec["status"] = "reregistered" if iou2 >= quality_iou_th else "low_quality"
            return pose2, rec
        # 重注册更差：回退 track 结果，并恢复 pose_last 以免污染后续帧
        est.pose_last = pl_backup
        rec["status"] = "low_quality"
        return pose, rec

    def _set_pose_last(pose_ext):
        """pose_last 是居中网格坐标系：P_ext = pose_last @ tf_to_center。"""
        tf = est.get_tf_to_centered_mesh()
        tf_inv = torch.linalg.inv(tf)
        est.pose_last = (torch.as_tensor(pose_ext, device='cuda', dtype=torch.float) @ tf_inv)

    def _register_at(i):
        color, depth, mask = _load_frame(
            query_image_names[i], query_depth_names[i], query_mask_names[i], mask_inputs
        )
        K = np.array(query_intrinsics[i])
        pose = np.asarray(
            est.register(K=K, rgb=color, depth=depth, ob_mask=mask, iteration=est_refine_iter)
        ).reshape(4, 4)
        pose, rec = _gate(i, pose, color, depth, mask, source="register_anchor")

        # 锚帧候选对比：scale 恢复阶段的 PnP 位姿（含 FoundationPose refine 后的版本）
        # 与 register 结果同指标打分取优。FP register 对深色/近对称物体易 180° 翻转，
        # PnP 来自纹理匹配点，可在这类失败时兜底。
        if pnp_anchor_pose is not None and mask.sum() >= min_mask_pix:
            fp_backup = est.pose_last.clone() if torch.is_tensor(est.pose_last) else est.pose_last
            cands = []
            pnp_raw = np.asarray(pnp_anchor_pose, dtype=np.float64).reshape(4, 4)
            iou_raw, cerr_raw = _pose_mask_bbox_iou(pnp_raw, verts, K, mask)
            cands.append(("pnp_raw", pnp_raw, iou_raw, cerr_raw))
            try:
                _set_pose_last(pnp_raw)
                pnp_ref = np.asarray(
                    est.track_one(rgb=color, depth=depth, K=K, iteration=est_refine_iter)
                ).reshape(4, 4)
                iou_ref, cerr_ref = _pose_mask_bbox_iou(pnp_ref, verts, K, mask)
                cands.append(("pnp_refined", pnp_ref, iou_ref, cerr_ref))
            except Exception as ex:  # noqa: BLE001
                logging.info(f"pnp candidate refine failed: {ex}")
            rec["pnp_candidates"] = {n: {"iou": round(io, 3), "center_err_px": round(ce, 1)}
                                     for n, _, io, ce in cands}
            best = max(cands, key=lambda c: (c[2], -c[3]))
            # _gate 可能已换成 re-register 的位姿，rec["iou"] 不一定对应当前 pose，直接重算
            cur_iou, _ = _pose_mask_bbox_iou(pose, verts, K, mask)
            # 仅在明显更优时替换，避免噪声抖动
            if best[2] > cur_iou + 0.02:
                pose = best[1]
                rec["source"] = f"anchor_best:{best[0]}"
                rec["iou"], rec["center_err_px"] = round(best[2], 3), round(best[3], 1)
                rec["status"] = "ok" if (not quality_gate or best[2] >= quality_iou_th) else "low_quality"
                _set_pose_last(pose)
            else:
                est.pose_last = fp_backup
        return pose, rec

    def _track_at(i, prev_pose):
        color, depth, mask = _load_frame(
            query_image_names[i], query_depth_names[i], query_mask_names[i], mask_inputs
        )
        K = np.array(query_intrinsics[i])
        pose = np.asarray(
            est.track_one(rgb=color, depth=depth, K=K, iteration=track_refine_iter)
        ).reshape(4, 4)
        if prev_pose is not None and mask.sum() >= min_mask_pix:
            if np.linalg.norm(pose[:3, 3] - prev_pose[:3, 3]) > jump_th:
                pose = np.asarray(
                    est.register(K=K, rgb=color, depth=depth, ob_mask=mask, iteration=est_refine_iter)
                ).reshape(4, 4)
        return _gate(i, pose, color, depth, mask, source="track")

    poses[anchor_idx], quality[anchor_idx] = _register_at(anchor_idx)
    anchor_pose_last = est.pose_last.clone() if torch.is_tensor(est.pose_last) else est.pose_last

    for i in range(anchor_idx + 1, num_frames):
        poses[i], quality[i] = _track_at(i, poses[i - 1])

    if anchor_idx > 0:
        est.pose_last = anchor_pose_last.clone() if torch.is_tensor(anchor_pose_last) else anchor_pose_last
        for i in range(anchor_idx - 1, -1, -1):
            poses[i], quality[i] = _track_at(i, poses[i + 1])

    n_ok = sum(1 for q in quality if q and q["status"] in ("ok", "reregistered"))
    n_rereg = sum(1 for q in quality if q and q["status"] == "reregistered")
    n_bad = sum(1 for q in quality if q and q["status"] == "low_quality")
    n_nomask = sum(1 for q in quality if q and q["status"] == "no_mask")
    logging.info(
        f"pose quality gate: anchor={anchor_idx}, ok={n_ok} (reregistered={n_rereg}), "
        f"low_quality={n_bad}, no_mask={n_nomask}, total={num_frames}"
    )

    if smooth_window and smooth_window >= 3:
        good = [i for i, q in enumerate(quality) if q and q["status"] in ("ok", "reregistered")]
        if len(good) >= 3:
            smoothed_good = _smooth_pose_list([poses[i] for i in good], window=smooth_window)
            for j, i in enumerate(good):
                poses[i] = smoothed_good[j]
    poses = [np.asarray(p).reshape(4, 4) for p in poses]

    quality_path = Path(output_dir).parent / "pose_result" / "pose_quality.json"
    try:
        quality_path.parent.mkdir(parents=True, exist_ok=True)
        quality_path.write_text(_json.dumps({
            "anchor_idx": anchor_idx,
            "quality_gate": bool(quality_gate),
            "quality_iou_th": quality_iou_th,
            "smooth_window": int(smooth_window),
            "summary": {"ok": n_ok, "reregistered": n_rereg, "low_quality": n_bad, "no_mask": n_nomask},
            "frames": quality,
        }, indent=2))
    except Exception as ex:  # noqa: BLE001
        logging.info(f"failed to write pose_quality.json: {ex}")

    # 重绘可视化
    rgbs = []
    depths = []
    for frame_id in range(num_frames):
        color = cv2.imread(query_image_names[frame_id])
        depth = cv2.imread(query_depth_names[frame_id], -1) / 1e3
        K = np.array(query_intrinsics[frame_id])
        center_pose = poses[frame_id] @ np.linalg.inv(to_origin)
        rgb_vis, dep_vis = draw_posed_3d_box_with_depth(K, img=color, depth=depth, ob_in_cam=center_pose, bbox=bbox)
        rgb_new, dep_new = draw_xyz_axis_with_depth(rgb_vis, depth=dep_vis, ob_in_cam=center_pose, scale=0.3, K=K, thickness=3, transparency=0, is_input_rgb=True)
        st = quality[frame_id]["status"] if quality[frame_id] else "?"
        if st in ("low_quality", "no_mask"):
            rgb_new = np.ascontiguousarray(rgb_new)
            cv2.putText(rgb_new, st, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        rgb_new = np.transpose(rgb_new, (2, 0, 1))/255
        rgbs.append(rgb_new)
        depths.append(dep_new)

    data = dict(np.load(npz_path))
    # 替换指定字段
    data['depths'] = depths
    data['video'] = rgbs
    np.savez(npz_path, **data)
    return poses  # Return the list of estimated poses for each image
