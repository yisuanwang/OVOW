#!/usr/bin/env python3
"""
Quick visual + numeric sanity check for alignment between:
  - session rgb frame (e.g., rgb/000000.jpg)
  - session depth (e.g., depth/000000.png)
  - a given mask (e.g., <video_name>.png or per-object masks)

Outputs a side-by-side image:
  [RGB + mask overlay] | [Depth colormap + mask contour] | [Depth edges + mask contour]

Example:
  python OnePoseviaGen/tools/check_alignment.py \
    --session-dir OnePoseviaGen/temp_local/batch_run_xxx/scene_09
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception as exc:  # noqa: BLE001
    raise SystemExit(
        "OpenCV (cv2) is required. Please run with an environment that has opencv-python installed."
    ) from exc


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read rgb image: {path}")
    return img


def _read_depth(path: Path) -> np.ndarray:
    dep = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if dep is None:
        raise FileNotFoundError(f"Failed to read depth image: {path}")
    if dep.ndim != 2:
        raise ValueError(f"Depth must be single-channel, got shape={dep.shape} from {path}")
    return dep


def _read_mask(path: Path) -> np.ndarray:
    msk = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if msk is None:
        raise FileNotFoundError(f"Failed to read mask image: {path}")
    if msk.ndim != 2:
        raise ValueError(f"Mask must be single-channel, got shape={msk.shape} from {path}")
    return msk


def _find_default_mask(session_dir: Path) -> Path:
    # Prefer <video_name>.png where <video_name>.mp4 exists in session root.
    mp4s = sorted([p for p in session_dir.glob("*.mp4") if p.is_file()])
    if len(mp4s) == 1:
        candidate = mp4s[0].with_suffix(".png")
        if candidate.is_file():
            return candidate

    # Otherwise choose the first non-debug root-level *.png.
    cands = sorted(
        [
            p
            for p in session_dir.glob("*.png")
            if p.is_file() and not p.name.startswith("__") and p.name != "__align_check.png"
        ]
    )
    if not cands:
        raise FileNotFoundError(
            f"No suitable root-level mask *.png found in {session_dir}. "
            "Please pass --mask explicitly."
        )
    return cands[0]


def _to_mask_binary(mask: np.ndarray) -> np.ndarray:
    return (mask > 127).astype(np.uint8)


def _mask_contours(mask_bin: np.ndarray):
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def _normalize_depth_for_viz(depth_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      - depth_m: float32 depth in meters
      - depth_8u: uint8 normalized depth for visualization/edge detection
    """
    if depth_raw.dtype == np.uint16:
        depth_m = depth_raw.astype(np.float32) / 1000.0
    else:
        depth_m = depth_raw.astype(np.float32)

    valid = depth_m > 1e-6
    if valid.any():
        vmin, vmax = np.percentile(depth_m[valid], [2, 98]).astype(np.float32)
    else:
        vmin, vmax = np.float32(0.0), np.float32(1.0)

    norm = np.zeros_like(depth_m, dtype=np.float32)
    if valid.any() and float(vmax) > float(vmin):
        norm[valid] = (depth_m[valid] - vmin) / (vmax - vmin)
    norm = np.clip(norm, 0.0, 1.0)
    depth_8u = (norm * 255.0).astype(np.uint8)
    return depth_m, depth_8u


def _edge_overlap_score(mask_bin: np.ndarray, depth_8u: np.ndarray, *, canny1: int, canny2: int) -> float:
    edges = cv2.Canny(depth_8u, canny1, canny2)
    mask_edge = cv2.morphologyEx(mask_bin, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    if not (mask_edge > 0).any():
        return 0.0
    edge_dil = cv2.dilate((edges > 0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
    return float((edge_dil[mask_edge > 0] > 0).mean())


def _make_viz(
    rgb: np.ndarray,
    depth_8u: np.ndarray,
    mask_bin: np.ndarray,
    *,
    canny1: int,
    canny2: int,
) -> np.ndarray:
    contours = _mask_contours(mask_bin)

    # RGB overlay
    rgb_vis = rgb.copy()
    rgb_vis[mask_bin > 0] = (0.6 * rgb_vis[mask_bin > 0] + 0.4 * np.array([0, 255, 0])).astype(
        np.uint8
    )
    cv2.drawContours(rgb_vis, contours, -1, (0, 0, 255), 2)

    # Depth colormap overlay
    dep_vis = cv2.applyColorMap(depth_8u, cv2.COLORMAP_TURBO)
    cv2.drawContours(dep_vis, contours, -1, (255, 255, 255), 2)

    # Depth edges overlay on RGB
    edges = cv2.Canny(depth_8u, canny1, canny2)
    rgb_edges = rgb.copy()
    rgb_edges[edges > 0] = (0, 255, 255)
    cv2.drawContours(rgb_edges, contours, -1, (0, 0, 255), 2)

    return np.hstack([rgb_vis, dep_vis, rgb_edges])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check RGB/depth/mask alignment in a OnePoseviaGen session.")
    p.add_argument("--session-dir", type=Path, required=True, help="Session directory (contains rgb/, depth/).")
    p.add_argument(
        "--rgb",
        type=str,
        default="rgb/000000.jpg",
        help="RGB path relative to session-dir (default: rgb/000000.jpg).",
    )
    p.add_argument(
        "--depth",
        type=str,
        default="depth/000000.png",
        help="Depth path relative to session-dir (default: depth/000000.png).",
    )
    p.add_argument(
        "--mask",
        type=Path,
        default=None,
        help="Mask image path. If omitted, uses the first root-level *.png under session-dir.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output visualization path (default: <session-dir>/__align_check.png).",
    )
    p.add_argument("--canny1", type=int, default=40, help="Canny low threshold (default: 40).")
    p.add_argument("--canny2", type=int, default=120, help="Canny high threshold (default: 120).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    session_dir = args.session_dir.resolve()
    if not session_dir.is_dir():
        raise SystemExit(f"--session-dir is not a directory: {session_dir}")

    rgb_path = (session_dir / args.rgb).resolve()
    depth_path = (session_dir / args.depth).resolve()
    mask_path = args.mask.resolve() if args.mask else _find_default_mask(session_dir)

    rgb = _read_rgb(rgb_path)
    depth_raw = _read_depth(depth_path)
    mask_raw = _read_mask(mask_path)

    H, W = rgb.shape[:2]
    if mask_raw.shape != (H, W):
        mask_raw = cv2.resize(mask_raw, (W, H), interpolation=cv2.INTER_NEAREST)

    mask_bin = _to_mask_binary(mask_raw)
    _, depth_8u = _normalize_depth_for_viz(depth_raw)

    score = _edge_overlap_score(mask_bin, depth_8u, canny1=args.canny1, canny2=args.canny2)
    viz = _make_viz(rgb, depth_8u, mask_bin, canny1=args.canny1, canny2=args.canny2)

    out_path = args.output.resolve() if args.output else (session_dir / "__align_check.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), viz)
    if not ok:
        raise RuntimeError(f"Failed to write output image: {out_path}")

    print(f"rgb:   {rgb_path}  shape={rgb.shape}")
    print(f"depth: {depth_path}  shape={depth_raw.shape} dtype={depth_raw.dtype}")
    print(f"mask:  {mask_path}  resized_to={mask_raw.shape}")
    print(f"edge_overlap_score: {score:.4f}  (higher usually means better alignment)")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
