#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_core import process_and_save_rgb  # noqa: E402
from tools.opend4rt_adapter import run_opend4rt_tracker  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test OpenD4RT adapter on a short video clip.")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--depth-grid-size", type=int, default=8)
    parser.add_argument("--track-queries", type=int, default=64)
    parser.add_argument("--camera-grid-size", type=int, default=8)
    parser.add_argument("--camera-queries", type=int, default=64)
    parser.add_argument("--query-chunk-size", type=int, default=64)
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(args.video)
    work_dir = args.work_dir or Path(tempfile.mkdtemp(prefix="opg_d4rt_smoke_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    video_name = args.video.stem
    dst_video = work_dir / f"{video_name}.mp4"
    shutil.copy2(args.video, dst_video)

    process_and_save_rgb(str(dst_video), str(work_dir), int(args.stride))
    rgb_dir = work_dir / "rgb"
    rgb_paths = sorted(rgb_dir.glob("*.jpg"))
    for p in rgb_paths[int(args.frames):]:
        p.unlink()
    if len(sorted(rgb_dir.glob("*.jpg"))) <= 0:
        raise RuntimeError("No smoke RGB frames generated.")

    first = cv2.imread(str(sorted(rgb_dir.glob("*.jpg"))[0]))
    if first is None:
        raise RuntimeError("Failed to read first smoke RGB frame.")
    h, w = first.shape[:2]
    cv2.imwrite(str(work_dir / f"{video_name}.png"), 255 * __import__("numpy").ones((h, w), dtype="uint8"))

    tracker_cfg = {
        "d4rt_query_chunk_size": int(args.query_chunk_size),
        "d4rt_depth_grid_size": int(args.depth_grid_size),
        "d4rt_max_track_queries": int(args.track_queries),
        "d4rt_camera_grid_size": int(args.camera_grid_size),
        "d4rt_max_camera_queries": int(args.camera_queries),
        "d4rt_debug": True,
    }
    depth_paths = run_opend4rt_tracker(
        str(work_dir),
        video_name,
        int(args.grid_size),
        int(args.track_queries),
        1,
        tracker_cfg=tracker_cfg,
    )
    manifest = work_dir / "results" / "opend4rt_manifest.json"
    print(json.dumps({"work_dir": str(work_dir), "depth_frames": len(depth_paths), "manifest": str(manifest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
