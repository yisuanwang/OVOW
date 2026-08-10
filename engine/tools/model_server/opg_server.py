#!/usr/bin/env python3
"""opg 常驻模型服务:启动时把全部 opg ckpt 载入一次,之后跨视频/跨 step 复用。

服务的 op:
  - "deform": 进程内调 deform_pose_pipeline.run_deform(args)(args.argv = 原 CLI 参数列表)
  - "step6" : 进程内调 pipeline.run_pipeline(config)  (静态/刚体重建)
  - "shutdown"

载入一次的模型:pipeline_core(Hi3DGen/TRELLIS/深度/tracker)、RoMaV2(INPROC)、FoundationPose(FP_RESIDENT)。
跑在 opg env:
  @OPG_PY@ tools/model_server/opg_server.py --queue <dir>
"""
import argparse
import os
import sys
from pathlib import Path

# 默认按 uplegacy 优化链路:romav2 + 零迭代 + 进程内常驻
os.environ.setdefault("OPG_MATCHER", "romav2")
os.environ.setdefault("OPG_SCALE_REFINE_ITERS", "0")
os.environ.setdefault("OPG_ROMAV2_INPROC", "1")
os.environ.setdefault("OPG_FP_RESIDENT", "1")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

_REPO = Path(__file__).resolve().parents[2]   # OnePoseviaGen
for p in (str(_REPO), str(_REPO / "oneposeviagen" / "fpose"),
          str(_REPO / "tools"), str(_REPO / "tools" / "model_server")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ipc  # noqa: E402  (tools/model_server 在 path 上)


def _warm_models():
    """一次性加载所有 opg ckpt。"""
    print("[opg-server] 加载 opg 核心模型(Hi3DGen/TRELLIS/深度/tracker)...", flush=True)
    import pipeline_core  # noqa: F401  导入即触发 "Initializing core models"
    print("[opg-server] 预热 RoMaV2(INPROC)+ FoundationPose(resident)...", flush=True)
    try:
        from oneposeviagen.locate.match_pairs import _ensure_romav2_inproc
        _ensure_romav2_inproc()
    except Exception as e:  # noqa: BLE001
        print(f"[opg-server] romav2 预热跳过: {e}", flush=True)
    try:
        from fpose.estimater import get_cached_scorer, get_cached_refiner, get_cached_glctx
        get_cached_scorer(); get_cached_refiner(); get_cached_glctx()
    except Exception as e:  # noqa: BLE001
        print(f"[opg-server] FoundationPose 预热跳过: {e}", flush=True)
    print("[opg-server] 全部 ckpt 载入完成。", flush=True)


def _handle_deform(args):
    import deform_pose_pipeline as dpp
    argv = args["argv"]
    old = sys.argv
    try:
        sys.argv = ["deform_pose_pipeline.py"] + list(argv)
        ns = dpp.parse_args()
        dpp.run_deform(ns)
    finally:
        sys.argv = old
    return {"object": args.get("object_name", "")}


def _handle_step6(args):
    import pipeline as pl
    cfg = pl.load_pipeline_config(Path(args["config"]))
    run_root = pl.run_pipeline(cfg, continue_on_object_error=True)
    return {"run_dir": str(run_root)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True, help="请求队列目录")
    args = ap.parse_args()
    handlers = {"deform": _handle_deform, "step6": _handle_step6}
    ipc.server_loop(args.queue, handlers, on_start=_warm_models)


if __name__ == "__main__":
    main()
