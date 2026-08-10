#! /usr/bin/env python3
# 渲染视图 <-> 参考图 的特征匹配(scale 恢复 / PnP 关键帧矫正用)。
#
# 匹配器为 RoMaV2(稠密匹配,MIT 许可,third_party/RoMaV2)。
# 历史上曾支持 OPG_MATCHER=superglue(Magic Leap SuperGlue/SuperPoint),
# 但其许可禁止再分发,已从本仓库移除;如需自行对比,请从上游
# https://github.com/magicleap/SuperGluePretrainedNetwork 获取并遵守其许可。
#
# 两种运行模式:
#   - 子进程(默认关闭 inproc 时):romav2 跑在独立 conda env(torch 2.8),
#     通过一次性子进程批量匹配(tools/romav2_match_worker.py)。
#   - 进程内(OPG_ROMAV2_INPROC=1,发布默认):RoMaV2 在 opg 的
#     torch2.4/numpy1.x/py3.11 上直接运行(仅需 nn.Buffer shim),
#     常驻 = 加载一次、跨物体复用,省掉每次调用的子进程冷启动(~35s/次)。

from pathlib import Path
import os
import sys

import numpy as np
import torch

ROMAV2_PYTHON_DEFAULT = "@ROMAV2_PY@"
ROMAV2_WORKER = str(Path(__file__).resolve().parents[2] / "tools" / "romav2_match_worker.py")
ROMAV2_SRC_DEFAULT = "@ROMAV2_DIR@/src"
_ROMAV2_INPROC = {}  # 缓存已加载的模型


def _install_nn_buffer_shim():
    """RoMaV2 用了 torch>=2.6 的 nn.Buffer;在 torch2.4 上补一个等价实现。"""
    import torch.nn as nn
    if hasattr(nn, "Buffer"):
        return

    class Buffer(torch.Tensor):
        def __new__(cls, data=None, *, persistent=True):
            if data is None:
                data = torch.empty(0)
            t = torch.Tensor._make_subclass(cls, data, data.requires_grad)
            t._persistent = persistent
            return t

    nn.Buffer = Buffer
    _orig_setattr = nn.Module.__setattr__

    def _setattr(self, name, value):
        # nn.Buffer 在 torch>=2.6 由 Module.__setattr__ 自动注册为 buffer;这里手动补上
        if isinstance(value, Buffer):
            self.register_buffer(name, torch.as_tensor(value),
                                 persistent=getattr(value, "_persistent", True))
            return
        _orig_setattr(self, name, value)

    nn.Module.__setattr__ = _setattr


def _ensure_romav2_inproc():
    if "model" not in _ROMAV2_INPROC:
        src = os.environ.get("ROMAV2_SRC", ROMAV2_SRC_DEFAULT)
        if src not in sys.path:
            sys.path.insert(0, src)
        _install_nn_buffer_shim()
        from romav2 import RoMaV2  # noqa: WPS433
        model = RoMaV2()
        model.apply_setting(os.environ.get("ROMAV2_SETTING", "precise"))
        _ROMAV2_INPROC["model"] = model
        print("[romav2] in-process model loaded (resident, torch "
              f"{torch.__version__})")
    return _ROMAV2_INPROC["model"]


def _to_gray_array(image):
    import cv2
    if isinstance(image, (str, Path)):
        arr = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise IOError(f"cannot read image: {image}")
        return arr
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _romav2_match_inproc(input_images, ref_image, output_dir, save=True):
    """与 _image_pair_matching_romav2 同契约,但在本进程内匹配(不起子进程)。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    num_matches = int(os.environ.get("ROMAV2_NUM_MATCHES", "2000"))
    cert_th = float(os.environ.get("ROMAV2_CERT_TH", "0.3"))

    model = _ensure_romav2_inproc()

    def _to_rgb(a):
        return np.ascontiguousarray(np.stack([a] * 3, axis=-1) if a.ndim == 2 else a)

    ref_rgb = _to_rgb(_to_gray_array(ref_image))
    H_B, W_B = ref_rgb.shape[:2]
    counts, per_view = [], []
    for im in input_images:
        render_rgb = _to_rgb(_to_gray_array(im))
        H_A, W_A = render_rgb.shape[:2]
        try:
            with torch.no_grad():
                preds = model.match(render_rgb, ref_rgb)
                matches, conf, _, _ = model.sample(preds, num_matches)
                ka, kb = model.to_pixel_coordinates(matches, H_A, W_A, H_B, W_B)
            keep = conf > cert_th
            ka = ka[keep].cpu().numpy().astype(np.float32)
            kb = kb[keep].cpu().numpy().astype(np.float32)
            cf = conf[keep].cpu().numpy().astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            print(f"[romav2-inproc] view failed: {exc}")
            ka = np.zeros((0, 2), np.float32)
            kb = np.zeros((0, 2), np.float32)
            cf = np.zeros((0,), np.float32)
        per_view.append((ka, kb, cf))
        counts.append(len(ka))

    best_pose = int(np.argmax(counts)) if counts else 0
    mk0, mk1, conf = per_view[best_pose]
    print(f"[romav2] (in-proc) per-view confident matches: {counts} -> best view {best_pose}")
    match_result = {
        "keypoints0": mk0.astype(np.float32),
        "keypoints1": mk1.astype(np.float32),
        "matches": np.arange(len(mk0), dtype=np.int64),
        "match_confidence": conf.astype(np.float32),
    }
    if save:
        np.savez(str(output_dir / f"matches_romav2_{best_pose}.npz"), **match_result)
    return best_pose, match_result


def _image_pair_matching_romav2(input_images, ref_image, output_dir, save=True):
    # OPG_ROMAV2_INPROC=1:进程内常驻匹配(加载一次,跨物体复用),省子进程冷启动。
    if os.environ.get("OPG_ROMAV2_INPROC", "0") == "1":
        return _romav2_match_inproc(input_images, ref_image, output_dir, save=save)
    import subprocess
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    renders = np.stack([_to_gray_array(im) for im in input_images])
    ref = _to_gray_array(ref_image)

    in_npz = output_dir / "romav2_worker_input.npz"
    out_npz = output_dir / "romav2_worker_output.npz"
    np.savez(str(in_npz), renders=renders, ref=ref)

    py = os.environ.get("ROMAV2_PYTHON", ROMAV2_PYTHON_DEFAULT)
    cmd = [py, ROMAV2_WORKER, "--input", str(in_npz), "--output", str(out_npz),
           "--num-matches", os.environ.get("ROMAV2_NUM_MATCHES", "2000"),
           "--cert-th", os.environ.get("ROMAV2_CERT_TH", "0.3")]
    print(f"[romav2] launching worker for {len(input_images)} views ...")
    subprocess.run(cmd, check=True, timeout=1800)

    res = np.load(str(out_npz))
    counts = res["counts"]
    best_pose = int(np.argmax(counts))
    mk0 = res[f"mkpts0_{best_pose}"]
    mk1 = res[f"mkpts1_{best_pose}"]
    conf = res[f"conf_{best_pose}"]
    print(f"[romav2] per-view confident matches: {counts.tolist()} -> best view {best_pose}")

    # matches 为 1:1 的索引映射(与下游 kpts1[matches[valid]] 的取法兼容)
    match_result = {
        "keypoints0": mk0.astype(np.float32),
        "keypoints1": mk1.astype(np.float32),
        "matches": np.arange(len(mk0), dtype=np.int64),
        "match_confidence": conf.astype(np.float32),
    }
    if save:
        np.savez(str(output_dir / f"matches_romav2_{best_pose}.npz"), **match_result)
    return best_pose, match_result


@torch.no_grad()
def image_pair_matching(input_images, ref_image, output_dir, save=True,
                        matcher=None, **_legacy_kwargs):
    """渲染候选视图 vs 参考图匹配,返回 (best_view_idx, match_result)。

    match_result: keypoints0/keypoints1/matches/match_confidence,
    其中 matches 为 keypoints0 -> keypoints1 的索引(-1 表示无匹配)。
    **_legacy_kwargs 吸收旧 SuperGlue 时代的调参参数(resize/viz/
    keypoint_threshold/match_threshold 等),对 RoMaV2 无效,静默忽略。
    """
    matcher = (matcher or os.environ.get("OPG_MATCHER", "romav2")).lower()
    if matcher != "romav2":
        raise RuntimeError(
            f"OPG_MATCHER={matcher!r} is not available in this release. "
            "SuperGlue/SuperPoint (Magic Leap) are not redistributable and were "
            "removed; only 'romav2' is bundled. To experiment with SuperGlue, "
            "obtain it from https://github.com/magicleap/SuperGluePretrainedNetwork "
            "under its own license and wire it in locally."
        )
    return _image_pair_matching_romav2(input_images, ref_image, output_dir, save=save)
