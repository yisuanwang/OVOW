#!/usr/bin/env python
"""RoMaV2 dense-matching worker (runs inside the dedicated `romav2` conda env).

One-shot subprocess: loads the model once, matches N render views against one
reference crop, writes per-view pixel-space correspondences to an output npz.

Input npz:
    renders: (N, H, W) or (N, H, W, 3) uint8
    ref:     (H2, W2) or (H2, W2, 3) uint8
Output npz:
    mkpts0_{i}: (M, 2) float32  render-view pixel coords
    mkpts1_{i}: (M, 2) float32  ref pixel coords
    conf_{i}:   (M,)   float32  match confidence (overlap)
    counts:     (N,)   int64    confident-match count per view
"""
import argparse
import sys

import numpy as np


def to_rgb(a):
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    return np.ascontiguousarray(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-matches", type=int, default=2000)
    ap.add_argument("--cert-th", type=float, default=0.3)
    ap.add_argument("--setting", default="precise")
    args = ap.parse_args()

    import torch  # noqa: F401  (import order: torch before romav2)
    from romav2 import RoMaV2

    data = np.load(args.input)
    renders = data["renders"]
    ref_rgb = to_rgb(data["ref"])
    H_B, W_B = ref_rgb.shape[:2]

    model = RoMaV2()
    model.apply_setting(args.setting)

    out = {}
    counts = []
    for i in range(renders.shape[0]):
        render_rgb = to_rgb(renders[i])
        H_A, W_A = render_rgb.shape[:2]
        try:
            with torch.no_grad():
                preds = model.match(render_rgb, ref_rgb)
                matches, conf, _, _ = model.sample(preds, args.num_matches)
                kpts_a, kpts_b = model.to_pixel_coordinates(
                    matches, H_A, W_A, H_B, W_B
                )
            keep = conf > args.cert_th
            kpts_a = kpts_a[keep].cpu().numpy().astype(np.float32)
            kpts_b = kpts_b[keep].cpu().numpy().astype(np.float32)
            conf = conf[keep].cpu().numpy().astype(np.float32)
        except Exception as exc:  # degenerate pair: report empty, keep going
            print(f"[romav2-worker] view {i} failed: {exc}", file=sys.stderr)
            kpts_a = np.zeros((0, 2), np.float32)
            kpts_b = np.zeros((0, 2), np.float32)
            conf = np.zeros((0,), np.float32)
        out[f"mkpts0_{i}"] = kpts_a
        out[f"mkpts1_{i}"] = kpts_b
        out[f"conf_{i}"] = conf
        counts.append(len(kpts_a))

    out["counts"] = np.asarray(counts, np.int64)
    np.savez(args.output, **out)
    print(f"[romav2-worker] done counts={counts}")


if __name__ == "__main__":
    main()
