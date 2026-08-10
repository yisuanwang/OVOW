#!/usr/bin/env python3
from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Tuple

import numpy as np
from pygltflib import GLTF2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Uniformly scale a GLB animation (prefer scale channels if present).")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument(
        "--bake-geometry",
        action="store_true",
        help="将缩放直接烘焙到网格顶点（POSITION + morph targets），避免后续去掉TRS导致尺度丢失",
    )
    return parser.parse_args()


def _accessor_info(gltf: GLTF2, acc_idx: int) -> Tuple[int, int, int, int]:
    acc = gltf.accessors[acc_idx]
    bv = gltf.bufferViews[acc.bufferView]
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    comp_map = {5126: ("f", 4), 5123: ("H", 2), 5121: ("B", 1)}
    if acc.componentType not in comp_map:
        raise ValueError(f"Unsupported componentType: {acc.componentType}")
    comp_char, comp_size = comp_map[acc.componentType]
    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}.get(acc.type, 1)
    count = acc.count * comps
    return offset, count, comp_size, ord(comp_char.encode("ascii"))


def _dtype_from_component(comp: int):
    if comp == 5126:
        return np.float32
    if comp == 5123:
        return np.uint16
    if comp == 5121:
        return np.uint8
    raise ValueError(f"Unsupported componentType: {comp}")


def _components_for_type(t: str) -> int:
    return {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}.get(t, 1)


def _read_accessor(gltf: GLTF2, blob: bytearray, acc_idx: int, dtype: np.dtype | None = None) -> np.ndarray:
    acc = gltf.accessors[acc_idx]
    if acc.bufferView is None:
        raise ValueError(f"Accessor {acc_idx} has no bufferView")
    bv = gltf.bufferViews[acc.bufferView]
    dtype = dtype or _dtype_from_component(acc.componentType)
    comps = _components_for_type(acc.type)
    count = acc.count
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = bv.byteStride or (np.dtype(dtype).itemsize * comps)
    data = np.zeros((count, comps), dtype=dtype)
    for i in range(count):
        start = offset + i * stride
        data[i] = np.frombuffer(blob, dtype=dtype, count=comps, offset=start)
    return data


def _write_accessor(gltf: GLTF2, blob: bytearray, acc_idx: int, arr: np.ndarray, dtype: np.dtype | None = None) -> None:
    acc = gltf.accessors[acc_idx]
    if acc.bufferView is None:
        raise ValueError(f"Accessor {acc_idx} has no bufferView")
    bv = gltf.bufferViews[acc.bufferView]
    dtype = dtype or _dtype_from_component(acc.componentType)
    comps = _components_for_type(acc.type)
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = bv.byteStride or (np.dtype(dtype).itemsize * comps)
    arr = arr.astype(dtype)
    for i in range(acc.count):
        start = offset + i * stride
        blob[start : start + comps * np.dtype(dtype).itemsize] = arr[i].tobytes()


def _scale_accessor_minmax(acc, scale: float) -> None:
    if acc.min is None and acc.max is None:
        return
    if acc.min is not None:
        mn = np.asarray(acc.min, dtype=np.float32) * scale
        acc.min = mn.tolist()
    if acc.max is not None:
        mx = np.asarray(acc.max, dtype=np.float32) * scale
        acc.max = mx.tolist()
    if scale < 0.0 and acc.min is not None and acc.max is not None:
        # swap to keep min <= max
        mn = np.minimum(acc.min, acc.max)
        mx = np.maximum(acc.min, acc.max)
        acc.min = mn.tolist()
        acc.max = mx.tolist()


def _scale_geometry(gltf: GLTF2, blob: bytearray, scale: float) -> bool:
    scaled = False
    for mesh in gltf.meshes or []:
        for prim in mesh.primitives or []:
            if prim.attributes and prim.attributes.POSITION is not None:
                acc_idx = prim.attributes.POSITION
                acc = gltf.accessors[acc_idx]
                if acc.componentType != 5126:
                    print(f"[Warn] POSITION accessor {acc_idx} not float32, skip scaling.")
                else:
                    pos = _read_accessor(gltf, blob, acc_idx, np.float32)
                    pos = pos * float(scale)
                    _write_accessor(gltf, blob, acc_idx, pos, np.float32)
                    _scale_accessor_minmax(acc, scale)
                    scaled = True
            # Morph targets: scale delta positions
            for target in prim.targets or []:
                if "POSITION" not in target:
                    continue
                acc_idx = target["POSITION"]
                acc = gltf.accessors[acc_idx]
                if acc.componentType != 5126:
                    print(f"[Warn] morph POSITION accessor {acc_idx} not float32, skip scaling.")
                    continue
                dpos = _read_accessor(gltf, blob, acc_idx, np.float32)
                dpos = dpos * float(scale)
                _write_accessor(gltf, blob, acc_idx, dpos, np.float32)
                _scale_accessor_minmax(acc, scale)
                scaled = True
    return scaled


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if abs(args.scale - 1.0) < 1e-6:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(args.input.read_bytes())
        print(f"[Skip] scale ~1.0, copied: {args.output}")
        return

    gltf = GLTF2().load(args.input)
    blob = bytearray(gltf.binary_blob() or b"")

    scaled_any = False
    has_scale_channel = False
    # Prefer scaling existing scale animation channels (constant or animated) unless baking geometry
    for anim in gltf.animations or []:
        if not anim.channels or not anim.samplers:
            continue
        for ch in anim.channels:
            if ch.target and ch.target.path == "scale":
                has_scale_channel = True
                if args.bake_geometry:
                    continue
                sampler = anim.samplers[ch.sampler]
                acc_idx = sampler.output
                # scale channels should be float32
                arr = _read_accessor(gltf, blob, acc_idx, np.float32)
                arr = arr * float(args.scale)
                _write_accessor(gltf, blob, acc_idx, arr, np.float32)
                scaled_any = True

    if args.bake_geometry or not scaled_any:
        # Bake scale into geometry (positions + morph targets).
        scaled_geom = _scale_geometry(gltf, blob, float(args.scale))
        if not scaled_geom and not scaled_any:
            # Fallback: set node scale for mesh nodes
            for n in gltf.nodes or []:
                if n.mesh is None:
                    continue
                if n.scale is None:
                    n.scale = [float(args.scale)] * 3
                else:
                    n.scale = [float(v) * float(args.scale) for v in n.scale]
            print("[Warn] No scale channels/geometry found; applied node.scale instead.")
        elif scaled_geom:
            print("[OK] Scaled geometry (positions + morph targets).")
            if has_scale_channel and args.bake_geometry:
                print("[Info] bake-geometry enabled; scale channels left unchanged.")

    gltf.set_binary_blob(bytes(blob))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gltf.save(args.output)
    print(f"[OK] Wrote: {args.output}")


if __name__ == "__main__":
    main()
