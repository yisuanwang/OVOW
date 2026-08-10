#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
from pygltflib import GLTF2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply inverse Motion324 local transform to animation GLB.")
    parser.add_argument("--input-glb", type=Path, required=True)
    parser.add_argument("--norm-json", type=Path, required=True)
    parser.add_argument("--output-glb", type=Path, required=True)
    return parser.parse_args()


def _dtype_from_component(comp: int):
    if comp == 5126:
        return np.float32
    if comp == 5123:
        return np.uint16
    if comp == 5121:
        return np.uint8
    raise ValueError(f"Unsupported componentType: {comp}")


def _components_for_type(t: str) -> int:
    return {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[t]


def _read_accessor(gltf: GLTF2, acc_idx: int) -> np.ndarray:
    acc = gltf.accessors[acc_idx]
    bv = gltf.bufferViews[acc.bufferView]
    blob = gltf.binary_blob()
    dtype = _dtype_from_component(acc.componentType)
    comps = _components_for_type(acc.type)
    count = acc.count
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = bv.byteStride or (np.dtype(dtype).itemsize * comps)

    data = np.zeros((count, comps), dtype=dtype)
    for i in range(count):
        start = offset + i * stride
        data[i] = np.frombuffer(blob, dtype=dtype, count=comps, offset=start)
    return data


def _write_accessor(gltf: GLTF2, acc_idx: int, arr: np.ndarray) -> None:
    acc = gltf.accessors[acc_idx]
    bv = gltf.bufferViews[acc.bufferView]
    blob = bytearray(gltf.binary_blob() or b"")
    dtype = _dtype_from_component(acc.componentType)
    comps = _components_for_type(acc.type)
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = bv.byteStride or (np.dtype(dtype).itemsize * comps)

    arr = arr.astype(dtype)
    for i in range(acc.count):
        start = offset + i * stride
        blob[start : start + comps * np.dtype(dtype).itemsize] = arr[i].tobytes()

    # Remove min/max to avoid stale bounds
    acc.min = None
    acc.max = None
    gltf.set_binary_blob(bytes(blob))


def _apply_inv_transform(pts: np.ndarray, R: np.ndarray, scale: float, center: np.ndarray, is_delta: bool) -> np.ndarray:
    if pts.size == 0:
        return pts
    out = pts @ R
    out = out * scale
    if not is_delta:
        out = out + center
    return out


def main() -> None:
    args = parse_args()
    if not args.input_glb.exists():
        raise FileNotFoundError(args.input_glb)
    if not args.norm_json.exists():
        raise FileNotFoundError(args.norm_json)

    norm = json.loads(args.norm_json.read_text())
    center = np.asarray(norm["center"], dtype=np.float32)
    scale = float(norm["scale"])
    R_example = np.asarray(norm["R_example"], dtype=np.float32)
    R_out = np.asarray(norm["R_out"], dtype=np.float32)

    # Row-vector convention: v_out = v_in @ R_example.T @ R_out
    # Inverse: v_raw = (v_out @ R_out.T @ R_example) * scale + center
    R = (R_out.T @ R_example).astype(np.float32)

    gltf = GLTF2().load(args.input_glb)

    # Process all meshes/primitives
    for mesh in gltf.meshes or []:
        for prim in mesh.primitives or []:
            if prim.attributes and prim.attributes.POSITION is not None:
                pos = _read_accessor(gltf, prim.attributes.POSITION)
                pos = _apply_inv_transform(pos, R, scale, center, is_delta=False)
                _write_accessor(gltf, prim.attributes.POSITION, pos)
            # normals (optional)
            if prim.attributes and getattr(prim.attributes, "NORMAL", None) is not None:
                nrm = _read_accessor(gltf, prim.attributes.NORMAL)
                nrm = (nrm @ R).astype(np.float32)
                # re-normalize
                nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-8)
                _write_accessor(gltf, prim.attributes.NORMAL, nrm)

            # Morph targets: apply transform to deltas
            for target in prim.targets or []:
                if "POSITION" in target:
                    dpos = _read_accessor(gltf, target["POSITION"])
                    dpos = _apply_inv_transform(dpos, R, scale, center, is_delta=True)
                    _write_accessor(gltf, target["POSITION"], dpos)
                if "NORMAL" in target:
                    dnrm = _read_accessor(gltf, target["NORMAL"])
                    dnrm = (dnrm @ R).astype(np.float32)
                    dnrm = dnrm / (np.linalg.norm(dnrm, axis=1, keepdims=True) + 1e-8)
                    _write_accessor(gltf, target["NORMAL"], dnrm)

    args.output_glb.parent.mkdir(parents=True, exist_ok=True)
    gltf.save(args.output_glb)
    print(f"[OK] Wrote: {args.output_glb}")


if __name__ == "__main__":
    main()
