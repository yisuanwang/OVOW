#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shlex
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh
from pygltflib import (
    Accessor,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Asset,
    Buffer,
    BufferView,
    GLTF2,
    Image,
    Material,
    Mesh,
    Node,
    PbrMetallicRoughness,
    Primitive,
    Scene,
    Sampler,
    Texture,
    TextureInfo,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export deform OBJ mesh sequence as a single GLB morph-target animation."
    )
    parser.add_argument("--mesh-dir", type=Path, required=True, help="Directory containing frame_*.obj")
    parser.add_argument("--output", type=Path, required=True, help="Output GLB path")
    parser.add_argument("--object-name", type=str, default="deform_object", help="Object/node name in GLB")
    parser.add_argument("--frame-glob", type=str, default="frame_*.obj", help="Glob pattern for mesh frames")
    parser.add_argument("--fps", type=float, default=10.0, help="Animation FPS")
    parser.add_argument(
        "--coord",
        type=str,
        default="blender_noflip",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help="Coordinate conversion from OpenCV world",
    )
    parser.add_argument("--alignment", type=Path, default=None, help="Optional alignment json with 4x4 T")
    parser.add_argument(
        "--uv-template-obj",
        type=Path,
        default=None,
        help=(
            "Optional OBJ used as UV source (and topology reference). "
            "Use this to lock deform UV to upstream source asset."
        ),
    )
    parser.add_argument(
        "--texture-path",
        type=Path,
        default=None,
        help="Optional explicit texture path (overrides auto texture guessing).",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional summary json path (default: <output>.summary.json)",
    )
    parser.add_argument(
        "--visibility-mask-dir",
        type=Path,
        default=None,
        help="Optional original mask dir; frames without a non-empty mask are hidden in the GLB.",
    )
    parser.add_argument(
        "--visibility-mask-glob",
        type=str,
        default="frame_*.png",
        help="Glob for --visibility-mask-dir (default: frame_*.png).",
    )
    return parser.parse_args()


def _parse_frame_id(path: Path) -> Optional[int]:
    stem = path.stem
    m = re.search(r"(\d+)$", stem)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", stem)
    if m:
        return int(m.group(1))
    return None


def _load_visible_mask_frames(mask_dir: Optional[Path], mask_glob: str) -> Optional[set[int]]:
    if mask_dir is None:
        return None
    mask_dir = mask_dir.resolve()
    if not mask_dir.exists():
        print(f"[Warn] Visibility mask dir missing: {mask_dir}")
        return None
    visible: set[int] = set()
    found = False
    for path in sorted(mask_dir.glob(mask_glob)):
        frame_id = _parse_frame_id(path)
        if frame_id is None:
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        found = True
        if int(np.count_nonzero(mask)) > 0:
            visible.add(frame_id)
    if not found:
        print(f"[Warn] No readable visibility masks in {mask_dir} ({mask_glob})")
        return None
    return visible


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def _mesh_from_path(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=False, maintain_order=True)
    if isinstance(mesh, trimesh.Scene):
        geos = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geos:
            raise RuntimeError(f"No geometry in {path}")
        mesh = trimesh.util.concatenate(geos)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    return mesh


def _load_template_uv_and_faces(template_obj: Path) -> tuple[np.ndarray, np.ndarray]:
    mesh = _mesh_from_path(template_obj)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uv = getattr(mesh.visual, "uv", None)
    if uv is None:
        raise RuntimeError(f"Template OBJ has no UV: {template_obj}")
    uv_arr = np.asarray(uv, dtype=np.float32)
    if uv_arr.ndim != 2 or uv_arr.shape[1] < 2:
        raise RuntimeError(f"Template OBJ UV format invalid: {template_obj}")
    uv_gltf = uv_arr[:, :2].copy()
    # OBJ UV convention differs from glTF; flip V for correct glTF sampling.
    uv_gltf[:, 1] = 1.0 - uv_gltf[:, 1]
    return faces, uv_gltf


def _resolve_obj_index(idx: int, count: int) -> int:
    return (idx - 1) if idx > 0 else (count + idx)


def _load_obj_uv_split_template(
    template_obj: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Build a glTF-ready template that preserves OBJ corner UV semantics.

    OBJ allows one vertex index to map to multiple UV indices across faces.
    glTF uses one UV per vertex index, so we split vertices by (v, vt) pairs.
    Returns:
      - faces_split:       (F, 3) triangle indices over split vertices
      - uv_split_gltf:     (Vsplit, 2) UV array (V already flipped for glTF)
      - split_to_orig_v:   (Vsplit,) map split vertex -> original vertex index
      - faces_orig_v:      (F, 3) original vertex indices per triangle corner
      - num_v:             original OBJ vertex count
      - num_vt:            original OBJ texcoord count
    """
    lines = template_obj.read_text(encoding="utf-8", errors="ignore").splitlines()

    vt_list: List[Tuple[float, float]] = []
    num_v = 0
    pair_to_split: Dict[Tuple[int, int], int] = {}
    split_to_orig_v: List[int] = []
    uv_split: List[Tuple[float, float]] = []
    faces_split: List[List[int]] = []
    faces_orig_v: List[List[int]] = []

    for ln, line in enumerate(lines, start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("v "):
            num_v += 1
            continue
        if s.startswith("vt "):
            toks = s.split()
            if len(toks) < 3:
                raise RuntimeError(f"Invalid vt line at {template_obj}:{ln}")
            u = float(toks[1])
            v = float(toks[2])
            vt_list.append((u, v))
            continue
        if not s.startswith("f "):
            continue

        corners: List[Tuple[int, int]] = []
        for tok in s.split()[1:]:
            parts = tok.split("/")
            if len(parts) < 2 or not parts[0] or not parts[1]:
                raise RuntimeError(
                    f"Template OBJ must contain v/vt on faces for UV-preserving export: {template_obj}:{ln}"
                )
            v_idx = _resolve_obj_index(int(parts[0]), num_v)
            vt_idx = _resolve_obj_index(int(parts[1]), len(vt_list))
            if v_idx < 0 or v_idx >= num_v:
                raise RuntimeError(f"Invalid vertex index at {template_obj}:{ln}")
            if vt_idx < 0 or vt_idx >= len(vt_list):
                raise RuntimeError(f"Invalid texcoord index at {template_obj}:{ln}")
            corners.append((v_idx, vt_idx))

        if len(corners) < 3:
            continue
        # Fan triangulation for n-gon faces.
        for i in range(1, len(corners) - 1):
            tri = (corners[0], corners[i], corners[i + 1])
            tri_split: List[int] = []
            tri_orig: List[int] = []
            for v_idx, vt_idx in tri:
                key = (v_idx, vt_idx)
                split_idx = pair_to_split.get(key)
                if split_idx is None:
                    split_idx = len(split_to_orig_v)
                    pair_to_split[key] = split_idx
                    split_to_orig_v.append(v_idx)
                    uv_split.append(vt_list[vt_idx])
                tri_split.append(split_idx)
                tri_orig.append(v_idx)
            faces_split.append(tri_split)
            faces_orig_v.append(tri_orig)

    if not faces_split or not split_to_orig_v:
        raise RuntimeError(f"Failed to build UV split template from {template_obj}")

    uv_split_arr = np.asarray(uv_split, dtype=np.float32)
    uv_split_arr[:, 1] = 1.0 - uv_split_arr[:, 1]
    return (
        np.asarray(faces_split, dtype=np.int64),
        uv_split_arr,
        np.asarray(split_to_orig_v, dtype=np.int64),
        np.asarray(faces_orig_v, dtype=np.int64),
        int(num_v),
        int(len(vt_list)),
    )


def _find_obj_texture(mesh_path: Path) -> Optional[Path]:
    try:
        lines = mesh_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None

    mtl_files: List[Path] = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("mtllib "):
            rel = s.split(None, 1)[1].strip()
            p = (mesh_path.parent / rel).resolve()
            if p.exists():
                mtl_files.append(p)

    for mtl in mtl_files:
        try:
            mtl_lines = mtl.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        for line in mtl_lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not s.lower().startswith("map_kd "):
                continue
            try:
                toks = shlex.split(s, comments=False, posix=True)
            except Exception:
                toks = s.split()
            if len(toks) < 2:
                continue
            tex = (mtl.parent / toks[-1]).resolve()
            if tex.exists():
                return tex
    return None


def _guess_deform_texture(mesh_dir: Path, first_mesh_path: Path) -> Optional[Path]:
    candidates: List[Path] = []
    tex = _find_obj_texture(first_mesh_path)
    if tex is not None:
        candidates.append(tex)
    candidates.extend(
        [
        mesh_dir / "material_0.png",
        mesh_dir / "material.png",
        mesh_dir.parent / "material_0.png",
        mesh_dir.parent / "material.png",
        mesh_dir.parent / "mid_files" / "material_0.png",
        mesh_dir.parent / "mid_files" / "material.png",
        mesh_dir.parent / "model" / "material_0.png",
        mesh_dir.parent / "model" / "material.png",
        ]
    )

    uniq: List[Path] = []
    seen = set()
    for p in candidates:
        rp = p.resolve()
        key = str(rp)
        if key in seen or not rp.exists():
            continue
        seen.add(key)
        uniq.append(rp)
    if not uniq:
        return None

    def _score(p: Path) -> tuple[int, int]:
        area = 0
        try:
            from PIL import Image  # type: ignore

            with Image.open(p) as img:
                w, h = img.size
            area = int(w) * int(h)
        except Exception:
            area = 0
        try:
            size = int(p.stat().st_size)
        except Exception:
            size = 0
        return (area, size)

    best = max(uniq, key=_score)
    return best


def _load_alignment(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text())
    T = np.asarray(payload.get("T"), dtype=np.float32)
    if T.shape != (4, 4):
        raise ValueError(f"alignment.T must be 4x4, got {T.shape}")
    return T


def _apply_transform(T: np.ndarray, verts: np.ndarray) -> np.ndarray:
    ones = np.ones((verts.shape[0], 1), dtype=np.float32)
    verts_h = np.concatenate([verts.astype(np.float32), ones], axis=1)
    return (T @ verts_h.T).T[:, :3].astype(np.float32)


def _coord_matrix(coord: str) -> np.ndarray:
    if coord == "raw":
        return np.eye(4, dtype=np.float32)
    if coord == "opengl":
        return np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    if coord == "blender":
        rot_x_neg_90 = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        flip_x = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
        return flip_x @ (rot_x_neg_90 @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32))
    if coord == "blender_noflip":
        rot_x_neg_90 = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return rot_x_neg_90 @ np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    if coord == "blender_zup":
        return np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    return np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)


class BufferBuilder:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.buffer_views: List[BufferView] = []
        self.accessors: List[Accessor] = []

    def _align(self, n: int = 4) -> None:
        pad = (-len(self.buffer)) % n
        if pad:
            self.buffer.extend(b"\x00" * pad)

    def add_array(self, arr: np.ndarray, accessor_type: str, component_type: int) -> int:
        arr = np.ascontiguousarray(arr)
        self._align(4)
        offset = len(self.buffer)
        data = arr.tobytes()
        self.buffer.extend(data)

        bv = BufferView(buffer=0, byteOffset=offset, byteLength=len(data))
        bv_index = len(self.buffer_views)
        self.buffer_views.append(bv)

        if arr.ndim == 1:
            count = int(arr.shape[0])
        else:
            count = int(arr.shape[0])

        acc = Accessor(
            bufferView=bv_index,
            byteOffset=0,
            componentType=component_type,
            count=count,
            type=accessor_type,
            min=None,
            max=None,
        )
        acc_index = len(self.accessors)
        self.accessors.append(acc)
        return acc_index


def main() -> None:
    args = parse_args()

    if not args.mesh_dir.exists():
        raise FileNotFoundError(args.mesh_dir)

    mesh_map: Dict[int, Path] = {}
    for p in sorted(args.mesh_dir.glob(args.frame_glob)):
        fid = _parse_frame_id(p)
        if fid is None:
            continue
        mesh_map[int(fid)] = p
    if not mesh_map:
        raise FileNotFoundError(f"No mesh frames found in {args.mesh_dir} ({args.frame_glob})")

    frame_ids = sorted(mesh_map.keys())
    visible_frames = _load_visible_mask_frames(args.visibility_mask_dir, args.visibility_mask_glob)
    if visible_frames is not None:
        visible_count = sum(1 for frame_id in frame_ids if frame_id in visible_frames)
        if visible_count < len(frame_ids):
            print(
                f"[Info] {args.object_name}: visible in {visible_count}/{len(frame_ids)} mesh frames "
                "from visibility masks"
            )
    align_T = _load_alignment(args.alignment)
    first_mesh_path = mesh_map[frame_ids[0]]

    template_faces: Optional[np.ndarray] = None
    template_uv: Optional[np.ndarray] = None
    template_faces_split: Optional[np.ndarray] = None
    template_uv_split: Optional[np.ndarray] = None
    template_split_to_orig_v: Optional[np.ndarray] = None
    template_faces_orig_v: Optional[np.ndarray] = None
    template_orig_v_count: Optional[int] = None
    use_uv_corner_split = False
    if args.uv_template_obj is not None:
        template_path = args.uv_template_obj.resolve()
        if not template_path.exists():
            raise FileNotFoundError(template_path)
        template_faces, template_uv = _load_template_uv_and_faces(template_path)
        try:
            (
                template_faces_split,
                template_uv_split,
                template_split_to_orig_v,
                template_faces_orig_v,
                template_orig_v_count,
                _,
            ) = _load_obj_uv_split_template(template_path)
            use_uv_corner_split = True
            print(
                f"[Info] {args.object_name}: use UV corner split template "
                f"(orig_v={template_orig_v_count}, split_v={template_uv_split.shape[0]})"
            )
        except Exception as exc:
            print(
                f"[Warn] {args.object_name}: failed UV corner split parse from {template_path}: {exc}. "
                "Fallback to per-vertex UV mapping."
            )

    frames_verts: List[np.ndarray] = []
    frames_normals: List[np.ndarray] = []
    faces_ref: Optional[np.ndarray] = None
    uv_ref: Optional[np.ndarray] = None

    for i, fid in enumerate(frame_ids):
        mesh = _mesh_from_path(mesh_map[fid])
        verts_raw = np.asarray(mesh.vertices, dtype=np.float32)
        faces_raw = np.asarray(mesh.faces, dtype=np.int64)
        uv = getattr(mesh.visual, "uv", None)
        uv_arr: Optional[np.ndarray] = None
        if uv is not None:
            uv_tmp = np.asarray(uv, dtype=np.float32)
            if uv_tmp.ndim == 2 and uv_tmp.shape[0] == verts_raw.shape[0] and uv_tmp.shape[1] >= 2:
                uv_arr = uv_tmp[:, :2].copy()
                # OBJ UV convention differs from glTF; flip V for correct glTF sampling.
                uv_arr[:, 1] = 1.0 - uv_arr[:, 1]

        verts = verts_raw
        faces = faces_raw
        uv_use = uv_arr
        if use_uv_corner_split:
            if (
                template_faces_split is None
                or template_uv_split is None
                or template_split_to_orig_v is None
                or template_faces_orig_v is None
                or template_orig_v_count is None
            ):
                raise RuntimeError("Internal error: UV split template not initialized")
            if verts_raw.shape[0] != template_orig_v_count:
                raise RuntimeError(
                    f"Vertex count mismatch for UV split at frame {fid}: "
                    f"{verts_raw.shape[0]} vs template {template_orig_v_count}"
                )
            if (
                faces_raw.shape != template_faces_orig_v.shape
                or not np.array_equal(faces_raw, template_faces_orig_v)
            ):
                raise RuntimeError(
                    f"Face topology mismatch for UV split at frame {fid}: "
                    f"{mesh_map[fid]} vs template {args.uv_template_obj}"
                )
            verts = verts_raw[template_split_to_orig_v]
            faces = template_faces_split
            uv_use = template_uv_split

        if i == 0:
            faces_ref = faces.copy()
            if use_uv_corner_split and uv_use is not None:
                uv_ref = uv_use.copy()
            elif template_faces is not None and template_uv is not None:
                if faces_ref.shape != template_faces.shape or not np.array_equal(faces_ref, template_faces):
                    raise RuntimeError(
                        "Topology mismatch between mesh frames and --uv-template-obj "
                        f"({mesh_map[fid]} vs {args.uv_template_obj})"
                    )
                if template_uv.shape[0] != verts.shape[0]:
                    raise RuntimeError(
                        f"UV vertex count mismatch: template={template_uv.shape[0]} vs frame={verts.shape[0]}"
                    )
                uv_ref = template_uv.copy()
            elif uv_use is not None:
                uv_ref = uv_use.copy()
        else:
            if verts.shape[0] != frames_verts[0].shape[0]:
                raise RuntimeError(
                    f"Vertex count mismatch at frame {fid}: {verts.shape[0]} vs {frames_verts[0].shape[0]}"
                )
            if faces_ref is None or faces.shape != faces_ref.shape or not np.array_equal(faces, faces_ref):
                raise RuntimeError(f"Topology mismatch at frame {fid}: face indices changed")

        if align_T is not None:
            verts = _apply_transform(align_T, verts)

        # Recompute normals per frame so morph animation shading remains stable.
        frame_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        frame_normals = np.asarray(frame_mesh.vertex_normals, dtype=np.float32)
        if frame_normals.shape != verts.shape:
            frame_normals = np.zeros_like(verts, dtype=np.float32)
            frame_normals[:, 2] = 1.0
        frames_verts.append(verts)
        frames_normals.append(frame_normals)

    assert faces_ref is not None
    base_positions = frames_verts[0]
    faces_u32 = faces_ref.astype(np.uint32).reshape(-1)

    normals = frames_normals[0].astype(np.float32)
    if normals.shape != base_positions.shape:
        normals = np.zeros_like(base_positions, dtype=np.float32)
        normals[:, 2] = 1.0

    builder = BufferBuilder()

    pos_acc = builder.add_array(base_positions.astype(np.float32), "VEC3", 5126)
    nrm_acc = builder.add_array(normals.astype(np.float32), "VEC3", 5126)
    idx_acc = builder.add_array(faces_u32, "SCALAR", 5125)
    uv_acc: Optional[int] = None
    if uv_ref is not None and uv_ref.shape[0] == base_positions.shape[0]:
        uv_acc = builder.add_array(uv_ref.astype(np.float32), "VEC2", 5126)

    targets = []
    for verts, frame_normals in zip(frames_verts, frames_normals):
        delta = (verts - base_positions).astype(np.float32)
        d_acc = builder.add_array(delta, "VEC3", 5126)
        dn = (frame_normals - normals).astype(np.float32)
        dn_acc = builder.add_array(dn, "VEC3", 5126)
        targets.append({"POSITION": d_acc, "NORMAL": dn_acc})

    attrs = {"POSITION": pos_acc, "NORMAL": nrm_acc}
    if uv_acc is not None:
        attrs["TEXCOORD_0"] = uv_acc

    if args.texture_path is not None:
        texture_path = args.texture_path.resolve()
        if not texture_path.exists():
            raise FileNotFoundError(texture_path)
    else:
        texture_path = _guess_deform_texture(args.mesh_dir.resolve(), first_mesh_path.resolve())
    materials = [
        Material(
            name="default",
            pbrMetallicRoughness=PbrMetallicRoughness(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                metallicFactor=0.0,
                roughnessFactor=1.0,
            ),
        )
    ]
    images: List[Image] = []
    textures: List[Texture] = []
    samplers: List[Sampler] = []
    material_index = 0
    if texture_path is not None and uv_acc is not None:
        # Clamp + linear (without mip) reduces visible seam bleeding for atlas textures.
        samplers.append(Sampler(wrapS=33071, wrapT=33071, magFilter=9729, minFilter=9729))
        images.append(Image(uri=str(texture_path.resolve())))
        textures.append(Texture(source=0, sampler=0))
        materials.append(
            Material(
                name=f"tex_{_safe_name(args.object_name)}",
                pbrMetallicRoughness=PbrMetallicRoughness(
                    baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                    metallicFactor=0.0,
                    roughnessFactor=1.0,
                    baseColorTexture=TextureInfo(index=0),
                ),
            )
        )
        material_index = 1

    primitive = Primitive(attributes=attrs, indices=idx_acc, targets=targets, material=material_index)

    num_frames = len(frame_ids)
    num_targets = len(targets)
    if num_targets != num_frames:
        raise RuntimeError("Internal error: num_targets != num_frames")

    mesh_weights0 = np.zeros((num_targets,), dtype=np.float32)
    mesh_weights0[0] = 1.0
    mesh = Mesh(primitives=[primitive], name=_safe_name(args.object_name), weights=mesh_weights0.tolist())

    fps = max(1e-6, float(args.fps))
    times = (np.asarray(frame_ids, dtype=np.float32) - float(frame_ids[0])) / fps
    weights = np.zeros((num_frames, num_targets), dtype=np.float32)
    for i in range(num_frames):
        weights[i, i] = 1.0

    time_acc = builder.add_array(times.astype(np.float32), "SCALAR", 5126)
    weight_acc = builder.add_array(weights.reshape(-1).astype(np.float32), "SCALAR", 5126)

    root = Node(name="root_cv2gl", matrix=_coord_matrix(args.coord).T.flatten().tolist(), children=[1])
    node = Node(name=_safe_name(args.object_name), mesh=0)
    sampler = AnimationSampler(input=time_acc, output=weight_acc, interpolation="STEP")
    channel = AnimationChannel(sampler=0, target=AnimationChannelTarget(node=1, path="weights"))
    anim_samplers = [sampler]
    anim_channels = [channel]
    visibility_hidden_count = 0
    if visible_frames is not None:
        scales = np.asarray(
            [[1.0, 1.0, 1.0] if frame_id in visible_frames else [0.0, 0.0, 0.0] for frame_id in frame_ids],
            dtype=np.float32,
        )
        visibility_hidden_count = int(np.count_nonzero(scales[:, 0] == 0.0))
        if visibility_hidden_count > 0:
            if scales[0, 0] == 0.0:
                node.scale = [0.0, 0.0, 0.0]
            scale_acc = builder.add_array(scales, "VEC3", 5126)
            scale_sampler = AnimationSampler(input=time_acc, output=scale_acc, interpolation="STEP")
            scale_sampler_index = len(anim_samplers)
            anim_samplers.append(scale_sampler)
            anim_channels.append(
                AnimationChannel(
                    sampler=scale_sampler_index,
                    target=AnimationChannelTarget(node=1, path="scale"),
                )
            )
    anim = Animation(samplers=anim_samplers, channels=anim_channels, name=f"{_safe_name(args.object_name)}_morph")

    gltf = GLTF2(asset=Asset(version="2.0"))
    gltf.meshes = [mesh]
    gltf.nodes = [root, node]
    gltf.scenes = [Scene(nodes=[0])]
    gltf.scene = 0
    gltf.materials = materials
    if images:
        gltf.images = images
    if textures:
        gltf.textures = textures
    if samplers:
        gltf.samplers = samplers
    gltf.animations = [anim]
    gltf.bufferViews = builder.buffer_views
    gltf.accessors = builder.accessors
    gltf.buffers = [Buffer(byteLength=len(builder.buffer))]
    gltf.set_binary_blob(bytes(builder.buffer))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(args.output))

    summary = {
        "mesh_dir": str(args.mesh_dir),
        "output": str(args.output),
        "object_name": args.object_name,
        "frame_ids": frame_ids,
        "num_frames": int(num_frames),
        "num_vertices": int(base_positions.shape[0]),
        "num_faces": int(faces_ref.shape[0]),
        "num_morph_targets": int(num_targets),
        "fps": float(args.fps),
        "coord": args.coord,
        "alignment": str(args.alignment) if args.alignment is not None else None,
        "uv_template_obj": str(args.uv_template_obj) if args.uv_template_obj is not None else None,
        "uv_corner_split": bool(use_uv_corner_split),
        "uv_vertices_after_split": int(uv_ref.shape[0]) if uv_ref is not None else 0,
        "texture": str(texture_path) if texture_path is not None else None,
        "visibility_mask_dir": str(args.visibility_mask_dir) if args.visibility_mask_dir is not None else None,
        "visibility_hidden_frames": int(visibility_hidden_count),
    }
    summary_out = args.summary_out or args.output.with_suffix(".summary.json")
    summary_out.write_text(json.dumps(summary, indent=2))
    print(f"[OK] Wrote: {args.output}")
    print(f"[OK] Summary: {summary_out}")


if __name__ == "__main__":
    main()
