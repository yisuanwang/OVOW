#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Set, Tuple

import bpy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge a base GLB and deform FBX assets in Blender, then export a single FBX scene."
    )
    parser.add_argument("--base-glb", type=Path, required=True, help="Base scene GLB (typically rigid/static physics).")
    parser.add_argument("--deform-manifest", type=Path, default=None, help="Manifest from pipe_deform_fbx.sh.")
    parser.add_argument("--add-fbx", type=Path, nargs="*", default=None, help="Extra FBX assets to import.")
    parser.add_argument("--output-fbx", type=Path, required=True, help="Merged FBX output.")
    parser.add_argument("--output-blend", type=Path, default=None, help="Optional .blend output for debug.")
    parser.add_argument("--fps", type=float, default=10.0, help="Scene fps.")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return parser.parse_args(argv)


def _set_fps(scene: bpy.types.Scene, fps: float) -> None:
    fps = max(1.0, float(fps))
    fps_int = max(1, int(round(fps)))
    scene.render.fps = fps_int
    scene.render.fps_base = fps_int / fps


def _import_glb(path: Path) -> List[bpy.types.Object]:
    before = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o.name not in before]


def _import_fbx(path: Path) -> List[bpy.types.Object]:
    before = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.fbx(filepath=str(path))
    return [o for o in bpy.data.objects if o.name not in before]


def _collect_from_manifest(path: Path) -> List[Path]:
    payload = json.loads(path.read_text())
    out: List[Path] = []
    for item in payload.get("objects", []):
        p = item.get("output_fbx")
        if isinstance(p, str) and p.strip():
            out.append(Path(p).resolve())
    return out


def _action_frame_range() -> Tuple[int, int]:
    starts: List[float] = []
    ends: List[float] = []
    for action in bpy.data.actions:
        try:
            s = float(action.frame_range[0])
            e = float(action.frame_range[1])
        except Exception:
            continue
        starts.append(s)
        ends.append(e)
    if not starts:
        return 1, 1
    return int(round(min(starts))), int(round(max(ends)))


def _dedup_paths(paths: Iterable[Path]) -> List[Path]:
    out: List[Path] = []
    seen: Set[str] = set()
    for p in paths:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        out.append(Path(rp))
    return out


def main() -> None:
    args = parse_args()
    if not args.base_glb.exists():
        raise FileNotFoundError(args.base_glb)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _set_fps(scene, args.fps)

    imported_base = _import_glb(args.base_glb)

    fbx_paths: List[Path] = []
    if args.deform_manifest is not None:
        if not args.deform_manifest.exists():
            raise FileNotFoundError(args.deform_manifest)
        fbx_paths.extend(_collect_from_manifest(args.deform_manifest))
    if args.add_fbx:
        fbx_paths.extend([p.resolve() for p in args.add_fbx])
    fbx_paths = _dedup_paths(fbx_paths)

    imported_deform: List[bpy.types.Object] = []
    missing: List[str] = []
    for p in fbx_paths:
        if not p.exists():
            missing.append(str(p))
            continue
        imported_deform.extend(_import_fbx(p))

    start, end = _action_frame_range()
    scene.frame_start = start
    scene.frame_end = end
    scene.frame_set(start)

    args.output_fbx.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(
        filepath=str(args.output_fbx),
        use_selection=False,
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_actions=False,
        bake_anim_simplify_factor=0.0,
        path_mode="COPY",
        embed_textures=True,
    )

    if args.output_blend is not None:
        args.output_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output_blend))

    summary = {
        "base_glb": str(args.base_glb.resolve()),
        "deform_manifest": str(args.deform_manifest.resolve()) if args.deform_manifest is not None else None,
        "deform_fbx_count": len(fbx_paths),
        "deform_fbx_missing": missing,
        "output_fbx": str(args.output_fbx.resolve()),
        "output_blend": str(args.output_blend.resolve()) if args.output_blend is not None else None,
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "num_imported_base_objects": len(imported_base),
        "num_imported_deform_objects": len(imported_deform),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

