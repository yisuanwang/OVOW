#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a full-scene GLB by merging rigid/static GLB with deform mesh-sequence animations."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Run dir, e.g. .../video_pipeline_xxx/V0")
    parser.add_argument("--config", type=Path, required=True, help="Pipeline config path")
    parser.add_argument("--output", type=Path, required=True, help="Final merged GLB output path")
    parser.add_argument(
        "--motion-output-root",
        type=Path,
        required=True,
        help="Motion output root, e.g. outputs/motion324_outputs",
    )
    parser.add_argument(
        "--motion-manifest",
        type=Path,
        default=None,
        help="Optional motion manifest path (default: <motion-output-root>/<video_name>/manifest.json)",
    )
    parser.add_argument(
        "--deform-frames-dir",
        type=str,
        default="world_mesh_frames",
        help="Mesh-frame dir name under each deform object",
    )
    parser.add_argument("--alignment", type=Path, default=None, help="Optional alignment_plane.json")
    parser.add_argument(
        "--coord",
        type=str,
        default="blender_zup",
        choices=("gltf", "opengl", "blender", "blender_noflip", "blender_zup", "raw"),
        help="Coordinate conversion for both rigid and deform exports",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Animation FPS")
    parser.add_argument("--blender-bin", type=Path, required=True, help="Blender binary for final merge")
    parser.add_argument("--blender-lib", type=Path, default=None, help="Optional Blender lib path for LD_LIBRARY_PATH")
    parser.add_argument(
        "--base-glb",
        type=Path,
        default=None,
        help="Optional existing rigid/static GLB (skip rigid export when provided)",
    )
    parser.add_argument("--pose-name", type=str, default="", help="Optional pose json name for rigid/static export")
    parser.add_argument("--no-locked-static", action="store_true", help="Disable locked static behavior")
    parser.add_argument("--no-plane", action="store_true", help="Do not add plane in rigid/static base GLB")
    parser.add_argument(
        "--plane-z",
        type=str,
        default="static_minz",
        choices=("static_minz", "zero", "minz"),
        help="Plane mode for rigid/static base GLB",
    )
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary intermediate files")
    return parser.parse_args()


def _run(cmd: List[str], env: dict | None = None) -> None:
    print("[CMD]", " ".join(cmd))
    subprocess.check_call(cmd, env=env)


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def _find_first_existing(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p.resolve()
    return None


def _resolve_cfg_path(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _load_config_mask_info(config_path: Path) -> Tuple[Dict[str, Path], str]:
    payload = json.loads(config_path.read_text())
    base = config_path.parent.resolve()
    mask_glob = str(payload.get("mask_glob", "frame_*.png"))
    mask_dirs: Dict[str, Path] = {}
    for obj in payload.get("objects", []):
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or obj.get("id") or "").strip()
        masks_raw = str(obj.get("masks_dir") or obj.get("masks") or "").strip()
        if name and masks_raw:
            mask_dirs[name] = _resolve_cfg_path(base, masks_raw)
    return mask_dirs, mask_glob


def _resolve_hunyuan_dir(obj_payload: dict) -> Optional[Path]:
    processed_dir = str(obj_payload.get("processed_dir", "")).strip()
    if processed_dir:
        p = Path(processed_dir).resolve() / "Hunyuan_Gen_Input"
        if p.exists():
            return p

    ref_mesh = str(obj_payload.get("ref_mesh", "")).strip()
    if ref_mesh:
        p = Path(ref_mesh).resolve().parent
        if p.exists():
            return p
    return None


def _pick_deform_uv_and_texture_from_source(obj_payload: dict) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Prefer Hunyuan source OBJ+texture for deform material consistency.
    """
    hdir = _resolve_hunyuan_dir(obj_payload)
    if hdir is None:
        return None, None

    uv_obj = _find_first_existing(
        [
            hdir / "000000_hunyuan_original_wo_remap_converted.obj",
            hdir / "000000_hunyuan_original_wo_remap.obj",
            hdir / "000000_hunyuan_original_watertight.obj",
        ]
    )
    if uv_obj is None:
        obj_paths = sorted(hdir.glob("*converted.obj"))
        if obj_paths:
            uv_obj = obj_paths[0].resolve()
        else:
            any_objs = sorted(hdir.glob("*.obj"))
            if any_objs:
                uv_obj = any_objs[0].resolve()

    tex = _find_first_existing(
        [
            hdir / "material_0.png",
            hdir / "material.png",
        ]
    )
    return uv_obj, tex


def main() -> None:
    args = parse_args()

    run_dir = args.run_dir.resolve()
    cfg = args.config.resolve()
    out_glb = args.output.resolve()
    motion_root = args.motion_output_root.resolve()

    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not cfg.exists():
        raise FileNotFoundError(cfg)
    if not args.blender_bin.exists():
        # 允许裸命令名(如默认 blender):按 PATH 解析
        resolved = shutil.which(str(args.blender_bin))
        if resolved is None:
            raise FileNotFoundError(args.blender_bin)
        args.blender_bin = Path(resolved)

    config_mask_dirs, config_mask_glob = _load_config_mask_info(cfg)

    video_name = run_dir.name
    manifest = (
        args.motion_manifest.resolve()
        if args.motion_manifest is not None
        else (motion_root / video_name / "manifest.json")
    )
    motion_root_exists = motion_root.exists()

    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"scene_glb_with_deform_{video_name}_")
    tmp_dir = Path(tmp_ctx.name)
    if args.keep_temp:
        print(f"[Info] keep-temp enabled, temp dir: {tmp_dir}")

    try:
        if args.base_glb is not None:
            base_glb = args.base_glb.resolve()
            if not base_glb.exists():
                raise FileNotFoundError(base_glb)
        else:
            base_glb = tmp_dir / "base_rigid_static.glb"
            rigid_cmd = [
                str(Path(sys.executable)),
                str(Path(__file__).resolve().parent / "export_scene_glb_anim.py"),
                "--run-dir",
                str(run_dir),
                "--config",
                str(cfg),
                "--output",
                str(base_glb),
                "--coord",
                args.coord,
                "--fps",
                str(float(args.fps)),
            ]
            if args.pose_name:
                rigid_cmd.extend(["--pose-name", args.pose_name])
            if not args.no_locked_static:
                rigid_cmd.append("--use-locked-static")
            if not args.no_plane:
                rigid_cmd.extend(["--add-plane", "--plane-z", args.plane_z])
            if args.alignment is not None:
                rigid_cmd.extend(["--alignment", str(args.alignment.resolve())])
            _run(rigid_cmd)

        deform_glbs: List[Path] = []
        if manifest.exists():
            payload = json.loads(manifest.read_text())
            for obj in payload.get("objects", []):
                name = str(obj.get("name", "")).strip()
                if not name:
                    continue
                mesh_dir = motion_root / video_name / name / args.deform_frames_dir
                if not mesh_dir.exists():
                    print(f"[Warn] Skip deform {name}: missing {mesh_dir}")
                    continue
                out_obj_glb = tmp_dir / f"deform_{_safe_name(name)}.glb"
                deform_cmd = [
                    str(Path(sys.executable)),
                    str(Path(__file__).resolve().parent / "export_deform_mesh_sequence_glb.py"),
                    "--mesh-dir",
                    str(mesh_dir),
                    "--output",
                    str(out_obj_glb),
                    "--object-name",
                    name,
                    "--fps",
                    str(float(args.fps)),
                    "--coord",
                    args.coord,
                ]
                mask_dir = config_mask_dirs.get(name)
                if mask_dir is not None:
                    deform_cmd.extend(["--visibility-mask-dir", str(mask_dir), "--visibility-mask-glob", config_mask_glob])
                uv_obj, tex_path = _pick_deform_uv_and_texture_from_source(obj)
                if uv_obj is not None:
                    deform_cmd.extend(["--uv-template-obj", str(uv_obj)])
                    print(f"[Info] deform {name}: use UV template {uv_obj}")
                if tex_path is not None:
                    deform_cmd.extend(["--texture-path", str(tex_path)])
                    print(f"[Info] deform {name}: use texture {tex_path}")
                if args.alignment is not None:
                    deform_cmd.extend(["--alignment", str(args.alignment.resolve())])
                _run(deform_cmd)
                deform_glbs.append(out_obj_glb)
        else:
            if not motion_root_exists:
                print(f"[Info] Motion output root not found: {motion_root}. Output rigid/static GLB only.")
            else:
                print(f"[Warn] Motion manifest not found: {manifest}. Output rigid/static GLB only.")

        out_glb.parent.mkdir(parents=True, exist_ok=True)
        merge_cmd = [
            str(Path(sys.executable)),
            str(Path(__file__).resolve().parent / "merge_glb_anim.py"),
            "--base",
            str(base_glb),
            "--output",
            str(out_glb),
            "--blender",
            str(args.blender_bin),
        ]
        for p in deform_glbs:
            merge_cmd.extend(["--add", str(p)])

        env = dict(os.environ)
        if args.blender_lib is not None:
            env["LD_LIBRARY_PATH"] = f"{args.blender_lib}:{env.get('LD_LIBRARY_PATH', '')}"

        if not deform_glbs:
            print("[Info] No deform GLBs found. Re-exporting base GLB via Blender for stable texture embedding.")
        _run(merge_cmd, env=env)

        # Some viewers only play the first animation clip. The base rigid/static GLB and
        # each deform GLB often contribute separate clips, so collapse everything into
        # one clip unconditionally for viewer-friendly playback.
        merged_clip_glb = tmp_dir / "merged_single_clip.glb"
        merge_clip_cmd = [
            str(Path(sys.executable)),
            str(Path(__file__).resolve().parent / "merge_glb_animation_clips.py"),
            "--input",
            str(out_glb),
            "--output",
            str(merged_clip_glb),
            "--name",
            f"{video_name}_all_animations",
        ]
        _run(merge_clip_cmd)
        shutil.move(str(merged_clip_glb), str(out_glb))
        print("[Info] Collapsed scene animation clips into a single clip for stable playback.")

        print(f"[OK] Wrote merged scene GLB: {out_glb}")
    finally:
        if not args.keep_temp:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
