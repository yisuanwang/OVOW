#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Import a GLB and apply Step-18-aligned camera animation from camera_step18_bundle.json."
    )
    parser.add_argument("--glb", required=True, help="Input GLB path")
    parser.add_argument("--camera-json", required=True, help="camera_step18_bundle.json path")
    parser.add_argument("--camera-name", default="step18_camera", help="Blender camera object name")
    parser.add_argument("--clear-scene", action="store_true", help="Reset to an empty scene before import")
    parser.add_argument("--fps", type=float, default=-1.0, help="Override scene FPS; <=0 uses JSON fps or 10")
    parser.add_argument("--frame", type=int, default=0, help="Frame to jump to after import")
    parser.add_argument("--save-blend", default="", help="Optional output .blend path")
    return parser.parse_args(argv)


def _set_camera_view() -> None:
    if bpy.app.background:
        return
    try:
        for window in bpy.context.window_manager.windows:
            screen = window.screen
            if screen is None:
                continue
            for area in screen.areas:
                if area.type != "VIEW_3D":
                    continue
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.region_3d.view_perspective = "CAMERA"
                        return
    except Exception:
        pass


def _set_linear_keys(anim_owner: object) -> None:
    anim_data = getattr(anim_owner, "animation_data", None)
    action = getattr(anim_data, "action", None)
    if action is None:
        return
    for fcurve in action.fcurves:
        for kp in fcurve.keyframe_points:
            kp.interpolation = "LINEAR"


def main() -> None:
    args = parse_args()

    glb_path = Path(args.glb).expanduser().resolve()
    camera_json_path = Path(args.camera_json).expanduser().resolve()
    save_blend_path = Path(args.save_blend).expanduser().resolve() if args.save_blend else None

    if not glb_path.exists():
        raise FileNotFoundError(glb_path)
    if not camera_json_path.exists():
        raise FileNotFoundError(camera_json_path)

    payload = json.loads(camera_json_path.read_text(encoding="utf-8"))
    frames = payload.get("frames", [])
    if not frames:
        raise ValueError(f"No camera frames found in {camera_json_path}")

    if args.clear_scene:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    width = int(payload.get("image_size", {}).get("width", 0) or 0)
    height = int(payload.get("image_size", {}).get("height", 0) or 0)
    if width > 0:
        scene.render.resolution_x = width
    if height > 0:
        scene.render.resolution_y = height
    scene.render.resolution_percentage = 100

    frame_count = int(payload.get("frame_count", len(frames)))
    scene.frame_start = 0
    scene.frame_end = max(0, frame_count - 1)

    fps = float(args.fps)
    if fps <= 0:
        fps = float(payload.get("fps", 10.0) or 10.0)
    fps = max(1e-6, fps)
    scene.render.fps = int(round(fps))
    scene.render.fps_base = float(scene.render.fps) / fps

    cam = bpy.data.objects.get(args.camera_name)
    if cam is None:
        cam_data = bpy.data.cameras.new(args.camera_name)
        cam = bpy.data.objects.new(args.camera_name, cam_data)
        scene.collection.objects.link(cam)
    else:
        if cam.type != "CAMERA":
            raise ValueError(f"Existing object is not a camera: {args.camera_name}")
        cam_data = cam.data

    scene.camera = cam
    cam.rotation_mode = "QUATERNION"

    if cam.animation_data is not None:
        cam.animation_data_clear()
    if cam_data.animation_data is not None:
        cam_data.animation_data_clear()

    for item in frames:
        frame = int(item["frame"])
        bc = item["blender_camera"]

        cam.matrix_world = Matrix(item["blender_matrix_world"])
        cam.scale = (1.0, 1.0, 1.0)
        cam_data.type = bc.get("type", "PERSP")
        cam_data.sensor_fit = bc.get("sensor_fit", "HORIZONTAL")
        cam_data.lens = float(bc["lens"])
        cam_data.sensor_width = float(bc["sensor_width"])
        cam_data.sensor_height = float(bc["sensor_height"])
        cam_data.shift_x = float(bc["shift_x"])
        cam_data.shift_y = float(bc["shift_y"])
        cam_data.clip_start = float(bc.get("clip_start", 1e-3))
        cam_data.clip_end = float(bc.get("clip_end", 1e5))

        cam.keyframe_insert(data_path="location", frame=frame)
        cam.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        cam.keyframe_insert(data_path="scale", frame=frame)
        cam_data.keyframe_insert(data_path="lens", frame=frame)
        cam_data.keyframe_insert(data_path="sensor_height", frame=frame)
        cam_data.keyframe_insert(data_path="shift_x", frame=frame)
        cam_data.keyframe_insert(data_path="shift_y", frame=frame)

    _set_linear_keys(cam)
    _set_linear_keys(cam_data)

    scene.frame_set(int(args.frame))
    _set_camera_view()

    if save_blend_path is not None:
        save_blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend_path))
        print(f"[OK] Saved blend: {save_blend_path}")

    print(f"[OK] Imported GLB: {glb_path}")
    print(f"[OK] Applied camera JSON: {camera_json_path}")
    print(f"[OK] Active camera: {cam.name}")


if __name__ == "__main__":
    main()
