#!/usr/bin/env python3
import argparse
import sys

import bpy


def _parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Blender rigid body drop simulation for GLB scenes.")
    parser.add_argument("--input", required=True, help="Input GLB/GLTF path")
    parser.add_argument("--output", required=True, help="Output GLB path")
    parser.add_argument("--frames", type=int, default=120, help="Simulation frame count")
    parser.add_argument("--substeps", type=int, default=240, help="Rigid body steps per second")
    parser.add_argument("--iterations", type=int, default=20, help="Rigid body solver iterations")
    parser.add_argument(
        "--collision",
        type=str,
        default="MESH",
        choices=("MESH", "CONVEX_HULL", "BOX"),
        help="Collision shape for active objects",
    )
    parser.add_argument("--plane-name", type=str, default="table_plane", help="Plane object name")
    parser.add_argument("--export-animation", action="store_true", help="Export baked animation")
    parser.add_argument("--save-blend", type=str, default="", help="Optional .blend output path")
    return parser.parse_args(argv)


def _ensure_rigidbody_world(scene, steps, iterations):
    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    rw = scene.rigidbody_world
    if hasattr(rw, "steps_per_second"):
        rw.steps_per_second = steps
    elif hasattr(rw, "substeps_per_frame"):
        # Blender 4.x uses substeps_per_frame; interpret steps as steps per second (~60 fps)
        rw.substeps_per_frame = max(1, int(steps / 60))
    if hasattr(rw, "solver_iterations"):
        rw.solver_iterations = iterations


def _add_rigidbody(obj, is_plane, collision_shape):
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if obj.rigid_body is None:
        bpy.ops.rigidbody.object_add()
    if is_plane:
        obj.rigid_body.type = "PASSIVE"
        obj.rigid_body.collision_shape = "MESH"
        obj.rigid_body.friction = 0.8
        obj.rigid_body.restitution = 0.0
    else:
        obj.rigid_body.type = "ACTIVE"
        obj.rigid_body.collision_shape = collision_shape
        obj.rigid_body.mass = 1.0
        obj.rigid_body.friction = 0.6
        obj.rigid_body.restitution = 0.0
    obj.select_set(False)


def main():
    args = _parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=args.input)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = args.frames
    scene.frame_set(scene.frame_start)
    scene.gravity = (0.0, 0.0, -9.81)

    _ensure_rigidbody_world(scene, args.substeps, args.iterations)
    if scene.rigidbody_world and scene.rigidbody_world.point_cache:
        scene.rigidbody_world.point_cache.frame_start = scene.frame_start
        scene.rigidbody_world.point_cache.frame_end = scene.frame_end

    plane_name = args.plane_name
    for obj in list(scene.objects):
        if obj.type != "MESH":
            continue
        # Freeze any existing animation so rigid body can take over.
        if obj.animation_data is not None:
            obj.animation_data_clear()
        is_plane = obj.name == plane_name or plane_name in obj.name
        _add_rigidbody(obj, is_plane, args.collision)

    bpy.ops.ptcache.free_bake_all()
    bpy.ops.ptcache.bake_all(bake=True)
    try:
        bpy.ops.rigidbody.bake_to_keyframes(frame_start=scene.frame_start, frame_end=scene.frame_end)
    except TypeError:
        bpy.ops.rigidbody.bake_to_keyframes()

    scene.frame_set(args.frames)

    if not args.export_animation:
        for obj in list(scene.objects):
            if obj.type != "MESH":
                continue
            obj.animation_data_clear()

    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.save_blend)

    bpy.ops.export_scene.gltf(
        filepath=args.output,
        export_format="GLB",
        export_apply=True,
        export_animations=args.export_animation,
    )


if __name__ == "__main__":
    main()
