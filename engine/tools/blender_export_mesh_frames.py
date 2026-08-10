import argparse
import json
import sys
from pathlib import Path

import bpy


def parse_args():
    parser = argparse.ArgumentParser(description="Export per-frame meshes from an animated GLB/FBX.")
    parser.add_argument("--input", required=True, help="Input animation file (glb/gltf/fbx).")
    parser.add_argument("--output-dir", required=True, help="Output directory for frame_*.obj")
    parser.add_argument("--frame-count", type=int, required=True, help="Number of frames to export")
    parser.add_argument("--frame-step", type=int, default=1, help="Step between frames")
    parser.add_argument("--scale", type=float, default=1.0, help="Uniform scale to apply before export")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def _import_anim(path: str):
    if path.lower().endswith((".glb", ".gltf")):
        bpy.ops.import_scene.gltf(filepath=path)
    elif path.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        raise RuntimeError(f"Unsupported input: {path}")


def _export_obj(path: str):
    # Blender 4.x: obj_export operator
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(
            filepath=path,
            export_selected_objects=True,
            export_materials=False,
            export_uv=True,
            export_normals=True,
            export_triangulated_mesh=True,
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
    else:
        bpy.ops.export_scene.obj(
            filepath=path,
            use_selection=True,
            use_materials=False,
            use_uvs=True,
            use_normals=True,
            use_triangles=True,
            axis_forward="-Z",
            axis_up="Y",
        )


def _infer_anim_frame_range() -> tuple[int, int]:
    ranges = []
    for obj in bpy.context.scene.objects:
        ad = getattr(obj, "animation_data", None)
        act = getattr(ad, "action", None)
        if act is None:
            continue
        fr = getattr(act, "frame_range", None)
        if fr is None or len(fr) != 2:
            continue
        ranges.append((int(round(fr[0])), int(round(fr[1]))))

    if not ranges:
        for act in bpy.data.actions:
            fr = getattr(act, "frame_range", None)
            if fr is None or len(fr) != 2:
                continue
            ranges.append((int(round(fr[0])), int(round(fr[1]))))

    if not ranges:
        sc = bpy.context.scene
        return int(sc.frame_start), int(sc.frame_end)

    start = min(s for s, _ in ranges)
    end = max(e for _, e in ranges)
    return start, end


def _build_source_frames(out_count: int, src_start: int, src_end: int) -> list[int]:
    if out_count <= 0:
        return []
    if out_count == 1:
        return [int(src_start)]
    span = float(src_end - src_start)
    values = []
    for i in range(out_count):
        t = float(i) / float(out_count - 1)
        src_f = int(round(src_start + t * span))
        values.append(src_f)
    return values


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _import_anim(args.input)

    # Apply uniform scale if needed
    if args.scale and abs(args.scale - 1.0) > 1e-6:
        for obj in bpy.context.scene.objects:
            if obj.type in {"MESH", "ARMATURE", "EMPTY"}:
                obj.scale = [args.scale, args.scale, args.scale]
        bpy.context.view_layer.update()

    # Collect mesh objects
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError("No mesh objects found after import")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    run_frames = list(range(0, args.frame_count, args.frame_step))
    if not run_frames:
        raise RuntimeError("No output frames requested")

    src_start, src_end = _infer_anim_frame_range()
    src_frames = _build_source_frames(len(run_frames), src_start, src_end)
    mapping = {
        "source_frame_start": int(src_start),
        "source_frame_end": int(src_end),
        "frame_count": int(args.frame_count),
        "frame_step": int(args.frame_step),
        "run_to_source": {str(rf): int(sf) for rf, sf in zip(run_frames, src_frames)},
    }
    (out_dir / "source_frame_mapping.json").write_text(json.dumps(mapping, indent=2))
    print(
        f"[mesh_export] source range {src_start}..{src_end}, "
        f"output frames={len(run_frames)}, first src={src_frames[0]}, last src={src_frames[-1]}"
    )

    for run_f, src_f in zip(run_frames, src_frames):
        bpy.context.scene.frame_set(src_f)

        # Create temp objects from evaluated meshes
        temp_objs = []
        for obj in mesh_objs:
            obj_eval = obj.evaluated_get(depsgraph)
            mesh_eval = obj_eval.to_mesh()
            if mesh_eval is None:
                continue
            temp_mesh = bpy.data.meshes.new_from_object(obj_eval)
            temp_obj = bpy.data.objects.new(f"temp_{obj.name}", temp_mesh)
            bpy.context.collection.objects.link(temp_obj)
            temp_objs.append(temp_obj)
            obj_eval.to_mesh_clear()

        if not temp_objs:
            continue

        # Select temp objs
        bpy.ops.object.select_all(action="DESELECT")
        for obj in temp_objs:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = temp_objs[0]

        # Join into a single mesh for export
        if len(temp_objs) > 1:
            bpy.ops.object.join()
            temp_objs = [bpy.context.view_layer.objects.active]

        out_path = out_dir / f"frame_{run_f:06d}.obj"
        _export_obj(str(out_path))

        # Cleanup temp objects
        bpy.ops.object.select_all(action="DESELECT")
        for obj in temp_objs:
            obj.select_set(True)
        bpy.ops.object.delete()

        for mesh in list(bpy.data.meshes):
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)


if __name__ == "__main__":
    main()
