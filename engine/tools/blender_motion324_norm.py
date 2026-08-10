import sys
import json
import argparse
import bpy


def parse_args():
    parser = argparse.ArgumentParser(description="Compute Motion324 normalization params from FBX.")
    parser.add_argument("--input", required=True, help="Input FBX path")
    parser.add_argument("--output", required=True, help="Output JSON path")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    input_path = args.input
    lower = input_path.lower()
    if lower.endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=input_path)
    elif lower.endswith(".glb") or lower.endswith(".gltf"):
        bpy.ops.import_scene.gltf(filepath=input_path)
    elif lower.endswith(".obj"):
        bpy.ops.import_scene.obj(filepath=input_path)
    else:
        raise RuntimeError(f"Unsupported input format for motion324_norm: {input_path}")

    mesh_objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError("No mesh objects found after FBX import")

    # Apply transforms (same as Motion324 import_fbx)
    for obj in mesh_objs:
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    verts = []
    for obj in mesh_objs:
        mw = obj.matrix_world
        for v in obj.data.vertices:
            p = mw @ v.co
            verts.append([p.x, p.y, p.z])

    if not verts:
        raise RuntimeError("No vertices found")

    import numpy as np

    verts = np.asarray(verts, dtype=np.float32)
    center = (verts.max(axis=0) + verts.min(axis=0)) / 2.0
    v_max = np.abs(verts - center).max()
    scale = 2.0 * (v_max + 1e-8)

    # Motion324/Blender GLB export uses Y-up. To invert back to the mesh
    # coordinate (Blender Z-up), apply +90deg around X.
    # This matches the normalization pipeline used in Motion324.
    R_example = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ]
    R_out = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    out = {
        "center": center.tolist(),
        "scale": float(scale),
        "R_example": R_example,
        "R_out": R_out,
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    print(f"[OK] Wrote: {args.output}")


if __name__ == "__main__":
    main()
