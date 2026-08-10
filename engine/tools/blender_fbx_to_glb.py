import sys
import argparse
import bpy


def parse_args():
    parser = argparse.ArgumentParser(description="Convert FBX to GLB via Blender.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scale", type=float, default=1.0, help="Optional uniform scale applied before export")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=args.input)
    if args.scale and abs(args.scale - 1.0) > 1e-6:
        for obj in bpy.context.scene.objects:
            if obj.type in {"MESH", "ARMATURE", "EMPTY"}:
                obj.scale = [args.scale, args.scale, args.scale]
        bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(
        filepath=args.output,
        export_format="GLB",
        export_yup=True,
        export_animations=True,
    )


if __name__ == "__main__":
    main()
