import sys
import argparse
import bpy


def parse_args():
    parser = argparse.ArgumentParser(description="Merge multiple GLBs into one using Blender.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--add", action="append", default=[])
    parser.add_argument("--out", required=True)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    bpy.ops.import_scene.gltf(filepath=args.base)
    for p in args.add:
        bpy.ops.import_scene.gltf(filepath=p)

    bpy.ops.export_scene.gltf(
        filepath=args.out,
        export_format="GLB",
        # Keep incoming scene axes unchanged; upstream exporters already applied coord conversion.
        export_yup=False,
        export_animations=True,
    )


if __name__ == "__main__":
    main()
