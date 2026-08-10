#!/usr/bin/env python3
import argparse
import os
import subprocess
import tempfile


def _write_blender_script(glb_path: str, fbx_path: str) -> str:
    script = f"""
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r\"{glb_path}\")

for obj in bpy.context.scene.objects:
    obj.select_set(False)

mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
for obj in mesh_objects:
    obj.select_set(True)

if mesh_objects:
    bpy.context.view_layer.objects.active = mesh_objects[0]

bpy.ops.export_scene.fbx(
    filepath=r\"{fbx_path}\",
    use_selection=True,
    use_mesh_modifiers=False,
    mesh_smooth_type='OFF',
    use_tspace=True,
    path_mode='COPY',
    embed_textures=True,
    bake_space_transform=False
)
"""
    fd, path = tempfile.mkstemp(prefix="glb_to_fbx_", suffix=".py")
    with os.fdopen(fd, "w") as f:
        f.write(script)
    return path


def _convert_glb_to_fbx_with_bpy(glb_path: str, fbx_path: str) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)

    for obj in bpy.context.scene.objects:
        obj.select_set(False)

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    for obj in mesh_objects:
        obj.select_set(True)

    if mesh_objects:
        bpy.context.view_layer.objects.active = mesh_objects[0]

    bpy.ops.export_scene.fbx(
        filepath=fbx_path,
        use_selection=True,
        use_mesh_modifiers=False,
        mesh_smooth_type="OFF",
        use_tspace=True,
        path_mode="COPY",
        embed_textures=True,
        bake_space_transform=False,
    )


def convert_glb_to_fbx(glb_path: str, fbx_path: str, blender_bin: str, timeout: int) -> None:
    if not os.path.isfile(glb_path):
        raise FileNotFoundError(f"GLB not found: {glb_path}")
    os.makedirs(os.path.dirname(fbx_path) or ".", exist_ok=True)

    try:
        _convert_glb_to_fbx_with_bpy(glb_path, fbx_path)
        return
    except Exception:
        pass

    script_path = _write_blender_script(glb_path, fbx_path)
    try:
        result = subprocess.run(
            [blender_bin, "--background", "--python", script_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)

    if result.returncode != 0:
        raise RuntimeError(
            "Blender FBX export failed\\n"
            f"stdout:\\n{result.stdout}\\n"
            f"stderr:\\n{result.stderr}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert GLB to FBX via Blender.")
    parser.add_argument("--input", required=True, help="Input GLB path.")
    parser.add_argument("--output", required=True, help="Output FBX path.")
    parser.add_argument(
        "--blender_bin",
        default=os.environ.get(
            "BLENDER_BIN",
            "@OVOW_ROOT@/blender-5.0.0-linux-x64/blender",
        ),
        help="Blender binary path.",
    )
    parser.add_argument("--timeout", type=int, default=600, help="Timeout in seconds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    blender_bin = args.blender_bin
    if not os.path.isfile(blender_bin):
        raise FileNotFoundError(f"Blender binary not found: {blender_bin}")
    convert_glb_to_fbx(args.input, args.output, blender_bin, args.timeout)


if __name__ == "__main__":
    main()
