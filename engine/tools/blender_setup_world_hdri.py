import argparse
import sys
from pathlib import Path

import bpy


def parse_args():
    parser = argparse.ArgumentParser(description="Import scene GLB and save .blend with world HDR lighting.")
    parser.add_argument("--input", required=True, help="Input GLB path")
    parser.add_argument("--output-blend", required=True, help="Output .blend path")
    parser.add_argument("--hdri", required=True, help="HDR/EXR environment map path")
    parser.add_argument("--strength", type=float, default=1.0, help="World background strength")
    parser.add_argument("--engine", default="BLENDER_EEVEE_NEXT", help="Render engine (e.g. BLENDER_EEVEE_NEXT)")
    parser.add_argument("--view-transform", default="Standard", help="Color management view transform")
    parser.add_argument("--exposure", type=float, default=0.0, help="Color management exposure")
    parser.add_argument("--gamma", type=float, default=1.0, help="Color management gamma")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def _set_render_engine(scene: bpy.types.Scene, engine_name: str) -> None:
    enum_items = scene.render.bl_rna.properties["engine"].enum_items
    valid = {item.identifier for item in enum_items}
    if engine_name in valid:
        scene.render.engine = engine_name
        return
    if "BLENDER_EEVEE_NEXT" in valid:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        return
    if "BLENDER_EEVEE" in valid:
        scene.render.engine = "BLENDER_EEVEE"
        return


def _set_world_hdri(scene: bpy.types.Scene, hdri_path: Path, strength: float) -> None:
    world = bpy.data.worlds.new("SceneWorldHDR")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    node_env = nodes.new("ShaderNodeTexEnvironment")
    node_bg = nodes.new("ShaderNodeBackground")
    node_out = nodes.new("ShaderNodeOutputWorld")

    node_env.location = (-400.0, 0.0)
    node_bg.location = (-120.0, 0.0)
    node_out.location = (120.0, 0.0)

    node_env.image = bpy.data.images.load(str(hdri_path), check_existing=True)
    node_bg.inputs["Strength"].default_value = float(strength)

    links.new(node_env.outputs["Color"], node_bg.inputs["Color"])
    links.new(node_bg.outputs["Background"], node_out.inputs["Surface"])


def _set_color_management(scene: bpy.types.Scene, view_transform: str, exposure: float, gamma: float) -> None:
    view_items = scene.view_settings.bl_rna.properties["view_transform"].enum_items
    valid_view = {item.identifier for item in view_items}
    if view_transform in valid_view:
        scene.view_settings.view_transform = view_transform
    scene.view_settings.exposure = float(exposure)
    scene.view_settings.gamma = float(gamma)


def _fit_timeline(scene: bpy.types.Scene) -> None:
    max_frame = 1
    for act in bpy.data.actions:
        fr = getattr(act, "frame_range", None)
        if fr is None or len(fr) != 2:
            continue
        max_frame = max(max_frame, int(round(fr[1])))
    scene.frame_start = 1
    scene.frame_end = max_frame


def main():
    args = parse_args()
    input_glb = Path(args.input).resolve()
    output_blend = Path(args.output_blend).resolve()
    hdri = Path(args.hdri).resolve()

    if not input_glb.exists():
        raise FileNotFoundError(input_glb)
    if not hdri.exists():
        raise FileNotFoundError(hdri)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(input_glb))

    scene = bpy.context.scene
    _set_render_engine(scene, args.engine)
    _set_world_hdri(scene, hdri, args.strength)
    _set_color_management(scene, args.view_transform, args.exposure, args.gamma)
    _fit_timeline(scene)

    output_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_blend))
    print(f"[OK] Wrote blend with HDR world: {output_blend}")


if __name__ == "__main__":
    main()
