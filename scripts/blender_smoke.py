"""Run a headless Blender creation, render, save, and export smoke test."""
import json
import tempfile
from pathlib import Path
from time import perf_counter

import bpy
from mathutils import Vector


def aim_at_origin(obj):
    obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()


def main():
    start = perf_counter()
    root = Path(__file__).resolve().parents[1]
    base = root / "outputs" / "blender_smoke"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))

    # This script is intended for a separate factory-startup Blender process.
    if not bpy.app.background:
        raise RuntimeError("Run this script in a separate background Blender process.")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("Smoke World")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.12, 0.12, 0.12, 1.0,
    )
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.5

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1)
    planet = bpy.context.object
    planet.name = "SmokePlanet"
    material = bpy.data.materials.new("Forest Green")
    material.use_nodes = True
    material.diffuse_color = (0.08, 0.48, 0.16, 1.0)
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = material.diffuse_color
    shader.inputs["Roughness"].default_value = 0.8
    planet.data.materials.append(material)
    planet.data.calc_loop_triangles()

    light_data = bpy.data.lights.new("Key", type="AREA")
    light_data.energy = 700
    light_data.shape = "DISK"
    light_data.size = 4
    light = bpy.data.objects.new("Key", light_data)
    scene.collection.objects.link(light)
    light.location = Vector((3, -4, 5))
    aim_at_origin(light)

    camera_data = bpy.data.cameras.new("SmokeCamera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 2.8
    camera = bpy.data.objects.new("SmokeCamera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    views = {
        "front": (0, -4, 0),
        "side": (4, 0, 0),
        "top": (0, 0, 4),
        "isometric": (3, -4, 3),
    }
    files = []
    view_metadata = {}
    for name, location in views.items():
        camera.location = Vector(location)
        aim_at_origin(camera)
        bpy.context.view_layer.update()
        view_metadata[name] = {
            "camera_to_world": [list(row) for row in camera.matrix_world],
            "ortho_scale": camera_data.ortho_scale,
        }
        path = output / f"{name}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        files.append(path)

    blend = output / "planet.blend"
    glb = output / "planet.glb"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    result = bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB")
    if "FINISHED" not in result:
        raise RuntimeError(f"GLB export returned {result}")
    files.extend([blend, glb])
    if any(not path.is_file() or not path.stat().st_size for path in files):
        raise RuntimeError("Missing or empty output file.")
    with glb.open("rb") as handle:
        if handle.read(4) != b"glTF":
            raise RuntimeError("Unexpected GLB header.")

    report = {
        "blender": bpy.app.version_string,
        "render_device": "CPU",
        "vertices": len(planet.data.vertices),
        "triangles": len(planet.data.loop_triangles),
        "views": view_metadata,
        "files": {path.name: path.stat().st_size for path in files},
        "seconds": round(perf_counter() - start, 3),
        "passed": True,
        "export_reimport_tested": False,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Output directory: {output}", flush=True)


if __name__ == "__main__":
    main()
