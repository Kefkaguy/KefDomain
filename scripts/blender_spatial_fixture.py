"""Validate Blender export round-trip and generate a calibrated 3D vision fixture."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def mesh_summary():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices = []
    triangles = 0
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            triangles += len(mesh.loop_triangles)
            vertices.extend(evaluated.matrix_world @ v.co for v in mesh.vertices)
        finally:
            evaluated.to_mesh_clear()
    if not vertices:
        raise RuntimeError("No mesh vertices found.")
    return {
        "triangles": triangles,
        "bounds_min": [min(v[i] for v in vertices) for i in range(3)],
        "bounds_max": [max(v[i] for v in vertices) for i in range(3)],
    }


def roundtrip(run_dir):
    bpy.ops.wm.open_mainfile(filepath=str(run_dir / "planet.blend"), load_ui=False)
    original = mesh_summary()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    result = bpy.ops.import_scene.gltf(filepath=str(run_dir / "planet.glb"))
    if "FINISHED" not in result:
        raise RuntimeError(f"GLB import returned {result}")
    imported = mesh_summary()
    error = max(
        abs(a - b)
        for key in ("bounds_min", "bounds_max")
        for a, b in zip(original[key], imported[key], strict=True)
    )
    passed = original["triangles"] == imported["triangles"] and error <= 1e-5
    return {
        "original": original,
        "imported": imported,
        "max_bounds_error_blender_units": error,
        "passed": passed,
    }


def cube(name, location, color, rotation):
    bpy.ops.mesh.primitive_cube_add(size=1.6, location=location, rotation=rotation)
    obj = bpy.context.object
    obj.name = name
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Roughness"].default_value = 0.75
    obj.data.materials.append(material)
    return obj


def fixture(output):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("Fixture World")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.25, 0.25, 0.25, 1.0,
    )
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.7
    near = cube("red_cube", (-1.25, 0, -5), (0.8, 0.035, 0.035), (0, 0, 0))
    far = cube(
        "blue_cube", (1.6, 0, -8), (0.035, 0.12, 0.8),
        (math.radians(10), math.radians(25), 0),
    )
    data = bpy.data.cameras.new("Calibrated Camera")
    data.type = "PERSP"
    data.lens = 35
    data.sensor_width = 36
    data.sensor_fit = "HORIZONTAL"
    camera = bpy.data.objects.new("Calibrated Camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    light_data = bpy.data.lights.new("Key", type="AREA")
    light_data.energy = 1100
    light_data.size = 5
    light = bpy.data.objects.new("Key", light_data)
    scene.collection.objects.link(light)
    light.location = Vector((-2, 3, -1))
    light.rotation_euler = (
        Vector((0, 0, -6)) - light.location
    ).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    world_to_camera = camera.matrix_world.inverted()
    samples = []
    for obj in (near, far):
        center = obj.matrix_world.translation
        uv = world_to_camera_view(scene, camera, center)
        direction = (center - camera.location).normalized()
        hit, point, normal, _, hit_obj, _ = scene.ray_cast(
            depsgraph, camera.location, direction,
        )
        if not hit or hit_obj.name != obj.name:
            raise RuntimeError(f"Target not visible: {obj.name}")
        if not (0 < uv.x < 1 and 0 < uv.y < 1):
            raise RuntimeError(f"Target outside image: {obj.name}")
        p = world_to_camera @ point
        n = (world_to_camera.to_3x3() @ normal).normalized()
        samples.append({
            "object": obj.name,
            "x_norm": uv.x,
            "y_norm": 1 - uv.y,
            "depth_z_m": -p.z,
            "ray_distance_m": p.length,
            "normal_camera_cv": [n.x, -n.y, -n.z],
        })
    scene.render.filepath = str(output / "scene.png")
    bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"))
    report = {
        "blender": bpy.app.version_string,
        "resolution": [512, 512],
        "camera_hfov_deg": math.degrees(data.angle_x),
        "camera_vfov_deg": math.degrees(data.angle_y),
        "camera_coordinates": "x right, y down, z forward",
        "samples": samples,
        "note": "Depth z and ray distance are separate. RGB alone has ambiguous absolute scale.",
    }
    (output / "ground_truth.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-run", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not bpy.app.background:
        raise RuntimeError("Use a separate background Blender process.")
    base = Path(__file__).resolve().parents[1] / "outputs" / "spatial_fixture"
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    result = roundtrip(args.smoke_run.resolve())
    (output / "roundtrip.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        raise RuntimeError("GLB round-trip geometry check failed.")
    report = fixture(output)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Fixture directory: {output}", flush=True)


if __name__ == "__main__":
    main()
