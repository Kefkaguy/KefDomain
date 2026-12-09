"""Execute an allowlisted primitive scene plan in an isolated Blender process."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scene_plan import validate_scene


def create_mesh(spec):
    kind = spec["primitive"]
    if kind == "box":
        bpy.ops.mesh.primitive_cube_add(size=2)
    elif kind == "sphere":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=1, depth=2)
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=1, radius2=0, depth=2)
    else:
        raise ValueError("Unknown primitive.")
    obj = bpy.context.object
    obj.name = spec["id"]
    configure_mesh(obj, spec)
    obj["kefdomain_id"] = spec["id"]
    return obj


def configure_mesh(obj, spec):
    # Normalize the actual local vertex bounds to the requested full dimensions.
    # This avoids relying on nominal primitive radii or rotated world AABBs.
    for axis, size in enumerate(spec["dimensions"]):
        low = min(v.co[axis] for v in obj.data.vertices)
        high = max(v.co[axis] for v in obj.data.vertices)
        for vertex in obj.data.vertices:
            vertex.co[axis] = (vertex.co[axis] - (low + high) / 2) * size / (high - low)
    obj.data.update()
    obj.location = spec["location"]
    obj.rotation_euler = [math.radians(v) for v in spec["rotation_deg"]]
    obj.data.materials.clear()
    mat = bpy.data.materials.new(spec["id"] + "_material")
    mat.diffuse_color = (*spec["color"], 1.0)
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = 0.7
    obj.data.materials.append(mat)


def inspect(obj, spec):
    local = [
        max(v.co[i] for v in obj.data.vertices) - min(v.co[i] for v in obj.data.vertices)
        for i in range(3)
    ]
    world = [obj.matrix_world @ v.co for v in obj.data.vertices]
    lower = [min(v[i] for v in world) for i in range(3)]
    upper = [max(v[i] for v in world) for i in range(3)]
    edges = Counter(key for polygon in obj.data.polygons for key in polygon.edge_keys)
    obj.data.calc_loop_triangles()
    issues = []
    if not all(math.isfinite(x) for v in world for x in v):
        issues.append("Nonfinite world geometry.")
    if any(not math.isclose(a, b, abs_tol=1e-5) for a, b in zip(local, spec["dimensions"])):
        issues.append("Local mesh dimension mismatch.")
    if not edges or any(count != 2 for count in edges.values()):
        issues.append("Nonmanifold edge incidence.")
    return {
        "id": spec["id"], "blender_name": obj.name, "primitive": spec["primitive"],
        "local_dimensions": local, "world_aabb_min": lower, "world_aabb_max": upper,
        "world_matrix": [list(row) for row in obj.matrix_world],
        "triangles": len(obj.data.loop_triangles), "issues": issues,
    }


def edit_existing(source, plan):
    """Load only a previously validated generic scene; preserve unchanged meshes."""
    source_report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if source_report.get("passed") is not True or source_report.get("completed") is not True:
        raise ValueError("Expected a completed, validated source scene.")
    original = validate_scene(json.dumps(source_report["plan"]))
    prior = {o["id"]: o for o in original["objects"]}
    bpy.ops.wm.open_mainfile(filepath=str(source / "scene.blend"), use_scripts=False)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    existing = {obj.get("kefdomain_id"): obj for obj in meshes}
    if len(existing) != len(meshes) or set(existing) != set(prior):
        raise ValueError("Source mesh IDs do not match its saved plan.")
    bpy.context.view_layer.update()
    for name, obj in existing.items():
        if obj.parent is not None or obj.modifiers or obj.data.users != 1:
            raise ValueError("Source contains unsupported parenting, modifiers or shared mesh data.")
        if inspect(obj, prior[name])["issues"]:
            raise ValueError(f"Source geometry mismatch for {name}.")
        if any(abs(a - b) > 1e-5 for a, b in zip(obj.location, prior[name]["location"])):
            raise ValueError(f"Source location mismatch for {name}.")
        expected_rotation = [math.radians(v) for v in prior[name]["rotation_deg"]]
        if any(abs(a - b) > 1e-5 for a, b in zip(obj.rotation_euler, expected_rotation)):
            raise ValueError(f"Source rotation mismatch for {name}.")
        if any(abs(v - 1) > 1e-5 for v in obj.scale):
            raise ValueError(f"Source scale mismatch for {name}.")
    target = {o["id"]: o for o in plan["objects"]}
    for name in list(existing):
        if name not in target or prior[name]["primitive"] != target[name]["primitive"]:
            bpy.data.objects.remove(existing.pop(name), do_unlink=True)
    for obj in list(bpy.context.scene.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)
    objects = []
    for spec in plan["objects"]:
        name = spec["id"]
        obj = existing.get(name)
        if obj is None:
            obj = create_mesh(spec)
        elif spec != prior[name]:
            configure_mesh(obj, spec)
        objects.append(obj)
    return objects


def setup_render(records):
    low = Vector([min(r["world_aabb_min"][i] for r in records) for i in range(3)])
    high = Vector([max(r["world_aabb_max"][i] for r in records) for i in range(3)])
    center = (low + high) / 2
    span = max((high - low).length, 1.0)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("Studio")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.10, 0.13, 0.18, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.4
    scene.world = world
    for name, direction, power, size in (
        ("StudioKey", (3, -4, 5), 70, 1.3),
        ("StudioFill", (-4, -2, 2), 25, 1.8),
        ("StudioRim", (1, 4, 3), 90, 1.2),
    ):
        data = bpy.data.lights.new(name, type="AREA")
        data.energy = power * span**2
        data.size = size * span
        light = bpy.data.objects.new(name, data)
        scene.collection.objects.link(light)
        light.location = center + Vector(direction).normalized() * span
        light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
    data = bpy.data.cameras.new("StudioCamera")
    data.type = "ORTHO"
    data.ortho_scale = span * 1.15
    data.clip_end = max(1000, span * 5)
    camera = bpy.data.objects.new("StudioCamera", data)
    scene.collection.objects.link(camera)
    camera.location = center + Vector((4, -6, 3)).normalized() * span * 2
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not bpy.app.background:
        raise RuntimeError("Use isolated background Blender.")
    plan = validate_scene(args.plan.read_text(encoding="utf-8"))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.source_dir:
        objects = edit_existing(args.source_dir.resolve(strict=True), plan)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        objects = [create_mesh(spec) for spec in plan["objects"]]
    bpy.context.view_layer.update()
    records = [inspect(obj, spec) for obj, spec in zip(objects, plan["objects"])]
    report = {
        "schema_version": 1, "source": "blender_measured_geometry",
        "passed": all(not item["issues"] for item in records),
        "completed": False, "objects": records, "object_count": len(records),
        "triangles": sum(item["triangles"] for item in records),
        "collision_tested": False, "semantic_correctness_tested": False,
        "plan": plan, "blender": bpy.app.version_string,
        "execution": "edit_saved_scene" if args.source_dir else "create_scene",
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError("Basic geometric validation failed.")
    setup_render(records)
    bpy.context.scene.render.filepath = str(output / "hero.png")
    bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"))
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    result = bpy.ops.export_scene.gltf(
        filepath=str(output / "scene.glb"), export_format="GLB", use_selection=True,
    )
    if "FINISHED" not in result:
        raise RuntimeError("GLB export failed.")
    expected = ("hero.png", "scene.blend", "scene.glb")
    if any(not (output / name).is_file() or not (output / name).stat().st_size for name in expected):
        raise RuntimeError("Missing or empty output.")
    report["files"] = {name: (output / name).stat().st_size for name in expected}
    report["completed"] = True
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
