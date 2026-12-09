"""Execute an allowlisted primitive scene plan in an isolated Blender process."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scene_plan import validate_scene
from src.topology_edit import validate_bevel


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


def configure_mesh(obj, spec, previous=None):
    # Normalize the actual local vertex bounds to the requested full dimensions.
    # This avoids relying on nominal primitive radii or rotated world AABBs.
    if previous is None or spec["dimensions"] != previous["dimensions"]:
        for axis, size in enumerate(spec["dimensions"]):
            low = min(v.co[axis] for v in obj.data.vertices)
            high = max(v.co[axis] for v in obj.data.vertices)
            for vertex in obj.data.vertices:
                vertex.co[axis] = (vertex.co[axis] - (low + high) / 2) * size / (high - low)
        obj.data.update()
    if previous is None or spec["location"] != previous["location"]:
        obj.location = spec["location"]
    if previous is None or spec["rotation_deg"] != previous["rotation_deg"]:
        obj.rotation_euler = [math.radians(v) for v in spec["rotation_deg"]]
    if previous is None or spec["color"] != previous["color"]:
        obj.data.materials.clear()
        mat = bpy.data.materials.new(spec["id"] + "_material")
        mat.diffuse_color = (*spec["color"], 1.0)
        mat.use_nodes = True
        shader = mat.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = mat.diffuse_color
        shader.inputs["Roughness"].default_value = 0.7
        obj.data.materials.append(mat)


def measured_base_color(obj):
    if len(obj.data.materials) != 1:
        return None
    material = obj.data.materials[0]
    if material is None or not material.use_nodes or material.node_tree is None:
        return None
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader is None or shader.inputs["Base Color"].is_linked:
        return None
    return list(shader.inputs["Base Color"].default_value)[:3]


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
        "vertices": len(obj.data.vertices), "faces": len(obj.data.polygons),
        "base_color": measured_base_color(obj),
        "mesh_fingerprint": mesh_fingerprint(obj),
        "connectivity_fingerprint": connectivity_fingerprint(obj),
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
    before = {
        name: {"mesh": mesh_fingerprint(obj), "connectivity": connectivity_fingerprint(obj)}
        for name, obj in existing.items()
    }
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
            configure_mesh(obj, spec, previous=prior[name])
        objects.append(obj)
    bpy.context.view_layer.update()
    preserved, same_connectivity = [], []
    for obj, spec in zip(objects, plan["objects"], strict=True):
        name = spec["id"]
        if name not in prior or prior[name]["primitive"] != spec["primitive"]:
            continue
        if connectivity_fingerprint(obj) != before[name]["connectivity"]:
            raise ValueError(f"Attribute edit unexpectedly changed connectivity: {name}")
        same_connectivity.append(name)
        if spec == prior[name]:
            if mesh_fingerprint(obj) != before[name]["mesh"]:
                raise ValueError(f"Protected mesh changed: {name}")
            preserved.append(name)
    transition = {
        "parent_scene": str(source),
        "parent_report_sha256": hashlib.sha256((source / "report.json").read_bytes()).hexdigest(),
        "parent_blend_sha256": hashlib.sha256((source / "scene.blend").read_bytes()).hexdigest(),
        "unchanged_mesh_ids": preserved,
        "attribute_edit_connectivity_preserved_ids": same_connectivity,
        "before_mesh_fingerprints": {name: value["mesh"] for name, value in before.items()},
    }
    return objects, transition


def connectivity_fingerprint(obj):
    data = {
        "vertex_count": len(obj.data.vertices),
        "edges": [list(e.vertices) for e in obj.data.edges],
        "faces": [list(p.vertices) for p in obj.data.polygons],
    }
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def mesh_fingerprint(obj):
    """Hash the mesh coordinates/connectivity and transform of a protected object."""
    data = {
        "vertices": [list(v.co) for v in obj.data.vertices],
        "edges": [list(e.vertices) for e in obj.data.edges],
        "faces": [list(p.vertices) for p in obj.data.polygons],
        "matrix": [list(row) for row in obj.matrix_world],
    }
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def mesh_volume(obj):
    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        if not all(e.is_manifold for e in mesh.edges):
            raise ValueError("Expected closed manifold mesh edges.")
        return mesh.calc_volume(signed=False)
    finally:
        mesh.free()


def apply_bevel(objects, plan, raw):
    """Bake an allowlisted all-edge bevel on one original box mesh."""
    value = json.loads(raw)
    target = next((s for s in plan["objects"] if s["id"] == value.get("object_id")), None)
    if target is None:
        raise ValueError("Unknown topology target.")
    operation = validate_bevel(raw, target)
    obj = next(o for o in objects if o.get("kefdomain_id") == target["id"])
    if (
        len(obj.data.vertices) != 8 or len(obj.data.edges) != 12
        or len(obj.data.polygons) != 6
        or any(len(p.vertices) != 4 for p in obj.data.polygons)
    ):
        raise ValueError("Bevel requires an original six-face box.")
    protected = {
        o.get("kefdomain_id"): mesh_fingerprint(o) for o in objects if o != obj
    }
    volume_before = mesh_volume(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    modifier = obj.modifiers.new(name="KefDomainBevel", type="BEVEL")
    modifier.affect = "EDGES"
    modifier.offset_type = "OFFSET"
    modifier.width = operation["width"]
    modifier.segments = operation["segments"]
    modifier.limit_method = "NONE"
    modifier.use_clamp_overlap = True
    if "FINISHED" not in bpy.ops.object.modifier_apply(modifier=modifier.name):
        raise RuntimeError("Blender could not apply bevel.")
    obj.data.update()
    bpy.context.view_layer.update()
    verification = {
        "before_vertices": 8, "after_vertices": len(obj.data.vertices),
        "after_faces": len(obj.data.polygons),
        "before_volume": volume_before, "after_volume": mesh_volume(obj),
        "protected_mesh_fingerprints_unchanged": all(
            mesh_fingerprint(o) == protected[o.get("kefdomain_id")]
            for o in objects if o != obj
        ),
    }
    if (
        verification["after_vertices"] <= 8 or verification["after_faces"] <= 6
        or not 0 < verification["after_volume"] < volume_before
        or not verification["protected_mesh_fingerprints_unchanged"]
    ):
        raise ValueError("Bevel failed mesh postconditions.")
    return operation, verification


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
    parser.add_argument("--bevel-plan", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not bpy.app.background:
        raise RuntimeError("Use isolated background Blender.")
    plan = validate_scene(args.plan.read_text(encoding="utf-8"))
    if args.bevel_plan and not args.source_dir:
        parser.error("Bevel requires a saved source scene.")
    if args.bevel_plan:
        original = json.loads(
            (args.source_dir / "report.json").read_text(encoding="utf-8")
        )
        if plan != validate_scene(json.dumps(original["plan"])):
            raise ValueError("Bevel must preserve the original primitive specification.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    transition = None
    if args.source_dir:
        objects, transition = edit_existing(args.source_dir.resolve(strict=True), plan)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        objects = [create_mesh(spec) for spec in plan["objects"]]
    bpy.context.view_layer.update()
    topology = {}
    if args.bevel_plan:
        operation, verification = apply_bevel(
            objects, plan, args.bevel_plan.read_text(encoding="utf-8"),
        )
        topology = {"topology_operation": operation, "topology_verification": verification}
        # The attribute phase preserved every mesh; the subsequent topology phase
        # deliberately changes the authorized target.
        changed = operation["object_id"]
        for field in ("unchanged_mesh_ids", "attribute_edit_connectivity_preserved_ids"):
            transition[field] = [name for name in transition[field] if name != changed]
    records = [inspect(obj, spec) for obj, spec in zip(objects, plan["objects"], strict=True)]
    report = {
        **topology,
        "transition": transition,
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
