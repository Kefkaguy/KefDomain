"""Generate and validate an editable low-poly forest planet in background Blender."""

import argparse
import json
import math
import sys
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.planet_ocean import angular_area, coast_mesh, signed_land
from src.planet_spec import PlanetSpec, scatter_directions, terrain_radius


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = 0.9
    return mat


def make_planet(spec):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=spec.subdivisions, radius=1.0)
    planet = bpy.context.object
    planet.name = "Planet_Terrain"
    water = None
    if spec.ocean_coverage:
        positions, faces, water = coast_mesh(
            [tuple(v.co) for v in planet.data.vertices],
            [tuple(p.vertices) for p in planet.data.polygons],
            spec,
        )
        original = planet.data
        mesh = bpy.data.meshes.new("Land_and_ocean")
        mesh.from_pydata(positions, [], faces)
        mesh.update()
        planet.data = mesh
        bpy.data.meshes.remove(original)
    else:
        for vertex in planet.data.vertices:
            direction = vertex.co.normalized()
            vertex.co = direction * terrain_radius(direction, spec)
        planet.data.update()
    for name, color in (
        ("Meadow", (0.15, 0.38, 0.075)),
        ("Moss", (0.075, 0.23, 0.045)),
        ("Highland", (0.27, 0.40, 0.13)),
    ):
        planet.data.materials.append(material(name, color))
    if spec.terrain_style == "alpine":
        planet.data.materials.append(material("Rock", (0.26, 0.27, 0.24)))
        planet.data.materials.append(material("Pale summit", (0.64, 0.67, 0.61)))
    if water is not None:
        ocean_index = len(planet.data.materials)
        planet.data.materials.append(material("Ocean", (0.018, 0.13, 0.19)))
        sand_index = len(planet.data.materials)
        planet.data.materials.append(material("Sand", (0.64, 0.40, 0.16)))
    for face in planet.data.polygons:
        if water is not None:
            if water[face.index]:
                face.material_index = ocean_index
            else:
                direction = face.center.normalized()
                score = signed_land(direction, spec)
                face.material_index = sand_index if score < 0.25 else (
                    1 if score > 0.55 else 0
                )
            face.use_smooth = False
            continue
        mean_radius = sum(planet.data.vertices[i].co.length for i in face.vertices)
        mean_radius /= len(face.vertices)
        face.material_index = 1 if mean_radius < spec.radius * 0.985 else (
            2 if mean_radius > spec.radius * 1.015 else 0
        )
        if spec.terrain_style == "alpine" and spec.relief > 0:
            elevation = (mean_radius / spec.radius - 1) / spec.relief
            if elevation > 0.48:
                face.material_index = 4
            elif elevation > 0.22:
                face.material_index = 3
        face.use_smooth = False
    bpy.context.view_layer.update()
    return planet


def surface(planet, direction, spec):
    hit, point, normal, _ = planet.ray_cast(direction * (2 * spec.radius), -direction)
    if not hit or normal.dot(direction) <= 0:
        raise RuntimeError("Terrain raycast did not hit an outward-facing surface.")
    return point, normal.normalized()


def on_land(planet, coords, spec):
    direction = Vector(coords).normalized()
    hit, _, _, index = planet.ray_cast(direction * (2 * spec.radius), -direction)
    return hit and planet.data.materials[planet.data.polygons[index].material_index].name != "Ocean"


def scatter(planet, directions, spec):
    bark = material("Bark", (0.22, 0.09, 0.035))
    foliage = [
        material("Pine dark", (0.025, 0.14, 0.045)),
        material("Pine light", (0.065, 0.28, 0.075)),
    ]
    autumn = material("Autumn amber", (0.70, 0.22, 0.035)) if spec.palette == "autumn" else None
    records = []
    for index, coords in enumerate(directions):
        direction = Vector(coords).normalized()
        point, normal = surface(planet, direction, spec)
        rotation = normal.to_track_quat("Z", "Y").to_euler()
        height = spec.radius * (0.18 + 0.045 * (0.5 + 0.5 * math.sin(index * 2.4)))
        variant = "classic"
        if spec.tree_style == "varied":
            variant = ("spire", "broad", "round")[index % 3]
            height *= (1.12, 0.80, 0.92)[index % 3]
        embed = 0.012 * spec.radius
        root = point - normal * embed
        trunk_height = height * (0.66 if spec.tree_style == "varied" else 0.52)
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=8, radius=height * 0.075, depth=trunk_height,
            location=root + normal * trunk_height / 2, rotation=rotation,
        )
        trunk = bpy.context.object
        trunk.name = f"Tree_{index:03d}_Trunk"
        trunk.data.materials.append(bark)
        crown_height = height * (0.88 if variant == "spire" else 0.78)
        crown_base = height * (0.45 if spec.tree_style == "varied" else 0.30)
        center = root + normal * (crown_base + crown_height / 2)
        if variant == "round":
            bpy.ops.mesh.primitive_ico_sphere_add(
                subdivisions=2, radius=1, location=center, rotation=rotation,
            )
            crown = bpy.context.object
            crown.scale = (height * 0.33, height * 0.33, crown_height / 2)
        else:
            width = {"classic": 0.30, "spire": 0.22, "broad": 0.38}[variant]
            bpy.ops.mesh.primitive_cone_add(
                vertices=7, radius1=height * width, radius2=0, depth=crown_height,
                location=center, rotation=rotation,
            )
            crown = bpy.context.object
        crown.name = f"Tree_{index:03d}_Crown"
        accent = autumn is not None and index % 19 == 0
        crown.data.materials.append(autumn if accent else foliage[index % 2])
        records.append({
            "tree_id": index, "direction": list(direction),
            "anchor": list(point), "surface_normal": list(normal),
            "trunk": trunk.name, "crown": crown.name, "trunk_height": trunk_height,
            "embed": embed, "variant": variant, "autumn_accent": accent,
        })
    return records


def validate(planet, records, spec):
    bpy.context.view_layer.update()
    issues = []
    edges = Counter(key for face in planet.data.polygons for key in face.edge_keys)
    if not edges or any(count != 2 for count in edges.values()):
        issues.append("Terrain is not edge-manifold.")
    radii = [v.co.length for v in planet.data.vertices]
    tolerance = spec.radius * 1e-5
    if min(radii) < spec.radius * (1 - spec.relief) - tolerance:
        issues.append("Terrain radius below configured limit.")
    if max(radii) > spec.radius * (1 + spec.relief) + tolerance:
        issues.append("Terrain radius above configured limit.")
    if len(records) != spec.tree_count:
        issues.append("Unexpected tree count.")
    anchor_errors = []
    axis_errors = []
    for record in records:
        direction = Vector(record["direction"])
        point, normal = surface(planet, direction, spec)
        if spec.ocean_coverage and not on_land(planet, direction, spec):
            issues.append(f"Tree {record['tree_id']} anchor is on water.")
        trunk = bpy.data.objects[record["trunk"]]
        crown = bpy.data.objects[record["crown"]]
        axis = (trunk.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        crown_axis = (crown.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        bottom = trunk.matrix_world.translation - axis * record["trunk_height"] / 2
        actual_error = (bottom - (point - normal * record["embed"])).length
        angle = max(axis.angle(normal), crown_axis.angle(normal))
        anchor_errors.append(actual_error)
        axis_errors.append(math.degrees(angle))
        if actual_error > tolerance or angle > math.radians(0.1):
            issues.append(f"Tree {record['tree_id']} anchor or orientation mismatch.")
    spacing = min(
        (math.dist(a["direction"], b["direction"])
         for i, a in enumerate(records) for b in records[i + 1:]),
        default=None,
    )
    if spacing is not None and spacing < spec.min_chord - 1e-6:
        issues.append("Direction spacing below requested minimum.")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    triangles = 0
    for obj in meshes:
        obj.data.calc_loop_triangles()
        triangles += len(obj.data.loop_triangles)
    water_faces = [
        face for face in planet.data.polygons
        if planet.data.materials[face.material_index].name == "Ocean"
    ]
    water_area = sum(
        angular_area(*(tuple(planet.data.vertices[i].co) for i in face.vertices))
        for face in water_faces
    )
    water_fraction = water_area / (4 * math.pi)
    if spec.ocean_coverage:
        if not water_faces or len(water_faces) == len(planet.data.polygons):
            issues.append("Expected both land and ocean faces.")
        if abs(water_fraction - spec.ocean_coverage) > 0.05:
            issues.append("Measured angular ocean coverage differs from target by over 5 points.")
        if any(
            abs(planet.data.vertices[i].co.length - spec.radius) > tolerance
            for face in water_faces for i in face.vertices
        ):
            issues.append("Ocean vertices are not at sea-level radius.")
    elif water_faces:
        issues.append("Unexpected ocean on dry planet.")
    return {
        "ocean_coverage_target": spec.ocean_coverage,
        "ocean_angular_coverage": water_fraction,
        "ocean_faces": len(water_faces),
        "land_faces": len(planet.data.polygons) - len(water_faces),
        "tree_anchor_water_tested": bool(spec.ocean_coverage),
        "passed": not issues, "issues": issues, "tree_count": len(records),
        "mesh_objects": len(meshes), "triangles": triangles,
        "terrain_vertices": len(planet.data.vertices),
        "terrain_radius_range": [min(radii), max(radii)],
        "minimum_unit_chord": spacing,
        "max_anchor_error": max(anchor_errors, default=0.0),
        "max_axis_error_deg": max(axis_errors, default=0.0),
        "full_collision_tested": False,
        "note": "Anchor/axis and edge incidence checks; not full topology or collision validation.",
    }


def setup_render(spec):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("Space")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.035, 0.055, 0.09, 1.0,
    )
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
    lights = (
        ("Key", (3, -4, 5), 800, 4),
        ("Fill", (-4, -1, 2), 250, 5),
        ("Rim", (1, 4, 3), 550, 3),
    )
    if spec.lighting == "cinematic":
        lights = (
            ("Key", (-2, -5, 3), 1250, 1.8),
            ("Fill", (4, -2, 0.5), 220, 5),
            ("Rim", (-3, 4, 2), 1500, 2),
        )
        world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.22
    for name, location, power, size in lights:
        data = bpy.data.lights.new(name, type="AREA")
        data.energy = power * spec.radius**2
        data.size = size * spec.radius
        if spec.lighting == "cinematic":
            data.color = {
                "Key": (1.0, 0.77, 0.51),
                "Fill": (0.46, 0.65, 1.0),
                "Rim": (0.83, 0.94, 1.0),
            }[name]
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = Vector(location) * spec.radius
        obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()
    data = bpy.data.cameras.new("ReviewCamera")
    data.type = "ORTHO"
    data.ortho_scale = spec.radius * 2.85
    camera = bpy.data.objects.new("ReviewCamera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not bpy.app.background:
        raise RuntimeError("Run only in a separate background Blender process.")
    values = json.loads(args.spec.read_text(encoding="utf-8")) if args.spec else {}
    spec = PlanetSpec(**values)
    base = ROOT / "outputs" / "forest_planet"
    base.mkdir(parents=True, exist_ok=True)
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    start = perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    planet = make_planet(spec)
    directions = scatter_directions(
        spec, accept=(lambda coords: on_land(planet, coords, spec)) if spec.ocean_coverage else None,
    )
    records = scatter(planet, directions, spec)
    report = validate(planet, records, spec)
    report["spec"] = asdict(spec)
    report["blender"] = bpy.app.version_string
    report["tree_variants"] = dict(Counter(r["variant"] for r in records))
    report["autumn_tree_count"] = sum(r["autumn_accent"] for r in records)
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["passed"]:
        print(json.dumps(report, indent=2), flush=True)
        raise RuntimeError("Geometry validation failed; export skipped.")
    camera = setup_render(spec)
    views = {}
    for name, position in (
        ("hero", (3, -4, 2)), ("opposite", (-3, 4, 1)), ("top", (0.01, 0, 5)),
    ):
        camera.location = Vector(position) * spec.radius
        camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        views[name] = {
            "camera_to_world": [list(row) for row in camera.matrix_world],
            "ortho_scale": camera.data.ortho_scale, "image": f"{name}.png",
        }
        bpy.context.scene.render.filepath = str(output / f"{name}.png")
        bpy.ops.render.render(write_still=True)
    camera.location = Vector((3, -4, 2)) * spec.radius
    camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.render.filepath = str(output / "hero.png")
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "planet.blend"))
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            obj.select_set(True)
    exported = bpy.ops.export_scene.gltf(
        filepath=str(output / "planet.glb"), export_format="GLB", use_selection=True,
    )
    if "FINISHED" not in exported:
        raise RuntimeError(f"GLB export failed: {exported}")
    files = ["hero.png", "opposite.png", "top.png", "planet.blend", "planet.glb"]
    if any(not (output / name).is_file() or not (output / name).stat().st_size for name in files):
        raise RuntimeError("Missing or empty expected output.")
    memory = {
        "schema_version": 1, "source": "blender_measured_geometry", "spec": asdict(spec),
        "terrain": planet.name, "trees": records, "views": views,
        "validation": report, "external_reference": None,
    }
    (output / "scene_memory.json").write_text(json.dumps(memory, indent=2), encoding="utf-8")
    report.update(
        files={name: (output / name).stat().st_size for name in files},
        seconds=round(perf_counter() - start, 3), completed=True,
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Output directory: {output}", flush=True)


if __name__ == "__main__":
    main()
