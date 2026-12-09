"""Fixed, asset-independent Blender measurements; not model-generated code."""

import json

from src.blender_bridge import CODE_TOOL, call

MEASURE_CODE = '''
import bpy, json, math, hashlib, struct
from collections import Counter
from mathutils import Vector
bpy.context.view_layer.update()
objects = sorted(bpy.context.scene.objects, key=lambda o: o.name)
if len(objects) > 500:
    raise ValueError("Inspection object limit exceeded")
rows = []
total_triangles = 0
for obj in objects:
    if obj.type != "MESH":
        continue
    mesh = obj.data
    if len(mesh.vertices) > 250000 or len(mesh.polygons) > 250000:
        raise ValueError("Inspection mesh limit exceeded")
    mesh.calc_loop_triangles()
    total_triangles += len(mesh.loop_triangles)
    if total_triangles > 500000:
        raise ValueError("Inspection triangle limit exceeded")
    edges = Counter(tuple(sorted(e)) for p in mesh.polygons for e in p.edge_keys)
    material_faces = Counter(p.material_index for p in mesh.polygons)
    h = hashlib.sha256()
    for v in mesh.vertices:
        h.update(struct.pack("<3d", *v.co))
    for p in mesh.polygons:
        h.update(struct.pack("<II", len(p.vertices), p.material_index))
        for i in p.vertices:
            h.update(struct.pack("<I", i))
    for row in obj.matrix_world:
        h.update(struct.pack("<4d", *row))
    slots = []
    for i, slot in enumerate(obj.material_slots):
        mat = slot.material
        color = list(mat.diffuse_color) if mat else None
        node_color = None
        if mat and mat.use_nodes and mat.node_tree:
            node = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if node:
                node_color = list(node.inputs["Base Color"].default_value)
        slots.append({"index": i, "name": mat.name if mat else None,
                      "faces": material_faces.get(i, 0), "diffuse_rgba": color,
                      "principled_rgba": node_color})
    bbox = [obj.matrix_world @ Vector(c) for c in obj.bound_box] if mesh.vertices else []
    bounds = [[round(min(v[i] for v in bbox), 5) for i in range(3)],
              [round(max(v[i] for v in bbox), 5) for i in range(3)]] if bbox else None
    rows.append({
        "name": obj.name, "vertices": len(mesh.vertices), "edges": len(mesh.edges),
        "faces": len(mesh.polygons), "triangles": len(mesh.loop_triangles),
        "boundary_edges": sum(n == 1 for n in edges.values()),
        "nonmanifold_edges": sum(n > 2 for n in edges.values()),
        "loose_edges": sum(tuple(sorted(e.vertices)) not in edges for e in mesh.edges),
        "zero_area_faces": sum(p.area <= 1e-12 for p in mesh.polygons),
        "nonfinite_vertices": sum(not all(math.isfinite(x) for x in v.co) for v in mesh.vertices),
        "face_material_counts": dict(material_faces), "materials": slots,
        "invalid_material_faces": sum(n for i, n in material_faces.items()
                                      if obj.material_slots and i >= len(obj.material_slots)),
        "bounds_world": bounds, "geometry_hash": h.hexdigest(),
        "modifiers": [m.type for m in obj.modifiers],
    })
print("KEFDOMAIN_MEASURE=" + json.dumps({
    "schema_version": 1, "source": "base_mesh", "objects": len(objects),
    "mesh_objects": len(rows), "triangles": total_triangles,
    "lights": sum(o.type == "LIGHT" for o in objects),
    "cameras": sum(o.type == "CAMERA" for o in objects), "meshes": rows,
}, allow_nan=False))
'''

FRAME_CODE = '''
import bpy
from mathutils import Vector
bpy.context.view_layer.update()
points = [o.matrix_world @ Vector(v) for o in bpy.context.scene.objects
          if o.type == "MESH" and not o.hide_get() for v in o.bound_box]
if points:
    lo = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    hi = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.region_3d.view_location = (lo + hi) * 0.5
                space.region_3d.view_distance = max((hi - lo).length * 1.5, 0.1)
                space.region_3d.view_perspective = "ORTHO"
                space.shading.type = "SOLID"
                space.shading.light = "STUDIO"
                space.shading.color_type = "MATERIAL"
                area.tag_redraw()
print("KEFDOMAIN_FRAME_OK")
'''


async def measure(session, tools, goal):
    _, text, error = await call(session, tools, CODE_TOOL, {"code": MEASURE_CODE}, goal)
    if error or "KEFDOMAIN_MEASURE=" not in text:
        raise RuntimeError(f"Mesh measurement failed: {text[:800]}")
    data = json.loads(text.split("KEFDOMAIN_MEASURE=", 1)[1].splitlines()[0])
    if data["mesh_objects"] != len(data["meshes"]):
        raise ValueError("Incomplete mesh measurement.")
    return data


async def frame(session, tools, goal):
    _, text, error = await call(session, tools, CODE_TOOL, {"code": FRAME_CODE}, goal)
    if error or "KEFDOMAIN_FRAME_OK" not in text:
        raise RuntimeError(f"Viewport framing failed: {text[:500]}")


def delta(before, after):
    old = {m["name"]: m for m in before["meshes"]}
    new = {m["name"]: m for m in after["meshes"]}
    changed = [name for name in sorted(old.keys() & new.keys()) if old[name] != new[name]]
    return {
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "changed": changed,
        "triangle_delta": after["triangles"] - before["triangles"],
        "measured_mesh_unchanged": old == new,
    }


def compact_measurement(data, limit=6):
    rows = sorted(data["meshes"], key=lambda m: (-m["triangles"], m["name"]))
    result = {k: data[k] for k in ("mesh_objects", "triangles", "lights", "cameras")}
    result["meshes"] = [{
        "name": m["name"], "v": m["vertices"], "f": m["faces"],
        "boundary": m["boundary_edges"], "nonmanifold": m["nonmanifold_edges"],
        "zero_area": m["zero_area_faces"], "bounds": m["bounds_world"],
        "materials": [(s["index"], s["name"], s["faces"]) for s in m["materials"][:8]],
        "unlisted_slots": max(0, len(m["materials"]) - 8),
        "face_counts": m["face_material_counts"],
    } for m in rows[:limit]]
    result["omitted_meshes"] = max(0, len(rows) - limit)
    return result
