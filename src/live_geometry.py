"""Fixed, asset-independent Blender measurements; not model-generated code."""

import hashlib
import json

from src.blender_bridge import CODE_TOOL, call

MEASURE_CODE = '''
import bpy, json, math
from mathutils import Vector
bpy.context.view_layer.update()
objects = list(bpy.context.scene.objects)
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
    edges = {}
    material_faces = {}
    for p in mesh.polygons:
        material_faces[p.material_index] = material_faces.get(p.material_index, 0) + 1
        for e in p.edge_keys:
            key = tuple(sorted(e))
            edges[key] = edges.get(key, 0) + 1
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
        "bounds_world": bounds, "matrix_world": [list(row) for row in obj.matrix_world],
        "modifiers": [m.type for m in obj.modifiers],
    })
print("KEFDOMAIN_MEASURE=" + json.dumps({
    "schema_version": 1, "source": "base_mesh", "objects": len(objects),
    "mesh_objects": len(rows), "triangles": total_triangles,
    "lights": sum(o.type == "LIGHT" for o in objects),
    "cameras": sum(o.type == "CAMERA" for o in objects), "meshes": rows,
}, allow_nan=False))
'''

# Read geometry in bounded pages using only allowed Blender and JSON APIs.
# Hash it on the host, outside the add-on's restricted execution environment.
GEOMETRY_PAGE_CODE = '''
import bpy, json
requests = json.loads(KEFDOMAIN_REQUESTS)
rows = []
for name, kind, start, count in requests:
    obj = bpy.context.scene.objects.get(name)
    if obj is None or obj.type != "MESH":
        raise ValueError("Mesh disappeared during inspection")
    mesh = obj.data
    if kind == "vertices":
        records = [list(mesh.vertices[i].co) for i in range(start, start + count)]
    elif kind == "edges":
        records = [list(mesh.edges[i].vertices) for i in range(start, start + count)]
    elif kind == "faces":
        records = []
        for i in range(start, start + count):
            p = mesh.polygons[i]
            if len(p.vertices) > 1024:
                raise ValueError("Face exceeds inspection page limit")
            records.append([p.material_index, list(p.vertices)])
    else:
        raise ValueError("Unknown measurement kind")
    rows.append([name, kind, start, records])
print("KEFDOMAIN_GEOMETRY=" + json.dumps(rows, separators=(",", ":"), allow_nan=False))
'''


def geometry_pages(meshes, page_size=256):
    """Batch small meshes together; split large ones into bounded record pages."""
    if type(page_size) is not int or page_size < 1:
        raise ValueError("Invalid page size.")
    page, remaining = [], page_size
    for mesh in meshes:
        for kind in ("vertices", "edges", "faces"):
            start = 0
            while start < mesh[kind]:
                count = min(remaining, mesh[kind] - start)
                page.append([mesh["name"], kind, start, count])
                start += count
                remaining -= count
                if remaining == 0:
                    yield page
                    page, remaining = [], page_size
    if page:
        yield page


def digest_records(hasher, kind, records):
    """Canonical record stream, independent of transport page boundaries."""
    for record in records:
        hasher.update(json.dumps([kind, record], separators=(",", ":"), allow_nan=False).encode())
        hasher.update(b"\\n")


def apply_geometry_page(hashes, requests, rows):
    if not isinstance(rows, list) or len(rows) != len(requests):
        raise ValueError("Incomplete geometry page.")
    for (name, kind, start, count), row in zip(requests, rows, strict=True):
        if not isinstance(row, list) or len(row) != 4 or row[:3] != [name, kind, start]:
            raise ValueError("Unexpected geometry page identity.")
        if not isinstance(row[3], list) or len(row[3]) != count:
            raise ValueError("Incomplete geometry records.")
        digest_records(hashes[name], kind, row[3])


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
    # Deterministic ordering is a host responsibility, outside MCP safe mode.
    data["meshes"].sort(key=lambda mesh: mesh["name"])
    hashes = {mesh["name"]: hashlib.sha256() for mesh in data["meshes"]}
    for mesh in data["meshes"]:
        digest_records(hashes[mesh["name"]], "matrix_world", mesh["matrix_world"])
    for requests in geometry_pages(data["meshes"]):
        # Embed a quoted JSON string, never interpolate executable object names.
        code = GEOMETRY_PAGE_CODE.replace(
            "KEFDOMAIN_REQUESTS", repr(json.dumps(requests)), 1,
        )
        _, text, error = await call(session, tools, CODE_TOOL, {"code": code}, goal)
        if error or "KEFDOMAIN_GEOMETRY=" not in text:
            raise RuntimeError(f"Geometry page failed: {text[:800]}")
        rows = json.loads(text.split("KEFDOMAIN_GEOMETRY=", 1)[1].splitlines()[0])
        apply_geometry_page(hashes, requests, rows)
    for mesh in data["meshes"]:
        mesh["geometry_hash"] = hashes[mesh["name"]].hexdigest()
    data["geometry_hash_algorithm"] = "sha256-canonical-records-v2"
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
