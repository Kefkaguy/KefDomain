"""Scene inspection, scoped protection, and opt-in geometric constraints in Blender."""

import hashlib
import json
from math import acos, degrees, dist, isfinite

import bpy
from mathutils import Vector

from src.spatial_blender import Rejected, evaluated, object_by_id, query, snapshot, surface
from src.spatial_kernel import mesh_delta
from src.spatial_registry import EXTENT, MAX_OBJECTS, MAX_TRIANGLES, MAX_VERTICES


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False).encode()).hexdigest()


def mesh_fingerprint(mesh):
    return fingerprint((mesh.points, mesh.edges, mesh.faces))


def collect():
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    if len(scene.objects) > MAX_OBJECTS or bpy.context.mode != "OBJECT":
        raise Rejected("scene_limit", "Use Object Mode and at most 128 scene objects")
    rows, meshes = {}, {}
    totals = {"base_triangles": 0, "evaluated_triangles": 0,
              "base_vertices": 0, "evaluated_vertices": 0}
    for obj in sorted(scene.objects, key=lambda item: item.name):
        matrix = [list(row) for row in obj.matrix_world]
        if any(not isfinite(x) or abs(x) > EXTENT for row in matrix for x in row):
            raise Rejected("numeric_limit", f"Invalid or out-of-range matrix for {obj.name}")
        row = {"id": obj.name, "type": obj.type, "matrix": matrix,
               "modifiers": [(modifier.name, modifier.type) for modifier in obj.modifiers],
               "parent": obj.parent.name if obj.parent else None}
        if obj.type == "MESH":
            base, final = snapshot(obj.data, obj.matrix_world), evaluated(obj)
            for label, mesh in (("base", base), ("evaluated", final)):
                totals[f"{label}_triangles"] += len(mesh.triangles)
                totals[f"{label}_vertices"] += len(mesh.points)
                if (totals[f"{label}_triangles"] > MAX_TRIANGLES
                        or totals[f"{label}_vertices"] > MAX_VERTICES):
                    raise Rejected("resource_limit", f"Scene exceeds {label} mesh limits")
                if any(not isfinite(x) or abs(x) > EXTENT for p in mesh.points for x in p):
                    raise Rejected("numeric_limit", f"{label} vertices out of range for {obj.name}")
                row[label] = mesh.quality()
                row[f"{label}_sha256"] = mesh_fingerprint(mesh)
            row["materials"] = [(slot.link, slot.material.name, tuple(slot.material.diffuse_color))
                                if slot.material else None for slot in obj.material_slots]
            assignment = [p.material_index for p in obj.data.polygons]
            row["assignment_sha256"] = fingerprint(assignment)
            row["assigned_colors"] = [
                row["materials"][index][2] for index in sorted(set(assignment))
                if index < len(row["materials"]) and row["materials"][index]
            ]
            row["hidden"] = obj.hide_render or obj.hide_viewport
            if any(p.material_index >= max(1, len(obj.material_slots)) for p in obj.data.polygons):
                raise Rejected("invalid_material", f"Invalid face material slot for {obj.name}")
            meshes[obj.name] = (base, final)
        rows[obj.name] = row
    return {"objects": rows, **totals, "source": "Blender base and evaluated geometry"}, meshes


def gap(a, b):
    return dist((0., 0., 0.), [max(0., x0 - y1, y0 - x1)
                               for x0, x1, y0, y1 in zip(*a, *b, strict=True)])


def inside(point, tree, mesh):
    """Parity on three skew rays, for consistently wound, closed surfaces only."""
    low, high = mesh.bounds
    if any(not a < x < b for a, x, b in zip(low, point, high, strict=True)):
        return False
    step = mesh.tolerance * 4
    votes = 0
    for ray in ((1., .317, .739), (.239, 1., .591), (.713, .347, 1.)):
        direction = Vector(ray).normalized()
        current = Vector(point)
        for count in range(257):
            hit, _, _, _ = tree.ray_cast(current, direction)
            if hit is None:
                votes += count % 2
                break
            new = hit + direction * step
            if (new - current).dot(direction) <= 0:
                raise Rejected("collision_indeterminate", "Precision limit during containment")
            current = new
        else:
            raise Rejected("collision_indeterminate", "Containment ray limit exceeded")
    if votes not in (0, 3):
        raise Rejected("collision_indeterminate", "Containment rays disagree")
    return votes == 3


def intersections(a, b=None):
    other = a if b is None else b
    if not a.triangles or not other.triangles:
        raise Rejected("empty_surface", "Intersection constraints require nonempty surfaces")
    if len(a.triangles) + len(other.triangles) > 20_000:
        raise Rejected("resource_limit", "Intersection checks allow 20,000 combined triangles")
    if b is not None and gap(a.bounds, b.bounds) > 0:
        return False
    left = surface(a)
    if b is None:
        # A shared vertex can generate a topological contact in BVH overlap.
        return any(i < j and set(a.triangles[i]).isdisjoint(a.triangles[j])
                   for i, j in left.overlap(left))
    right = surface(b)
    if left.overlap(right):
        return True
    for item, container, tree in ((a, b, right), (b, a, left)):
        if container.quality()["closed_oriented"]:
            components = item.components()
            if len(components) > 128:
                raise Rejected("resource_limit", "Too many components for containment")
            if any(inside(item.points[indices[0]], tree, container) for indices in components):
                return True
    return False


def enforce(before, after, previous, current, constraints, affected):
    old_rows, new_rows = before["objects"], after["objects"]
    changes = {}
    for name in sorted(old_rows.keys() | new_rows.keys()):
        old, new = old_rows.get(name), new_rows.get(name)
        if old == new:
            continue
        if name not in affected or name in constraints.get("protected", []):
            raise Rejected("protected_changed", f"Protected object changed: {name}")
        info = {"status": "modified" if old and new else "added" if new else "removed"}
        if name in current:
            for i, label in enumerate(("base", "evaluated")):
                original = old[label] if old else {}
                for defect in ("degenerate_triangles", "collapsed_edges"):
                    if new[label][defect] > original.get(defect, 0):
                        raise Rejected("degenerate_geometry", f"{name} gained {label} {defect}")
                if name in previous:
                    info[label] = mesh_delta(previous[name][i], current[name][i])
        changes[name] = info

    def meshes(name):
        if name not in current:
            raise Rejected("stale_constraint", f"Constraint refers to absent mesh {name}")
        return current[name]

    def comparisons(name):
        after_meshes = meshes(name)
        if name not in previous:
            raise Rejected("stale_constraint", f"Needs an earlier snapshot for {name}")
        return [mesh_delta(a, b) for a, b in zip(previous[name], after_meshes, strict=True)]

    for name in constraints.get("protected", []):
        if name not in old_rows:
            raise Rejected("stale_constraint", f"No protected object {name}")
    for name in constraints.get("preserve_topology", []):
        if not all(delta["topology_preserved"] for delta in comparisons(name)):
            raise Rejected("topology_changed", f"Connectivity changed for {name}")
    for kind, field in (("max_displacement", "max_displacement"),
                        ("max_edge_strain", "max_edge_strain")):
        if kind in constraints:
            spec = constraints[kind]
            for name in spec["objects"]:
                for delta in comparisons(name):
                    value = delta[field]
                    if value is None or value > spec["limit"]:
                        raise Rejected(kind, f"{name}: {value} exceeds {spec['limit']} or is unmeasurable")

    if after["evaluated_triangles"] > constraints.get("max_triangles", MAX_TRIANGLES):
        raise Rejected("triangle_budget", "Candidate exceeds evaluated triangle budget")
    for name in constraints.get("no_self_intersection", []):
        if intersections(meshes(name)[1]):
            raise Rejected("self_intersection", f"Nonadjacent triangles overlap in {name}")
    for a, b in constraints.get("no_collision", []):
        if a == b or intersections(meshes(a)[1], meshes(b)[1]):
            raise Rejected("collision", f"Surface overlap or containment: {a}, {b}")
    for item in constraints.get("min_clearance", []):
        a, b = item["objects"]
        bounds_a, bounds_b = meshes(a)[1].bounds, meshes(b)[1].bounds
        if not bounds_a or not bounds_b or gap(bounds_a, bounds_b) < item["distance"]:
            raise Rejected("min_clearance", f"Bounding volumes cannot certify clearance: {a}, {b}")
    for item in constraints.get("contact", []):
        name, support = item["target"], item["surface"]
        if name == support or ("up" in item) != ("max_angle" in item):
            raise Rejected("invalid_constraint", "Contact needs distinct objects and both angle fields")
        obj = object_by_id(name)
        evaluated_obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        matrix = evaluated_obj.matrix_world
        anchor = matrix @ Vector(item["anchor"])
        hit = query(object_by_id(support), anchor, max_distance=item["max_gap"])
        if not hit["hit"]:
            raise Rejected("contact", f"{name} anchor is outside the surface gap limit")
        if "up" in item:
            up = matrix.to_3x3() @ Vector(item["up"])
            normal = Vector(hit["normal"])
            cosine = up.normalized().dot(normal.normalized())
            if not up.length or not normal.length or degrees(acos(max(-1., min(1., cosine)))) > (
                item["max_angle"]
            ):
                raise Rejected("orientation", f"{name} up axis failed the surface angle limit")
    return changes
