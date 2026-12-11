"""Measure the spec against Blender's evaluated meshes."""

import json
from math import cos, dist, radians, sin, tau

import bpy
from mathutils import Vector

from src.design_plan import parse_plan
from src.spatial_blender import Rejected, apply, surface
from src.spatial_constraints import intersections


def build(plan):
    for row in parse_plan(json.dumps(plan))["objects"]:
        params = {"id": row["id"], "location": row["location"],
                  "rotation": list(map(radians, row["rotation_deg"]))}
        if row["primitive"] == "mesh":
            apply({"op": "mesh", "params": {**params, "vertices": row["vertices"], "faces": row["faces"]}})
        else:
            apply({"op": "create", "params": {**params, "kind": row["primitive"],
                                             "scale": row["dimensions"]}})
        apply({"op": "material", "params": {"target": row["id"], "rgba": row["color"] + [1.]}})


def surface_gap(a, b):
    left, right = surface(a), surface(b)
    if left.overlap(right):
        return {"gap": 0., "delta": [0., 0., 0.]}
    best = (float("inf"), None)
    for mesh, other, sign in ((a, right, 1), (b, left, -1)):
        for point in mesh.points:
            nearest, _, _, distance = other.find_nearest(point)
            if distance is not None and distance < best[0]:
                best = distance, (nearest - Vector(point)) * sign
    return {"gap": best[0], "delta": list(best[1])} if best[1] is not None else None


def symmetry(mesh, axis):
    tree = surface(mesh)
    plane = (mesh.bounds[0][axis] + mesh.bounds[1][axis]) / 2
    maximum = 0.
    for co in mesh.points:
        point = list(co)
        point[axis] = 2 * plane - point[axis]
        _, _, _, distance = tree.find_nearest(point)
        if distance is None:
            return None
        maximum = max(distance, maximum)
    return maximum


def appearance(obj, rule):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    polygons = evaluated.data.polygons
    if not polygons:
        return None
    if rule["kind"] == "flat":
        return sum(poly.use_smooth for poly in polygons) / len(polygons)
    colors = [slot.material.diffuse_color[:3] if slot.material else None
              for slot in evaluated.material_slots]
    used = {poly.material_index for poly in polygons}
    return max((dist(colors[i], rule["rgb"]) if i < len(colors) and colors[i] is not None else 2.)
               for i in used)


def audit(spec, report, meshes):
    visible = {name: pair[1] for name, pair in meshes.items()
               if pair[1].triangles and not report["objects"][name]["hidden"]}
    transforms = {}
    for name in visible:
        obj = bpy.data.objects[name]
        if obj.parent is None and not (obj.constraints or obj.animation_data):
            transforms[name] = {"location": list(obj.location), "scale": list(obj.scale),
                                "axis_aligned": all(abs(value) < 1e-6
                                                    for value in obj.matrix_world.to_euler())}
    measured = {}
    for rule in spec["checks"]:
        name, kind = rule.get("part"), rule["kind"]
        if name not in visible:
            continue
        if kind in {"contact", "clearance"} and rule["other"] in visible:
            a, b = visible[name], visible[rule["other"]]
            try:
                measured[rule["id"]] = surface_gap(a, b) if kind == "contact" else intersections(a, b)
            except Rejected:
                measured[rule["id"]] = None
        elif kind == "symmetry":
            measured[rule["id"]] = symmetry(visible[name], rule["axis"])
        elif kind in {"palette", "flat"}:
            measured[rule["id"]] = appearance(bpy.data.objects[name], rule)
    return {"transforms": transforms, "rules": measured}


def orbit(frame):
    center, radius = Vector(frame["center"]), frame["radius"]
    directions = [(f"orbit-{i}", (cos(i * tau / 8 - tau / 8), sin(i * tau / 8 - tau / 8), .52))
                  for i in range(8)]
    directions.extend([("top", (0, 0, 1)), ("bottom", (0, 0, -1))])
    for label, direction in directions:
        position = center + Vector(direction).normalized() * 3 * radius
        yield label, {"position": list(position),
                      "rotation": list((center - position).to_track_quat("-Z", "Y")),
                      "scale": 2.4 * radius, "clip_start": max(.000001, radius / 100),
                      "clip_end": radius * 8, "size": 320, "projection": "orthographic"}
