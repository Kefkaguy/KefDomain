"""Execute one trusted, validated geometry job in a disposable Blender process."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.spatial_blender import Rejected, apply, hit_result, surface
from src.spatial_constraints import collect, enforce
from src.spatial_registry import decision

SIZE = 512


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")


def camera_settings(scene_report, direction=(3., -4., 2.8)):
    boxes = [o["evaluated"]["bounds"] for o in scene_report["objects"].values()
             if o["type"] == "MESH" and not o["hidden"] and o["evaluated"]["bounds"]]
    if not boxes:
        center, radius = Vector((0, 0, 0)), 1.
    else:
        low = Vector(tuple(min(box[0][i] for box in boxes) for i in range(3)))
        high = Vector(tuple(max(box[1][i] for box in boxes) for i in range(3)))
        center, radius = (low + high) / 2, max((high - low).length / 2, .0001)
    position = center + Vector(direction).normalized() * 3 * radius
    rotation = (center - position).to_track_quat("-Z", "Y")
    return {"position": list(position), "rotation": list(rotation), "scale": 2.25 * radius,
            "clip_start": max(.000001, radius / 100), "clip_end": radius * 8,
            "size": SIZE, "projection": "orthographic"}


def preview(calibration, path):
    scene = bpy.context.scene
    camera = bpy.data.cameras.new("KefDomain Preview")
    obj = bpy.data.objects.new("KefDomain Preview", camera)
    scene.collection.objects.link(obj)
    scene.camera = obj
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    if calibration.get("projection") == "orthographic":
        camera.type, camera.ortho_scale = "ORTHO", calibration["scale"]
        camera.clip_start, camera.clip_end = calibration["clip_start"], calibration["clip_end"]
        obj.location = calibration["position"]
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = calibration["rotation"]
    else:
        from src.reference_blender import perspective

        perspective(calibration, obj, scene)
        scene.render.resolution_x = calibration["width"]
        scene.render.resolution_y = calibration["height"]
        scene.view_settings.view_transform = "Standard"
    scene.render.use_border = scene.render.use_compositing = scene.render.use_sequencer = False
    scene.render.use_multiview = False
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.show_cavity = True
    if "background_rgb" in calibration:
        rgb = [v / 255 for v in calibration["background_rgb"]]
        scene.display.shading.background_type = "WORLD"
        scene.world.color = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb]
    if calibration.get("surface_texture"):
        scene.display.shading.color_type = "TEXTURE"
        scene.display.shading.light = "FLAT"
        scene.display.shading.show_cavity = False
        scene.display.shading.show_shadows = False
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == "VIEW_3D":
                    space = area.spaces.active
                    space.shading.color_type = "TEXTURE"
                    space.shading.light = "FLAT"
                    space.region_3d.view_perspective = "CAMERA"
    scene.render.filepath = str(path)
    if bpy.ops.render.render(write_still=True) != {"FINISHED"} or not path.is_file():
        raise RuntimeError("Required preview render was not written")


def ground(calibration, points, report, meshes):
    from mathutils import Quaternion

    rotation = Quaternion(calibration["rotation"])
    direction = rotation @ Vector((0., 0., -1.))
    trees = {name: surface(pair[1]) for name, pair in meshes.items()
             if pair[1].triangles and not report["objects"][name]["hidden"]}
    rows = []
    for point in points[:5]:
        x, y = point["x"], point["y"]
        size = calibration["size"]
        if not (0 <= x < size and 0 <= y < size):
            continue
        origin = Vector(calibration["position"]) + rotation @ Vector((
            ((x + .5) / size - .5) * calibration["scale"],
            (.5 - (y + .5) / size) * calibration["scale"],
            -calibration["clip_start"],
        ))
        best = None
        for name, tree in trees.items():
            hit = hit_result(tree.ray_cast(origin, direction, calibration["clip_end"]))
            if hit["hit"] and (best is None or hit["distance"] < best["distance"]):
                best = {**hit, "id": name}
        rows.append({"pixel": [x, y], "selected_label": str(point.get("label", ""))[:100],
                     "blender_hit": best})
    return rows


def seed_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def assembly_checks(spec, after, meshes):
    trees = {name: surface(pair[1]) for name, pair in meshes.items()}
    groups = {}
    for row in spec["objects"]:
        name = row["id"]
        info = after["objects"][name]
        shape = info["evaluated"]
        if (info["parent"] != "Assembly " + row["group"] or not shape["closed_oriented"]
                or (shape["signed_volume"] or 0) <= 0 or shape["components"] != 1):
            raise Rejected("assembly_part", f"{name} is not one closed solid in its group: "
                           f"{shape['components']} components, {shape['boundary_edges']} boundary edges, "
                           f"{shape['nonmanifold_edges']} non-manifold edges, volume {shape['signed_volume']}")
        groups.setdefault(row["group"], []).append(name)

    def probes(mesh):
        yield from (Vector(p) for p in mesh.points)
        yield from (sum((Vector(mesh.points[i]) for i in face), Vector((0, 0, 0))) / len(face)
                    for face in mesh.faces)

    measured = []
    for link in spec["interfaces"]:
        a, b = link["a"], link["b"]
        gaps = [trees[target].find_nearest(p)[3] for name, target in ((a, b), (b, a))
                for p in probes(meshes[name][1])]
        gap = 0. if trees[a].overlap(trees[b]) else min(gaps, default=float("inf"))
        bounds_a, bounds_b = (meshes[key][1].bounds for key in (a, b))
        za, zb = ((box[0][2] + box[1][2]) / 2 for box in (bounds_a, bounds_b))
        side = link["kind"]
        orientation = not ((side == "above" and za < zb) or (side == "below" and za > zb))
        valid_inset = True
        if side == "embed" and "interface_axis" in link:
            valid_inset = all(bounds_b[0][i] - .003 <= bounds_a[0][i] <= bounds_a[1][i] <= bounds_b[1][i] + .003
                              for i in range(3) if i != link["interface_axis"])
        measured.append({**link, "surface_gap": float(gap), "orientation_passed": orientation,
                         **({"inset_within_support": valid_inset} if side == "embed" else {}),
                         "passed": bool(gap <= .018 and orientation and valid_inset)})
    return {"groups": groups, "interfaces": measured, "passed": all(row["passed"] for row in measured)}


def execute(job, directory):
    path = directory / "result.json"
    index = None
    completed = []
    assembly = None
    contract_reports = {}
    try:
        if job["mode"] in {"seed", "reconstruct"}:
            seed_scene()
        before, previous = collect()
        if job["mode"] == "ground":
            rows = ground(job["camera"], job["points"], before, previous)
            write(path, {"status": "accepted", "hits": rows})
            return
        after, current = before, previous
        changes = {}
        if job["mode"] == "apply":
            proposal = decision(json.dumps(job["decision"]), job["revision"])
            constraints = proposal.get("constraints", {})
            affected = set()
            for index, step in enumerate(proposal["operations"]):
                p = step["params"]
                mutation = p.get("id", p.get("target"))
                if step["op"] != "surface_query" and mutation in constraints.get("protected", []):
                    raise Rejected("protected_changed", f"Operation targets protected object {mutation}")
                if step["op"] == "remove" and mutation in affected:
                    raise Rejected("unstable_identity", "Cannot remove a mesh changed in this batch")
                if step["op"] in {"create", "mesh", "duplicate", "implicit_mesh"} and mutation in before["objects"]:
                    raise Rejected("duplicate_id", "Cannot replace an existing identity in the batch")
                result = apply(step)
                affected.update(result["affected"])
                completed.append({"index": index, "operation": step["op"], **result})
                # Intermediate candidates must respect system limits and scoped protection.
                after, current = collect()
                enforce(before, after, previous, current, {"protected": constraints.get(
                    "protected", [])}, affected)
            index = None
            # Resolve declared support relationships on the evaluated spatial geometry
            # before saving. Do not move objects outside the active mutation scope.
            from src.spatial_synthesis import footprint_shift, support_offset
            for rule in job.get("alignment_rules", []):
                if rule["object"] not in affected:
                    continue
                from src.spatial_blender import object_by_id, static_transform

                name, axis = rule["object"], rule["axis"]
                obj = object_by_id(name)
                static_transform(obj)
                low, high = after["objects"][name]["evaluated"]["bounds"]
                extents = [b-a for a,b in zip(low, high)]
                required = rule["min_ratio"] * max(extents[k] for k in range(3) if k != axis)
                if extents[axis] < required:
                    if extents[axis] <= 1e-9 or required / extents[axis] > 10000:
                        raise Rejected("alignment_unsolved", "Extent constraint exceeds scaling budget")
                    factors = [1., 1., 1., 1.]
                    factors[axis] = required / extents[axis] * (1 + 1e-6)
                    center = Vector([(a+b)/2 for a,b in zip(low, high)])
                    obj.matrix_world = (Matrix.Translation(center) @ Matrix.Diagonal(factors)
                                        @ Matrix.Translation(-center) @ obj.matrix_world)
                    bpy.context.view_layer.update()
                    after, current = collect()
                    completed.append({"operation": "solve_alignment", "affected": [name],
                                      "measurement": {"axis": axis, "scale": factors[axis]}})
            attachments = [r for r in job.get("attachment_rules", []) if r["object"] in affected]
            pending = [r for r in job.get("support_rules", []) if r["upper"] in affected]
            if {r["object"] for r in attachments} & {r["upper"] for r in pending}:
                raise Rejected("relationship_conflict", "A part cannot use both support and attachment")
            while attachments:
                moving = {r["object"] for r in attachments}
                ready = [r for r in attachments if r["to"] not in moving]
                if not ready or len({r["object"] for r in ready}) != len(ready):
                    raise Rejected("attachment_cycle", "Structural attachments must have one acyclic parent")
                for rule in ready:
                    params = {key: rule[key] for key in ("path", "at", "anchor", "up", "direction")}
                    params.update(target=rule["object"], surface=rule["to"])
                    result = apply({"op": "attach_path", "params": params})
                    completed.append({"operation": "solve_attachment", **result})
                    bpy.context.view_layer.update()
                    after, current = collect()
                    attachments.remove(rule)
            while pending:
                moving = {r["upper"] for r in pending}
                ready = [r for r in pending if r["lower"] not in moving]
                if not ready:
                    raise Rejected("support_cycle", "Cyclic support relationships cannot be solved")
                if len({r["upper"] for r in ready}) != len(ready):
                    raise Rejected("support_ambiguous", "Automatic placement requires one support per object in a batch")
                for rule in ready:
                    upper, lower = rule["upper"], rule["lower"]
                    if upper not in current or lower not in current:
                        raise Rejected("support_missing", f"Missing support geometry: {upper} / {lower}")
                    from src.spatial_blender import object_by_id, static_transform

                    obj = object_by_id(upper)
                    static_transform(obj)
                    a,b = current[upper][1],current[lower][1]
                    if "uv" in rule:
                        dx,dy = footprint_shift(a.points,b.points,rule["uv"])
                        obj.location.x += dx
                        obj.location.y += dy
                        bpy.context.view_layer.update()
                        after,current = collect()
                        a = current[upper][1]
                    try:
                        delta = support_offset(a.points,b.points,b.triangles)
                    except ValueError as exc:
                        raise Rejected("support_unsolved", f"{upper} / {lower}: {exc}") from exc
                    if abs(delta) > rule["tolerance"] * .5:
                        obj.location.z += delta
                        bpy.context.view_layer.update()
                        after,current = collect()
                    completed.append({"operation":"solve_support","affected":[upper],
                                      "measurement":{"upper":upper,"lower":lower,"delta_z":delta}})
                    pending.remove(rule)
            changes = enforce(before, after, previous, current, constraints, affected)
            if affected and not changes:
                raise Rejected("no_change", "Batch did not produce a measured change")
            from src.geometry_contracts import certify_mesh
            from src.scene_mesh import TriangleMesh

            for name, kind in job.get("geometry_contracts", {}).items():
                if name in changes and name in current:
                    mesh = current[name][1]
                    certificate = certify_mesh(TriangleMesh(mesh.points, mesh.triangles), kind)
                    contract_reports[name] = certificate
                    if certificate["status"] != "certified":
                        raise Rejected("geometry_contract",
                                       f"{name}: {certificate['status']} {kind} — " +
                                       "; ".join(certificate["failures"]))
        camera = camera_settings(after)
        if job["mode"] in {"reconstruct", "reference_baseline"}:
            from src.reference_blender import assemble, ray_measure

            ids = job["ids"]
            if job["mode"] == "reconstruct":
                spec = job["spec"]
                assemble(spec)
                after, current = collect()
                changes = enforce(before, after, previous, current, {}, set(after["objects"]))
                if spec.get("orthogonal_parts"):
                    for name in ids:
                        part = after["objects"][name]["evaluated"]
                        if (not part["closed_oriented"] or not part["signed_volume"]
                                or part["signed_volume"] <= 0 or part["components"] != 1):
                            raise Rejected("open_solid", f"{name} is not one outward closed solid")
                if spec.get("whole_scene_volumes"):
                    for obj in spec["objects"]:
                        part = after["objects"][obj["id"]]["evaluated"]
                        if not part["closed_oriented"] or not (part["signed_volume"] or 0) > 0:
                            raise Rejected("open_solid", f"{obj['id']} is not outward closed geometry")
                if spec.get("semantic_assembly"):
                    assembly = assembly_checks(spec, after, current)
                    failures = [link for link in assembly["interfaces"] if not link["passed"]]
                    if failures:
                        pairs = ", ".join(f"{link['a']} / {link['b']} ({link['surface_gap']:.3f})" for link in failures)
                        raise Rejected("assembly_contact", f"Unresolved assembly interfaces: {pairs}")
                camera = spec["camera"]
            ray_measure(directory / "visibility.npz", camera, ids, after, current)
        if job["mode"] == "reconstruct":
            preview(camera, directory / "preview.png")
        if bpy.ops.wm.save_as_mainfile(filepath=str(directory / "scene.blend")) != {"FINISHED"}:
            raise RuntimeError("Candidate checkpoint was not saved")
        if job["mode"] != "reconstruct":
            preview(camera, directory / "preview.png")
        elif job["spec"].get("orthogonal_parts"):
            preview(camera_settings(after, (-3., 4., -2.)), directory / "alternate.png")
        elif job["spec"].get("whole_scene_volumes") or job["spec"].get("semantic_assembly"):
            preview(camera_settings(after, (4., -.5, 2.)), directory / "alternate.png")
        if job.get("export_snapshot"):
            from src.scene_sync import export_rows

            write(directory / "scene-snapshot.json", export_rows(current))
        write(path, {"status": "accepted", "scene": after, "camera": camera,
                     "geometry_contracts": contract_reports,
                     "operations": completed, "changes": changes, **({"assembly": assembly} if assembly else {})})
    except (ValueError, RuntimeError, OverflowError) as exc:
        write(path, {"status": "rejected", "code": getattr(exc, "code", "geometry_error"),
                     "geometry_contracts": contract_reports,
                     "detail": str(exc)[:700], "operation_index": index,
                     "discarded_operations": completed, **({"assembly": assembly} if assembly else {})})


if __name__ == "__main__":
    job_path = Path(sys.argv[sys.argv.index("--") + 1])
    execute(json.loads(job_path.read_text(encoding="utf-8")), job_path.parent)
