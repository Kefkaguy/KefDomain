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


def camera_frame(scene_report):
    boxes = [o["evaluated"]["bounds"] for o in scene_report["objects"].values()
             if o["type"] == "MESH" and not o["hidden"] and o["evaluated"]["bounds"]]
    if not boxes:
        return Vector((0, 0, 0)), 1.
    low = Vector(tuple(min(box[0][i] for box in boxes) for i in range(3)))
    high = Vector(tuple(max(box[1][i] for box in boxes) for i in range(3)))
    return (low + high) / 2, max((high - low).length / 2, .0001)


def camera_settings(scene_report, direction=(3., -4., 2.8)):
    center, radius = camera_frame(scene_report)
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
    scene.render.resolution_x = scene.render.resolution_y = calibration.get("size", SIZE)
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
        if job["mode"] in {"seed", "reconstruct", "design_build", "design_assembly"}:
            seed_scene()
        before, previous = collect()
        if job["mode"] == "ground":
            rows = ground(job["camera"], job["points"], before, previous)
            write(path, {"status": "accepted", "hits": rows})
            return
        after, current = before, previous
        changes = {}
        if job["mode"] == "design_build":
            from src.design_blender import build

            build(job["plan"])
            after, current = collect()
            changes = enforce(before, after, previous, current, {}, set(after["objects"]))
        if job["mode"] == "design_assembly":
            from src.reference_blender import assemble

            assemble(job["assembly"], parent_parts=False)
            after, current = collect()
            changes = enforce(before, after, previous, current, {}, set(after["objects"]))
        if job["mode"] == "apply":
            proposal = decision(json.dumps(job["decision"]), job["revision"])
            constraints = proposal.get("constraints", {})
            affected = set()
            unscaled_primitives = set()
            for index, step in enumerate(proposal["operations"]):
                p = step["params"]
                mutation = p.get("id", p.get("target"))
                if step["op"] == "create" and p["kind"] in {"box", "cylinder"} and "scale" not in p:
                    unscaled_primitives.add(mutation)
                elif "scale" in p:
                    unscaled_primitives.discard(mutation)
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
            from src.spatial_synthesis import footprint_shift
            from src.support_geometry import support_measurement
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
            from src.scene_mesh import TriangleMesh
            from src.spatial_blender import fit_span, object_by_id, static_transform
            from src.spatial_synthesis import attachment_delta, span_endpoints

            pending = []
            for kind, key, child_key, parents in (
                ("path", "attachment_rules", "object", ("to",)),
                ("surface", "surface_attachment_rules", "child", ("parent",)),
                ("support", "support_rules", "upper", ("lower",)),
                ("span", "span_rules", "object", ("start", "end")),
            ):
                for rule in job.get(key, []):
                    if rule[child_key] in affected:
                        pending.append((kind, rule, rule[child_key], tuple(rule[k] for k in parents)))
            if len({row[2] for row in pending}) != len(pending):
                raise Rejected("relationship_conflict","One automatic placement per object")
            while pending:
                moving = {row[2] for row in pending}
                ready = [row for row in pending if moving.isdisjoint(row[3])]
                if not ready:
                    raise Rejected("placement_cycle","Cyclic placement relationships")
                for kind,rule,child,parents in ready:
                    parent = parents[0]
                    if child not in current or not set(parents).issubset(current):
                        raise Rejected("placement_missing",f"Missing geometry: {child} / {parents}")
                    if kind == "span":
                        endpoints = [current[name][1] for name in parents]
                        hits = span_endpoints(*(TriangleMesh(m.points, m.triangles) for m in endpoints), rule)
                        width = fit_span(object_by_id(child), *map(Vector, hits),
                                         default_width=child in unscaled_primitives)
                        completed.append({"operation": "solve_span", "affected": [child],
                                          "measurement": {"endpoints": [list(p) for p in hits],
                                                          "cross_section": width}})
                    elif kind == "path":
                        params = {key:rule[key] for key in ("path","at","anchor","up","direction")}
                        params.update(target=child,surface=parent)
                        result = apply({"op":"attach_path","params":params})
                        completed.append({"operation":"solve_attachment",**result})
                    else:
                        obj = object_by_id(child)
                        static_transform(obj)
                        a,b = current[child][1],current[parent][1]
                        if kind == "surface":
                            shift = attachment_delta(a.points,TriangleMesh(b.points,b.triangles),rule)
                            obj.location += Vector(shift)
                            measurement = {"child":child,"parent":parent,"delta":list(shift)}
                        else:
                            if "uv" in rule:
                                dx,dy = footprint_shift(a.points,b.points,rule["uv"])
                                obj.location.x += dx
                                obj.location.y += dy
                                bpy.context.view_layer.update()
                                after,current = collect()
                                a = current[child][1]
                            measurement = support_measurement(
                                a.points, a.triangles, b.points, b.triangles,
                                min_fraction=rule.get("min_fraction", .05))
                            measurement.update(upper=child, lower=parent)
                            if measurement["status"] != "supported":
                                error = Rejected("support_unsuitable",
                                    f"{child} / {parent}: {measurement['status']}; "
                                    f"contact fraction {measurement['fraction']:.6g}; "
                                    "inspect actual seat and base geometry")
                                error.support_diagnostic = measurement
                                raise error
                            delta = measurement["delta_z"]
                            if abs(delta) > rule["tolerance"]*.5:
                                obj.location.z += delta
                        completed.append({"operation":"solve_"+("attachment" if kind=="surface" else kind),
                                          "affected":[child],"measurement":measurement})
                    bpy.context.view_layer.update()
                    after,current = collect()
                    pending.remove((kind,rule,child,parents))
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
            # A valid solid can still float. Reject a failed joint before publication.
            from src.shape_analysis import contact

            meshes = {}
            for rule in job.get("contact_rules", []):
                a, b = rule["objects"]
                if affected.isdisjoint((a, b)) or a not in current or b not in current:
                    continue  # Partial batch: the missing endpoint is still a plan obligation.
                for name in (a, b):
                    if name not in meshes:
                        mesh = current[name][1]
                        meshes[name] = TriangleMesh(mesh.points, mesh.triangles)
                result = contact(meshes[a], meshes[b], 250000, rule["tolerance"])
                if result["status"] != "surface_contact":
                    raise Rejected("contact_unsatisfied",
                                   f"{a} / {b}: {result['status']}, gap bounds "
                                   f"[{result['lower_bound']:.6g}, {result['upper_bound']:.6g}], "
                                   f"tolerance {rule['tolerance']}. Correct the placement in this batch.")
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
        design = {}
        if "design_spec" in job:
            from src.design_blender import audit, orbit

            design = audit(job["design_spec"], after, current)
            center, radius = camera_frame(after)
            design["frame"] = job.get("design_frame") or {"center": list(center), "radius": radius}
            design["views"] = []
            if job.get("design_views"):
                for label, view in orbit(design["frame"]):
                    preview(view, directory / f"{label}.png")
                    design["views"].append(label)
            if job.get("design_camera"):
                preview(job["design_camera"], directory / "reference-view.png")
                design["reference_view"] = "reference-view.png"
                if job.get("design_reference_ids"):
                    from src.reference_blender import ray_measure

                    ray_measure(directory / "reference-visibility.npz", job["design_camera"],
                                job["design_reference_ids"], after, current)
        if job.get("export_snapshot"):
            from src.scene_sync import export_rows

            write(directory / "scene-snapshot.json", export_rows(current))
        write(path, {"status": "accepted", "scene": after, "camera": camera,
                     "geometry_contracts": contract_reports,
                     "operations": completed, "changes": changes, **({"assembly": assembly} if assembly else {}),
                     **({"design": design} if design else {})})
    except (ValueError, RuntimeError, OverflowError) as exc:
        write(path, {"status": "rejected", "code": getattr(exc, "code", "geometry_error"),
                     "geometry_contracts": contract_reports,
                     "detail": str(exc)[:700], "operation_index": index,
                     "discarded_operations": completed,
                     **({"support_diagnostic": exc.support_diagnostic}
                        if hasattr(exc, "support_diagnostic") else {}),
                     **({"assembly": assembly} if assembly else {})})


if __name__ == "__main__":
    job_path = Path(sys.argv[sys.argv.index("--") + 1])
    execute(json.loads(job_path.read_text(encoding="utf-8")), job_path.parent)
