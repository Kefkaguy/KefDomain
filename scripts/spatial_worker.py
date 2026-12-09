"""Execute one trusted, validated geometry job in a disposable Blender process."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.spatial_blender import Rejected, apply, hit_result, surface
from src.spatial_constraints import collect, enforce
from src.spatial_registry import decision

SIZE = 512


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")


def camera_settings(scene_report):
    boxes = [o["evaluated"]["bounds"] for o in scene_report["objects"].values()
             if o["type"] == "MESH" and not o["hidden"] and o["evaluated"]["bounds"]]
    if not boxes:
        center, radius = Vector((0, 0, 0)), 1.
    else:
        low = Vector(tuple(min(box[0][i] for box in boxes) for i in range(3)))
        high = Vector(tuple(max(box[1][i] for box in boxes) for i in range(3)))
        center, radius = (low + high) / 2, max((high - low).length / 2, .0001)
    position = center + Vector((3., -4., 2.8)).normalized() * 3 * radius
    rotation = (center - position).to_track_quat("-Z", "Y")
    return {"position": list(position), "rotation": list(rotation), "scale": 2.25 * radius,
            "clip_start": max(.000001, radius / 100), "clip_end": radius * 8,
            "size": SIZE, "projection": "orthographic"}


def preview(calibration, path):
    scene = bpy.context.scene
    camera = bpy.data.cameras.new("KefDomain Preview")
    camera.type, camera.ortho_scale = "ORTHO", calibration["scale"]
    camera.clip_start, camera.clip_end = calibration["clip_start"], calibration["clip_end"]
    obj = bpy.data.objects.new("KefDomain Preview", camera)
    scene.collection.objects.link(obj)
    obj.location = calibration["position"]
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = calibration["rotation"]
    scene.camera = obj
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.use_border = scene.render.use_compositing = scene.render.use_sequencer = False
    scene.render.use_multiview = False
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.show_cavity = True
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


def execute(job, directory):
    path = directory / "result.json"
    index = None
    completed = []
    try:
        if job["mode"] == "seed":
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
                if step["op"] in {"create", "mesh", "duplicate"} and mutation in before["objects"]:
                    raise Rejected("duplicate_id", "Cannot replace an existing identity in the batch")
                result = apply(step)
                affected.update(result["affected"])
                completed.append({"index": index, "operation": step["op"], **result})
                # Intermediate candidates must respect system limits and scoped protection.
                after, current = collect()
                enforce(before, after, previous, current, {"protected": constraints.get(
                    "protected", [])}, affected)
            index = None
            changes = enforce(before, after, previous, current, constraints, affected)
            if affected and not changes:
                raise Rejected("no_change", "Batch did not produce a measured change")
        camera = camera_settings(after)
        if bpy.ops.wm.save_as_mainfile(filepath=str(directory / "scene.blend")) != {"FINISHED"}:
            raise RuntimeError("Candidate checkpoint was not saved")
        preview(camera, directory / "preview.png")
        write(path, {"status": "accepted", "scene": after, "camera": camera,
                     "operations": completed, "changes": changes})
    except (ValueError, RuntimeError, OverflowError) as exc:
        write(path, {"status": "rejected", "code": getattr(exc, "code", "geometry_error"),
                     "detail": str(exc)[:700], "operation_index": index,
                     "discarded_operations": completed})


if __name__ == "__main__":
    job_path = Path(sys.argv[sys.argv.index("--") + 1])
    execute(json.loads(job_path.read_text(encoding="utf-8")), job_path.parent)
