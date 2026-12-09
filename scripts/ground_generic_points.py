"""Resolve Molmo-selected pixels using the calibrated generic Blender camera."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.grounding_contract import summarize_grounding


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not bpy.app.background:
        raise RuntimeError("Run in isolated background Blender.")
    run = args.run.resolve(strict=True)
    review = json.loads((run / "molmo_review.json").read_text(encoding="utf-8"))
    source = Path(review["source"])
    for name, expected in review["source_hashes"].items():
        if digest(source / name) != expected:
            raise ValueError("Source changed after inspection.")
    measured = Path(review["measurements"])
    if digest(measured) != review["measurements_sha256"]:
        raise ValueError("Measurements changed.")
    facts = json.loads(measured.read_text(encoding="utf-8"))
    view = facts["views"][review["view"]]
    image = measured.parent / view["image"]
    if digest(image) != view["sha256"] or digest(image) != review["image_sha256"]:
        raise ValueError("Render hash mismatch.")
    width, height = view["resolution"]
    if [width, height] != review["resolution"] or width != height:
        raise ValueError("Expected matching square orthographic image.")
    bpy.ops.wm.open_mainfile(filepath=str(source / "scene.blend"), use_scripts=False)
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None or camera.data.type != "ORTHO" or scene.render.use_border:
        raise ValueError("Unsupported camera.")
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    camera.data.ortho_scale = view["ortho_scale"]
    matrix = Matrix(view["camera_to_world"])
    camera.matrix_world = matrix
    bpy.context.view_layer.update()
    frame = camera.data.view_frame(scene=scene)
    left, right = min(v.x for v in frame), max(v.x for v in frame)
    bottom, top = min(v.y for v in frame), max(v.y for v in frame)
    forward = (matrix.to_3x3() @ Vector((0, 0, -1))).normalized()
    inverse = matrix.inverted()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    known = {obj["id"] for obj in facts["objects"]}
    tasks = []
    for task in review["tasks"]:
        grounded = []
        for point in task["points"]:
            x, y = point["x"], point["y"]
            if not 0 <= x < width or not 0 <= y < height:
                raise ValueError("Pixel outside calibrated image.")
            local_x = left + (right - left) * x / width
            local_y = top - (top - bottom) * y / height
            origin = matrix @ Vector((local_x, local_y, -camera.data.clip_start))
            hit, location, normal, _, obj, _ = scene.ray_cast(
                depsgraph, origin, forward,
                distance=camera.data.clip_end - camera.data.clip_start,
            )
            record = {"pixel": point, "hit": bool(hit), "object_id": None}
            if hit:
                name = obj.get("kefdomain_id")
                if name not in known:
                    raise ValueError("Unexpected mesh hit.")
                record.update(
                    object_id=name, world_position=list(location),
                    world_normal=list(normal.normalized()),
                    optical_axis_depth=-float((inverse @ location).z),
                )
            grounded.append(record)
        tasks.append({"target": task["target"], "points": grounded})
    result = {
        "completed": True, "source": "blender_raycast", "tasks": tasks,
        "molmo_review_sha256": digest(run / "molmo_review.json"),
        "image_sha256": review["image_sha256"],
        "summary": summarize_grounding(tasks),
    }
    path = run / "grounded_review.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
