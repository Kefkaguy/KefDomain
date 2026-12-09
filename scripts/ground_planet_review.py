"""Ground Molmo image points against the actual generated Blender scene."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not bpy.app.background:
        raise RuntimeError("Use an isolated background Blender process.")
    run = args.run.resolve()
    review = json.loads((run / "visual_review.json").read_text(encoding="utf-8"))
    memory = json.loads((run / "scene_memory.json").read_text(encoding="utf-8"))
    hero = memory["views"]["hero"]
    if review["image"] != hero["image"] or hero["image"] != "hero.png":
        raise ValueError("Review must correspond to the hero view.")
    if hashlib.sha256((run / "hero.png").read_bytes()).hexdigest() != review["image_sha256"]:
        raise ValueError("Hero image changed after visual review.")
    bpy.ops.wm.open_mainfile(filepath=str(run / "planet.blend"), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None or camera.data.type != "ORTHO":
        raise ValueError("Expected the original orthographic review camera.")
    if scene.render.use_border:
        raise ValueError("Cropped render is unsupported.")
    bpy.context.view_layer.update()
    matrix = Matrix(hero["camera_to_world"])
    if max(
        abs(matrix[i][j] - camera.matrix_world[i][j])
        for i in range(4) for j in range(4)
    ) > 1e-5:
        raise ValueError("Saved camera pose does not match the hero view.")
    if not math.isclose(camera.data.ortho_scale, hero["ortho_scale"], rel_tol=1e-6):
        raise ValueError("Camera scale changed after generation.")
    width, height = review["resolution"]
    actual_size = [
        int(scene.render.resolution_x * scene.render.resolution_percentage / 100),
        int(scene.render.resolution_y * scene.render.resolution_percentage / 100),
    ]
    if [width, height] != actual_size:
        raise ValueError("Review resolution does not match the render.")
    frame = camera.data.view_frame(scene=scene)
    left, right = min(v.x for v in frame), max(v.x for v in frame)
    bottom, top = min(v.y for v in frame), max(v.y for v in frame)
    forward = (matrix.to_3x3() @ Vector((0, 0, -1))).normalized()
    inverse = matrix.inverted()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    tree_by_object = {
        record[key]: record["tree_id"]
        for record in memory["trees"] for key in ("trunk", "crown")
    }
    points = []
    for point in review["points"]:
        x, y = point["x"], point["y"]
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Point is outside the render.")
        local_x = left + (right - left) * x / width
        local_y = top - (top - bottom) * y / height
        origin = matrix @ Vector((local_x, local_y, -camera.data.clip_start))
        hit, location, normal, _, obj, _ = scene.ray_cast(
            depsgraph, origin, forward, distance=camera.data.clip_end - camera.data.clip_start,
        )
        record = {"image_point": point, "hit": bool(hit), "source": "blender_raycast"}
        if hit:
            name = obj.name
            record.update(
                object=name, tree_id=tree_by_object.get(name),
                world_position=list(location), world_normal=list(normal.normalized()),
                optical_axis_depth=-float((inverse @ location).z),
            )
        points.append(record)
    tree_hits = [p for p in points if p.get("tree_id") is not None]
    unique = sorted({p["tree_id"] for p in tree_hits})
    report = {
        "schema_version": 1, "source": "blender_measured_geometry",
        "image_sha256": review["image_sha256"],
        "model": review["model"], "revision": review["revision"],
        "requested_tree_points": 5, "returned_valid_image_points": len(points),
        "tree_hits": len(tree_hits), "unique_tree_ids": unique,
        "tree_hit_fraction": len(tree_hits) / len(points) if points else None,
        "five_distinct_trees_grounded": len(unique) >= 5,
        "points": points,
        "note": "First visible mesh hit at each approximate AI-selected pixel; scene units.",
    }
    (run / "grounded_review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
