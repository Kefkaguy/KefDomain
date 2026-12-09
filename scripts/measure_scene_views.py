"""Read-only inspection and multi-view rendering of a generated generic Blender scene."""

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_scene import inspect

from src.scene_plan import validate_scene
from src.spatial_inspection import aabb_distance

VIEWS = {
    "negative_y": (4, -6, 3),
    "positive_y": (4, 6, 3),
    "positive_x": (1, 0, 0.15),
    "top": (0, 0, 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not bpy.app.background:
        raise RuntimeError("Use isolated background Blender.")
    source = args.source_dir.resolve(strict=True)
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if report.get("passed") is not True or report.get("completed") is not True:
        raise ValueError("Expected a completed generic scene.")
    plan = validate_scene(json.dumps(report["plan"]))
    bpy.ops.wm.open_mainfile(filepath=str(source / "scene.blend"), use_scripts=False)
    bpy.context.view_layer.update()
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    objects = {obj.get("kefdomain_id"): obj for obj in meshes}
    if len(objects) != len(meshes) or set(objects) != {s["id"] for s in plan["objects"]}:
        raise ValueError("Source IDs do not match its plan.")
    records = []
    for spec in plan["objects"]:
        obj = objects[spec["id"]]
        record = inspect(obj, spec)
        if record["issues"]:
            raise ValueError(f"Source geometry check failed: {spec['id']}")
        matrix = obj.matrix_world
        local_low = Vector([min(v.co[i] for v in obj.data.vertices) for i in range(3)])
        local_high = Vector([max(v.co[i] for v in obj.data.vertices) for i in range(3)])
        middle = (local_low + local_high) / 2
        low_end, high_end = middle.copy(), middle.copy()
        low_end.z, high_end.z = local_low.z, local_high.z
        record.update(
            local_z_axis_world=list((matrix.to_3x3() @ Vector((0, 0, 1))).normalized()),
            local_z_minus_world=list(matrix @ low_end),
            local_z_plus_world=list(matrix @ high_end),
            world_center=list(matrix @ middle),
        )
        records.append(record)
    lower = Vector([min(r["world_aabb_min"][i] for r in records) for i in range(3)])
    upper = Vector([max(r["world_aabb_max"][i] for r in records) for i in range(3)])
    center = (lower + upper) / 2
    span = max((upper - lower).length, 1.0)
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None or camera.data.type != "ORTHO":
        raise ValueError("Expected saved orthographic studio camera.")
    camera.data.ortho_scale = span * 1.10
    scene.render.resolution_x = 384
    scene.render.resolution_y = 384
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    views = {}
    for name, direction in VIEWS.items():
        camera.location = center + Vector(direction).normalized() * span * 2
        camera.rotation_euler = (
            (0, 0, 0) if name == "top"
            else (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        )
        bpy.context.view_layer.update()
        image = destination / f"{name}.png"
        scene.render.filepath = str(image)
        bpy.ops.render.render(write_still=True)
        views[name] = {
            "image": image.name, "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            "camera_to_world": [list(row) for row in camera.matrix_world],
            "ortho_scale": camera.data.ortho_scale, "resolution": [384, 384],
        }
    gaps = [
        {"a": a["id"], "b": b["id"], "aabb_distance": aabb_distance(a, b)}
        for a, b in combinations(records, 2)
    ]
    result = {
        "completed": True, "objects": records, "views": views,
        "aabb_distances": gaps, "collision_tested": False,
        "note": "AABB distance is a lower bound; zero does not establish mesh contact.",
    }
    (destination / "measurements.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
