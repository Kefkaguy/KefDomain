"""Execute locally reviewed Python on a disposable scene copy. NOT a sandbox."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np


def main():
    script, destination, maps, objects_path = sys.argv[sys.argv.index("--") + 1:]
    geometry = {}
    if maps:
        with np.load(maps, allow_pickle=False) as data:
            geometry = {key: data[key] for key in data.files}
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    objects, scene_graph = {}, {}
    if objects_path:
        path = Path(objects_path)
        scene_graph = json.loads((path / "scene_graph.json").read_text(encoding="utf-8"))
        with np.load(path / "object_masks.npz", allow_pickle=False) as data:
            masks, ids = data["masks"], data["ids"].tolist()
        if ids != [row["id"] for row in scene_graph["instances"]]:
            raise ValueError("Object mask IDs do not match graph")
        if masks.shape != (len(ids), *geometry["valid"].shape):
            raise ValueError("Object mask dimensions do not match geometry")
        objects = {row["id"]: {"mask": mask, "metadata": row}
                   for row, mask in zip(scene_graph["instances"], masks, strict=True)}
    scope = {"__name__": "__modeling__", "bpy": bpy, "np": np, "geometry": geometry,
             "objects": objects, "scene_graph": scene_graph}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), scope)
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    if bpy.ops.wm.save_as_mainfile(filepath=destination) != {"FINISHED"}:
        raise RuntimeError("Python candidate was not saved")


if __name__ == "__main__":
    main()
