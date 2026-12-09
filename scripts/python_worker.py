"""Execute locally reviewed Python on a disposable scene copy. NOT a sandbox."""

import sys
from pathlib import Path

import bpy
import numpy as np


def main():
    script, destination, maps = sys.argv[sys.argv.index("--") + 1:]
    geometry = {}
    if maps:
        with np.load(maps, allow_pickle=False) as data:
            geometry = {key: data[key] for key in data.files}
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    scope = {"__name__": "__modeling__", "bpy": bpy, "np": np, "geometry": geometry}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), scope)
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    if bpy.ops.wm.save_as_mainfile(filepath=destination) != {"FINISHED"}:
        raise RuntimeError("Python candidate was not saved")


if __name__ == "__main__":
    main()
