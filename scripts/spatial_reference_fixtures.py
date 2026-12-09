"""Author benchmark references independently of the agent and its typed modeling ops."""

import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spatial_worker import camera_settings, preview, seed_scene

from src.spatial_constraints import collect


def part(kind, name, size, position, color, rotation=(0, 0, 0)):
    add = {"cube": bpy.ops.mesh.primitive_cube_add, "sphere": bpy.ops.mesh.primitive_ico_sphere_add,
           "cylinder": bpy.ops.mesh.primitive_cylinder_add, "plane": bpy.ops.mesh.primitive_plane_add}
    add[kind](location=position, rotation=rotation)
    obj = bpy.context.object
    obj.name, obj.scale = name, size
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.)
    obj.data.materials.append(mat)


def irregular():
    mesh = bpy.data.meshes.new("Irregular folded surface")
    mesh.from_pydata([(0, 0, 0), (1.5, 0, .2), (2., .8, .6), (1.1, 1.8, .1),
                      (0, 1.5, .4), (.7, .7, 1.3)], [],
                     [(0, 1, 5), (1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 0, 5)])
    mesh.update()
    obj = bpy.data.objects.new("Fold", mesh)
    bpy.context.scene.collection.objects.link(obj)


def generate(case):
    blue, red, tan = (.12, .42, .8), (.8, .2, .12), (.54, .35, .18)
    if case == "spherical":
        part("sphere", "Shell", (1, 1, 1), (0, 0, 0), blue)
        part("sphere", "Small sphere", (.34, .34, .34), (1.35, 0, .4), red)
    elif case == "planar":
        part("plane", "Lower sheet", (1.6, .8, 1), (0, 0, 0), blue)
        part("plane", "Angled sheet", (.6, .5, 1), (.4, 0, .4), red, (.4, 0, .25))
    elif case == "cylindrical":
        part("cylinder", "Upright drum", (.7, .7, 1.4), (0, 0, 0), blue)
        part("cylinder", "Slanted drum", (.35, .35, .65), (1.1, 0, -.6), red, (.3, .55, 0))
    elif case == "asymmetric":
        irregular()
    elif case == "furniture":
        part("cube", "Seat", (1.1, .6, .09), (0, 0, .8), tan)
        part("cube", "Back", (1.1, .07, .34), (0, .49, 1.19), tan, (-.12, 0, 0))
        for i, (x, y) in enumerate(((-.9, -.44), (.9, -.44), (-.9, .44), (.9, .44))):
            part("cube", f"Leg {i}", (.08, .08, .36), (x, y, .36), blue)
    elif case == "architectural":
        for index, x in enumerate((-1.1, 1.1)):
            part("cube", f"Post {index}", (.16, .22, 1.), (x, 0, 1.), tan)
        part("cube", "Lintel", (1.4, .24, .14), (0, 0, 2.14), red)
        part("cube", "Base", (1.5, .67, .1), (0, 0, -.1), blue)
    elif case == "mechanical":
        part("cube", "Bracket", (1.4, .45, .12), (0, 0, 0), blue)
        for index, x in enumerate((-.92, .92)):
            part("cylinder", f"Pin {index}", (.21, .21, .53), (x, 0, .48), red)
    else:
        raise ValueError(f"Unknown reference fixture {case}")


if __name__ == "__main__":
    output, case = sys.argv[sys.argv.index("--") + 1:]
    output = Path(output)
    seed_scene()
    generate(case)
    report, _ = collect()
    (output / "ground_truth.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "ground_truth.blend"))
    preview(camera_settings(report), output / "reference.png")
