"""Export a SceneWorld snapshot using a right-handed Z-up meter frame."""

import json
import struct
from math import isfinite

FORMAT = "kefdomain.mesh-scene/1"
AXES = {
    "canonical": ("right", "Z", "(x,y,z)"),
    "gltf": ("right", "Y", "(x,z,-y)"),
    "unity": ("left", "Y", "(x,z,y)"),
    "roblox": ("right", "Y", "(x,z,-y)"),
}


def export_scene(world, target="canonical", *, meters_per_unit=None):
    if target not in AXES:
        raise ValueError("Unknown mesh exchange coordinate convention")
    if target == "roblox" and meters_per_unit is None:
        raise ValueError("Set meters per stud explicitly for Roblox")
    meters_per_unit = 1 if meters_per_unit is None else meters_per_unit
    if not isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("Target unit scale must be positive and finite")
    handedness, up, mapping = AXES[target]
    out = []
    for obj in world.objects():
        metadata = obj["metadata"]
        if metadata.get("frame", "canonical_xyz") not in ("blender_world_xyz", "canonical_xyz"):
            raise ValueError(f"Unknown source frame for {obj['name']}")
        scale = metadata.get("unit_scale", 1) / meters_per_unit
        if not isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid source unit scale for {obj['name']}")
        geometry = world.geometry(obj["id"])
        points = []
        for x, y, z in geometry["vertices"]:
            point = (x, y, z) if target == "canonical" else (x, z, y if target == "unity" else -y)
            points.append(tuple(v * scale for v in point))
        triangles = geometry["triangles"]
        if handedness == "left":
            triangles = [(a, c, b) for a, b, c in triangles]
        out.append({"id": obj["id"], "name": obj["name"], "revision": obj["revision"],
                    "vertices": points, "triangles": triangles,
                    "color": metadata.get("display_color", [.62, .69, .78, 1])})
    return {"format": FORMAT, "coordinate_system": {"handedness": handedness, "up": up,
            "meters_per_unit": meters_per_unit, "mapping_from_canonical": mapping},
            "capabilities": ["static_triangles", "persistent_ids", "revisions"],
            "objects": out}


def write_snapshot(path, snapshot):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, separators=(",", ":"), allow_nan=False)


def write_unity_snapshot(path, snapshot):
    if snapshot["coordinate_system"]["mapping_from_canonical"] != AXES["unity"][2]:
        raise ValueError("Unity snapshot requires Unity axes")
    if snapshot["coordinate_system"]["meters_per_unit"] != 1:
        raise ValueError("Unity snapshot requires meter scale")
    objects = [{"id": obj["id"], "name": obj["name"], "revision": obj["revision"],
                "xyz": [value for vertex in obj["vertices"] for value in vertex],
                "indices": [value for triangle in obj["triangles"] for value in triangle],
                "color": obj["color"]} for obj in snapshot["objects"]]
    write_snapshot(path, {"format": "kefdomain.unity-mesh-scene/1", "objects": objects})


def write_glb(path, snapshot):
    """Write glTF 2.0 static geometry in its required right-handed, Y-up meter frame."""
    if snapshot["coordinate_system"]["mapping_from_canonical"] != AXES["gltf"][2] or (
        snapshot["coordinate_system"]["meters_per_unit"] != 1
    ):
        raise ValueError("glTF requires Y-up right-handed coordinates in meters")
    document = {"asset": {"version": "2.0", "generator": "KefDomain"}, "scene": 0,
                "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [],
                "accessors": [], "bufferViews": []}
    buffer = bytearray()

    def accessor(data, target, component, count, kind, **bounds):
        view_index = len(document["bufferViews"])
        index = len(document["accessors"])
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(buffer),
                                        "byteLength": len(data), "target": target})
        buffer.extend(data)
        document["accessors"].append({"bufferView": view_index, "componentType": component,
                                      "count": count, "type": kind, **bounds})
        return index

    for index, obj in enumerate(snapshot["objects"]):
        vertices = obj["vertices"]
        positions = b"".join(struct.pack("<3f", *vertex) for vertex in vertices)
        actual = tuple(struct.iter_unpack("<3f", positions))
        axes = tuple(zip(*actual, strict=True))
        position_accessor = accessor(positions, 34962, 5126, len(vertices), "VEC3",
                                     min=[min(axis) for axis in axes], max=[max(axis) for axis in axes])
        triangles = obj["triangles"]
        indices = b"".join(struct.pack("<3I", *face) for face in triangles)
        index_accessor = accessor(indices, 34963, 5125, len(triangles) * 3, "SCALAR")
        material = {"pbrMetallicRoughness": {"baseColorFactor": obj["color"], "metallicFactor": 0}}
        if obj["color"][3] < 1:
            material["alphaMode"] = "BLEND"
        document["materials"].append(material)
        document["meshes"].append({"name": obj["name"], "primitives": [
            {"attributes": {"POSITION": position_accessor}, "indices": index_accessor, "material": index}
        ]})
        document["nodes"].append({"name": obj["name"], "mesh": index,
                                  "extras": {"kefdomain_id": obj["id"], "revision": obj["revision"]}})
        document["scenes"][0]["nodes"].append(index)
    if buffer:
        document["buffers"] = [{"byteLength": len(buffer)}]
    else:
        for key in ("bufferViews", "accessors", "nodes", "meshes", "materials"):
            del document[key]
        document["scenes"] = [{}]
    payload = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    payload += b" " * (-len(payload) % 4)
    size = 20 + len(payload) + (8 + len(buffer) if buffer else 0)
    with path.open("xb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, size))
        stream.write(struct.pack("<I4s", len(payload), b"JSON"))
        stream.write(payload)
        if buffer:
            stream.write(struct.pack("<I4s", len(buffer), b"BIN\0"))
            stream.write(buffer)
