"""Transfer evaluated geometry without reopening Blender."""
import json
from uuid import NAMESPACE_URL, uuid5


def export_rows(meshes):
    import bpy

    scene = bpy.context.scene
    rows = []
    for name, (_, mesh) in sorted(meshes.items()):
        if not mesh.triangles:
            continue
        obj = scene.objects[name]
        color = [0.62, 0.69, 0.78, 1]
        slots = obj.material_slots
        if slots:
            counts = {i: 0 for i in range(len(slots))}
            for face in obj.data.polygons:
                if face.material_index in counts:
                    counts[face.material_index] += 1
            material = slots[max(counts, key=counts.get)].material
            if material:
                color = list(material.diffuse_color)
        rows.append({"name": name, "vertices": mesh.points, "triangles": mesh.triangles,
                     "unit_scale": scene.unit_settings.scale_length, "display_color": color})
    return rows


def import_snapshot(path, database, namespace):
    from src.scene_world import SceneWorld

    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError("Invalid evaluated snapshot")
    seen = set()
    with SceneWorld(database) as world, world.batch():
        for row in rows:
            name = row["name"]
            identity = str(uuid5(NAMESPACE_URL, namespace+"/"+name))
            if identity in seen:
                raise ValueError("Duplicate snapshot identity")
            seen.add(identity)
            world.put_mesh(name, row["vertices"], row["triangles"], object_id=identity,
                           metadata={"source": "blender", "frame": "blender_world_xyz",
                                     "unit_scale": row["unit_scale"], "namespace": namespace,
                                     "native_id": name, "display_color": row["display_color"]})
        for row in world.objects():
            if row["metadata"].get("namespace") == namespace and row["id"] not in seen:
                world.delete(row["id"])
