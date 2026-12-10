"""Import evaluated Blender meshes into the persistent spatial registry.

Run in Blender: blender -b trusted.blend -P scripts/sync_scene_space.py -- scene.db
Identity is a persistent Blender custom property; save the .blend separately if needed.
"""
import argparse
import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import bpy

    from src.scene_world import SceneWorld
    from src.spatial_blender import evaluated

    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--namespace", help="Stable V1 run namespace; identities follow native names")
    parser.add_argument("--save-identities", type=Path, help="Optional new .blend with identity properties")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    seen = set()
    with SceneWorld(args.database) as world, world.batch():
        for obj in bpy.context.scene.objects:
            if obj.type != "MESH":
                continue
            identity = (str(uuid5(NAMESPACE_URL, args.namespace+"/"+obj.name))
                        if args.namespace else obj.get("kefdomain_id"))
            if not isinstance(identity, str) or not identity or identity in seen:
                identity = str(uuid4())
                obj["kefdomain_id"] = identity
            mesh = evaluated(obj)
            if not mesh.triangles:
                continue
            seen.add(identity)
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
            world.put_mesh(obj.name, mesh.points, mesh.triangles, object_id=identity,
                           metadata={"source": "blender", "frame": "blender_world_xyz",
                                     "unit_scale": bpy.context.scene.unit_settings.scale_length,
                                     "namespace": args.namespace, "native_id": obj.name,
                                     "display_color": color})
        if args.namespace:
            for row in world.objects():
                if row["metadata"].get("namespace") == args.namespace and row["id"] not in seen:
                    world.delete(row["id"])
        print(world.stats())
    if args.save_identities:
        if args.save_identities.exists():
            raise ValueError("Identity checkpoint must be a new file")
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_identities.resolve()))


if __name__ == "__main__":
    main()
