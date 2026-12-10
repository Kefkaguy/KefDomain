"""Blender adapter for trusted reconstruction and camera ray measurements."""

from math import pi

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

from src.spatial_blender import create


def hull_object(key, vertices, location):
    body = bmesh.new()
    mesh = bpy.data.meshes.new(key)
    try:
        for point in vertices:
            body.verts.new(point)
        bmesh.ops.convex_hull(body, input=list(body.verts), use_existing_faces=False)
        loose = [vertex for vertex in body.verts if not vertex.link_faces]
        if loose:
            bmesh.ops.delete(body, geom=loose, context="VERTS")
        bmesh.ops.recalc_face_normals(body, faces=list(body.faces))
        body.to_mesh(mesh)
    finally:
        body.free()
    obj = bpy.data.objects.new(key, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    return obj


def assemble(spec):
    for row in spec["objects"]:
        key, kind = row["id"], row["kind"]
        if kind == "sphere":
            objects = [create("create", {"id": key, "kind": "sphere", "segments": 64,
                                         "scale": [2, 2, 2]})]
        elif kind == "patch":
            objects = [create("mesh", {"id": key, "vertices": row["vertices"],
                                       "faces": row["faces"]})]
        elif kind in {"tree_volume", "solid_part"}:
            objects = [create("mesh", {"id": key, "vertices": row["vertices"], "faces": row["faces"],
                                       "location": row["location"]})]
        elif kind == "convex_scene_volume":
            objects = [hull_object(key, row["vertices"], row["location"])]
        elif kind == "observed_surface":
            obj = create("mesh", {"id": key, "vertices": row["vertices"], "faces": row["faces"]})
            obj["evidence_id"] = key
            uv = obj.data.uv_layers.new(name="Reference view")
            for loop in obj.data.loops:
                uv.data[loop.index].uv = row["uv"][loop.vertex_index]
            material = bpy.data.materials.new("Projected reference appearance")
            material.use_nodes = True
            nodes = material.node_tree.nodes
            texture = nodes.new("ShaderNodeTexImage")
            texture.image = bpy.data.images.load(row["texture"])
            texture.image.pack()
            nodes.active = texture
            material.node_tree.links.new(texture.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"])
            obj.data.materials.append(material)
            continue
        else:
            raise ValueError(f"Unknown reconstruction shape: {kind}")
        material = bpy.data.materials.new(key + " sampled color")
        srgb = [v / 255 for v in row["rgb"]]
        rgba = (*(v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in srgb), 1.)
        material.diffuse_color = rgba
        for obj in objects:
            obj["evidence_id"] = key
            obj.data.materials.append(material)
            if kind == "convex_scene_volume":
                obj["semantic_label"] = row["name"]
            if kind == "sphere":
                for face in obj.data.polygons:
                    face.use_smooth = True


def perspective(camera, obj, scene):
    k = camera["intrinsics"]
    width, height = camera["width"], camera["height"]
    aspect = (k[0][0] * width) / (k[1][1] * height)
    scene.render.pixel_aspect_x = max(1., 1 / aspect)
    scene.render.pixel_aspect_y = max(1., aspect)
    obj.data.type = "PERSP"
    obj.data.sensor_fit = "HORIZONTAL"
    obj.data.lens = obj.data.sensor_width * k[0][0]
    obj.data.shift_x = .5 - k[0][2]
    obj.data.shift_y = (k[1][2] - .5) * height / width * aspect
    obj.location = camera["origin"]
    if "rotation_cv" in camera:
        obj.rotation_mode = "QUATERNION"
        rotation = Matrix(camera["rotation_cv"]) @ Matrix.Diagonal(Vector((1, -1, -1)))
        obj.rotation_quaternion = rotation.to_quaternion()
    else:
        obj.rotation_euler = (pi / 2, 0, 0)
    obj.data.clip_end = max(100., obj.location.length + 10.)


def ray_measure(path, camera, ids, report, meshes):
    vertices, triangles, owners = [], [], []
    lookup = {key: index for index, key in enumerate(ids, 1)}
    for name, (_, mesh) in meshes.items():
        if report["objects"][name]["hidden"]:
            continue
        label = next((lookup[key] for key in ids if name == key or name.startswith((key + "_", key + "."))),
                     len(ids) + 1)
        offset = len(vertices)
        vertices.extend(mesh.points)
        triangles.extend(tuple(index + offset for index in face) for face in mesh.triangles)
        owners.extend([label] * len(mesh.triangles))
    ortho = camera.get("projection") == "orthographic"
    if ortho:
        width = height = camera["size"]
        rotation = Quaternion(camera["rotation"])
        origin = Vector(camera["position"])
        ray = rotation @ Vector((0, 0, -1))
    else:
        width, height = camera["width"], camera["height"]
        k = camera["intrinsics"]
        origin = Vector(camera["origin"])
        rotation_cv = Matrix(camera.get("rotation_cv", ((1, 0, 0), (0, 0, 1), (0, -1, 0))))
        forward = rotation_cv @ Vector((0, 0, 1))
        dx = ((np.arange(width) + .5) / width - k[0][2]) / k[0][0]
        dy = ((np.arange(height) + .5) / height - k[1][2]) / k[1][1]
    labels = np.zeros((height, width), dtype=np.uint8)
    depth = np.zeros((height, width), dtype=np.float32)
    if triangles:
        tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
        for y, x in np.ndindex(labels.shape):
            if ortho:
                start = origin + rotation @ Vector((((x + .5) / width - .5) * camera["scale"],
                        (.5 - (y + .5) / height) * camera["scale"], -camera["clip_start"]))
            else:
                start = origin
                ray = rotation_cv @ Vector((dx[x], dy[y], 1))
            hit, _, index, _ = tree.ray_cast(start, ray)
            if index is not None:
                labels[y, x] = owners[index]
                if not ortho:
                    depth[y, x] = (hit - origin).dot(forward)
    np.savez_compressed(path, labels=labels, depth=depth)
