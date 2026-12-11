"""Blender adapter for trusted reconstruction and camera ray measurements."""

from math import ceil, cos, pi, sin, tau

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

from src.spatial_blender import create, snapshot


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


def network_object(key, center, segments):
    """Convert overlapping variable-width implicit tubes into one editable mesh."""
    data = bpy.data.metaballs.new(key + " network fit")
    proxy = bpy.data.objects.new(key + " temporary", data)
    bpy.context.scene.collection.objects.link(proxy)
    radii = np.array([r for _, _, a, b in segments for r in (a, b)])
    points = np.array([p for a, b, _, _ in segments for p in (a, b)])
    extent = np.ptp(points, axis=0).max()
    data.resolution = max(.0018, extent / 360, min(.008, float(np.percentile(radii, 25)) * .4))
    data.render_resolution = data.resolution
    data.threshold = .65
    minimum = 1.4 * data.resolution
    samples = {}
    try:
        for a, b, r0, r1 in segments:
            start, end = Vector(a) - center, Vector(b) - center
            spacing = .67 * max(minimum, min(r0, r1))
            count = max(1, ceil((end - start).length / spacing))
            for i in range(count + 1):
                t = i / count
                centerline = start.lerp(end, t)
                position = tuple(round(v, 6) for v in centerline)
                radius = max(minimum, r0 * (1 - t) + r1 * t)
                samples[position] = max(radius, samples.get(position, 0))
        for position, radius in samples.items():
            sphere = data.elements.new(type="BALL")
            sphere.co = position
            sphere.radius = 1.52 * radius
        bpy.context.view_layer.update()
        evaluated = proxy.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = bpy.data.meshes.new_from_object(evaluated)
    finally:
        bpy.data.objects.remove(proxy, do_unlink=True)
        bpy.data.metaballs.remove(data)
    body = bmesh.new()
    try:
        body.from_mesh(mesh)
        bmesh.ops.remove_doubles(body, verts=list(body.verts), dist=extent * .000008)
        bmesh.ops.dissolve_degenerate(body, edges=list(body.edges), dist=extent * .000008)
        unseen = set(body.verts)
        groups = []
        while unseen:
            first = unseen.pop()
            pending, group = [first], [first]
            while pending:
                vertex = pending.pop()
                for edge in vertex.link_edges:
                    other = edge.other_vert(vertex)
                    if other in unseen:
                        unseen.remove(other)
                        group.append(other)
                        pending.append(other)
            groups.append(group)
        if len(groups) > 1:
            principal = max(groups, key=len)
            isolated = [v for group in groups if group is not principal for v in group]
            if len(isolated) <= max(12, len(principal) * .008):
                bmesh.ops.delete(body, geom=isolated, context="VERTS")
        bmesh.ops.recalc_face_normals(body, faces=list(body.faces))
        body.to_mesh(mesh)
    finally:
        body.free()
    obj = bpy.data.objects.new(key, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = center
    mesh.calc_loop_triangles()
    budget = max(1600, min(14500, 52 * len(segments)))
    if len(mesh.loop_triangles) > budget:
        modifier = obj.modifiers.new("Detail mesh reduction", "DECIMATE")
        modifier.ratio = budget / len(mesh.loop_triangles)
        modifier.use_collapse_triangulate = True
        bpy.context.view_layer.update()
        result = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        obj.modifiers.remove(modifier)
        quality = snapshot(result, Matrix.Identity(4)).quality()
        if (quality["closed_oriented"] and quality["components"] == 1 and not quality["degenerate_triangles"]
                and (quality["signed_volume"] or 0) > 0):
            obj.data = result
            bpy.data.meshes.remove(mesh)
        else:
            bpy.data.meshes.remove(result)
    for face in obj.data.polygons:
        face.use_smooth = False
    return obj


def assembled_part(row):
    key, shape = row["id"], row["shape"]
    low, high = (Vector(point) for point in row["bounds"])
    center, size = (low + high) / 2, high - low
    if shape == "network":
        return network_object(key, center, row["segments"])
    if shape == "facets":
        return hull_object(key, [(Vector(p) - center) for p in row["detail_points"]], center)
    if shape == "relief":
        return create("mesh", {"id": key, "vertices": [list(Vector(p) - center) for p in row["detail_vertices"]],
                               "faces": row["detail_faces"], "location": list(center)})
    if shape in {"box", "ellipsoid"}:
        return create("create", {"id": key, "kind": "sphere" if shape == "ellipsoid" else "box",
                                 "location": list(center), "scale": list(size), "segments": 16})
    if shape == "rod":
        if "rod" in row:
            spec = row["rod"]
            start, end = Vector(spec["start"]), Vector(spec["end"])
            axis = end - start
            diameter = 2 * spec["radius"]
            return create("create", {"id": key, "kind": "cylinder", "segments": 9,
                                     "location": list((start + end) / 2),
                                     "rotation": list(axis.to_track_quat("Z", "Y").to_euler()),
                                     "scale": [diameter, diameter, axis.length]})
        return create("create", {"id": key, "kind": "cylinder", "segments": 9,
                                 "location": list(center), "scale": list(size)})
    if shape in {"taper", "disc"}:
        sides = 32
        rings = row["profile"] if shape == "taper" else [(0., .94), (1., 1.)]
        vertices = [[size.x / 2 * ratio * cos(tau * i / sides),
                     size.y / 2 * ratio * sin(tau * i / sides), size.z * (z - .5)]
                    for z, ratio in rings for i in range(sides)]
        faces = [list(reversed(range(sides))), list(range((len(rings) - 1) * sides, len(vertices)))]
        for ring in range(len(rings) - 1):
            for i in range(sides):
                a, b = ring * sides + i, ring * sides + (i + 1) % sides
                faces.append([a, b, b + sides, a + sides])
        return create("mesh", {"id": key, "vertices": vertices, "faces": faces, "location": list(center)})
    corners = [[x, y, -size.z / 2] for x in (-size.x / 2, size.x / 2) for y in (-size.y / 2, size.y / 2)]
    if shape == "ridge":
        if size.x >= size.y:
            corners.extend([[x, 0, size.z / 2] for x in (-size.x / 2, size.x / 2)])
        else:
            corners.extend([[0, y, size.z / 2] for y in (-size.y / 2, size.y / 2)])
        return hull_object(key, corners, center)
    if shape == "hull":
        # Preserve measured variation while supplying a bounded, smaller back support.
        points = np.asarray(row["points"], dtype=float).reshape(-1, 3) - np.asarray(center)
        if len(points) >= 4:
            mid = np.median(points, axis=0)
            inner = np.array([[x, y, z] for x in (-.22, .22) for y in (-.22, .22) for z in (-.22, .22)])
            points = np.concatenate((points, mid + inner * np.asarray(size)))
            return hull_object(key, points, center)
        return create("create", {"id": key, "kind": "icosphere", "location": list(center), "scale": list(size)})
    raise ValueError(f"Unsupported assembly shape {shape}")


def assemble(spec, *, parent_parts=True):
    groups = {}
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
        elif kind == "assembled_part":
            obj = assembled_part(row)
            if parent_parts:
                if row["group"] not in groups:
                    group = bpy.data.objects.new("Assembly " + row["group"], None)
                    group.empty_display_size = .07
                    bpy.context.scene.collection.objects.link(group)
                    group.location = obj.location
                    groups[row["group"]] = group
                obj.parent = groups[row["group"]]
                obj.location -= obj.parent.location
            obj["assembly_group"] = row["group"]
            obj["evidence_masks"] = ",".join(row["evidence_masks"])
            objects = [obj]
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
