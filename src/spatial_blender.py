"""Trusted Blender adapters for the typed operation registry. Runs inside Blender."""

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from src.spatial_kernel import MeshSnapshot, deform, select
from src.spatial_registry import MAX_ELEMENTS, MAX_OBJECTS, MAX_TRIANGLES, MAX_VERTICES


class Rejected(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def object_by_id(name):
    obj = bpy.context.scene.objects.get(name)
    if not obj or obj.type != "MESH":
        raise Rejected("unknown_mesh", f"No mesh with id {name!r}")
    return obj


def snapshot(mesh, matrix):
    if (len(mesh.vertices) > MAX_VERTICES or len(mesh.edges) > MAX_ELEMENTS
            or len(mesh.loops) > MAX_TRIANGLES * 3 or len(mesh.polygons) > MAX_TRIANGLES):
        raise Rejected("resource_limit", "Mesh exceeds vertex, edge, corner or face limit")
    mesh.calc_loop_triangles()
    if len(mesh.loop_triangles) > MAX_TRIANGLES:
        raise Rejected("resource_limit", "Mesh exceeds triangle limit")
    return MeshSnapshot(tuple(tuple(matrix @ v.co) for v in mesh.vertices),
                        tuple(tuple(e.vertices) for e in mesh.edges),
                        tuple(tuple(p.vertices) for p in mesh.polygons),
                        tuple(tuple(t.vertices) for t in mesh.loop_triangles))


def evaluated(obj):
    evaluated_obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated_obj.to_mesh()
    try:
        return snapshot(mesh, evaluated_obj.matrix_world)
    finally:
        evaluated_obj.to_mesh_clear()


def surface(mesh):
    if not mesh.triangles:
        raise Rejected("empty_surface", "Target has no triangles")
    return BVHTree.FromPolygons(mesh.points, mesh.triangles, all_triangles=True)


def query(obj, point, direction=None, max_distance=100_000.):
    tree = surface(evaluated(obj))
    if direction is None:
        return hit_result(tree.find_nearest(Vector(point), max_distance))
    ray = Vector(direction)
    if not ray.length:
        raise Rejected("invalid_direction", "Ray direction must be nonzero")
    return hit_result(tree.ray_cast(Vector(point), ray.normalized(), max_distance))


def hit_result(hit):
    point, normal, index, distance = hit
    return {"hit": False} if point is None else {
        "hit": True, "point": list(point), "normal": list(normal),
        "triangle": index, "distance": distance,
    }


def static_transform(obj):
    if obj.parent or obj.constraints or obj.animation_data:
        raise Rejected("unsupported_transform", "Target has parenting, constraints or animation")
    if (obj.delta_location.length or any(obj.delta_rotation_euler)
            or obj.delta_rotation_quaternion.angle > 1e-6 or tuple(obj.delta_scale) != (1, 1, 1)):
        raise Rejected("unsupported_transform", "Target has delta transforms")


def apply_transform(obj, params):
    if "location" in params:
        obj.location = params["location"]
    if "rotation" in params:
        obj.rotation_mode = "XYZ"
        obj.rotation_euler = Euler(params["rotation"], "XYZ")
    if "scale" in params:
        obj.scale = params["scale"]


def new_name(name):
    if not name.strip() or len(name.encode("utf-8")) > 63 or any(ord(c) < 32 for c in name):
        raise Rejected("invalid_id", "New object id must have 1–63 UTF-8 bytes and no controls")
    if bpy.data.objects.get(name):
        raise Rejected("duplicate_id", f"Object id is already in use: {name!r}")
    if len(bpy.context.scene.objects) >= MAX_OBJECTS:
        raise Rejected("resource_limit", "Scene object limit reached")


def populate_mesh(mesh, params):
    from src.procedural_mesh import mesh_payload

    points, faces = mesh_payload(params)
    mesh.from_pydata(points, [], faces)
    if mesh.validate(verbose=False):
        raise Rejected("invalid_mesh", "Blender repaired malformed input mesh")
    mesh.update()


def assign_material(obj, rgba, faces):
    if len(obj.data.materials) >= 128:
        raise Rejected("resource_limit", "Mesh material slot limit reached")
    if any(slot.link == "OBJECT" for slot in obj.material_slots):
        raise Rejected("unsupported_material", "Material assignment needs data-linked slots")
    if not faces:
        raise Rejected("empty_selection", "No complete faces in region")
    material = bpy.data.materials.new(f"{obj.name} Surface")
    material.diffuse_color = rgba
    material.use_nodes = True
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = rgba
    shader.inputs["Alpha"].default_value = rgba[3]
    obj.data.materials.append(material)
    for face in faces:
        face.material_index = len(obj.data.materials) - 1


def create(op, params):
    name = params["id"]
    new_name(name)
    if op == "duplicate":
        source = object_by_id(params["target"])
        static_transform(source)
        obj = source.copy()
        obj.data = source.data.copy()
        obj.name = name
    else:
        mesh = bpy.data.meshes.new(name)
        if op == "implicit_mesh":
            from src.implicit_geometry import compile_field, extract_mesh
            from src.scene_mesh import TriangleMesh

            def resolve(source):
                source_mesh = evaluated(object_by_id(source))
                return TriangleMesh(source_mesh.points, source_mesh.triangles)

            field = compile_field(params["nodes"], resolve)
            result = extract_mesh(field, depth=params.get("depth", 4),
                                  max_faces=min(MAX_TRIANGLES, 100000))
            points, faces = result["vertices"], result["triangles"]
            if (len(points) > MAX_VERTICES
                    or any(abs(x) > 10000 for point in points for x in point)):
                raise Rejected("resource_limit", "Implicit result exceeds coordinate/vertex limit")
            mesh.from_pydata(points, [], faces)
            if mesh.validate(verbose=False):
                raise Rejected("invalid_mesh", "Blender repaired implicit surface")
            mesh.update()
        elif op == "mesh":
            populate_mesh(mesh, params)
        else:
            bm = bmesh.new()
            segments = params.get("segments", 16)
            kind = params["kind"]
            try:
                if kind == "box":
                    bmesh.ops.create_cube(bm, size=1.)
                elif kind == "icosphere":
                    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=.5)
                elif kind == "sphere":
                    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=segments // 2,
                                              radius=.5)
                elif kind == "plane":
                    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=.5)
                else:
                    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments,
                                          radius1=.5, radius2=(.5 if kind == "cylinder" else
                                                              .5*params["top_ratio"] if kind == "frustum" else 0.),
                                          depth=1.)
                bm.to_mesh(mesh)
            finally:
                bm.free()
        obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    apply_transform(obj, params)
    if "rgba" in params:
        assign_material(obj, params["rgba"], list(obj.data.polygons))
    return obj


def bridge_edges(edges):
    if not edges or any(not edge.is_boundary for edge in edges):
        raise Rejected("invalid_boundary", "Select only boundary edges")
    graph = {}
    for edge in edges:
        a, b = edge.verts
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    if any(len(neighbors) != 2 for neighbors in graph.values()):
        raise Rejected("invalid_boundary", "Selected boundary edges must form simple cycles")
    seen = set()
    lengths = []
    for root in graph:
        if root in seen:
            continue
        pending = [root]
        seen.add(root)
        length = 0
        while pending:
            vertex = pending.pop()
            length += 1
            for neighbor in graph[vertex]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    pending.append(neighbor)
        lengths.append(length)
    if len(lengths) != 2 or lengths[0] != lengths[1]:
        raise Rejected("invalid_boundary", "Expected two complete cycles of equal size")


def topology(obj, op, params, selected):
    mesh = obj.data
    if mesh.shape_keys or mesh.has_custom_normals:
        raise Rejected("unsupported_mesh", "Topology edits require no shape keys or custom normals")
    initial_vertices, initial_faces = len(mesh.vertices), len(mesh.polygons)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.index_update()
        included = {v for v in bm.verts if v.index in selected}
        edges = [e for e in bm.edges if all(v in included for v in e.verts)]
        if op == "extrude":
            faces = [f for f in bm.faces if all(v in included for v in f.verts)]
            offset = obj.matrix_world.to_3x3().inverted() @ Vector(params["offset"])
            if not faces or not offset.length:
                raise Rejected("empty_selection", "Extrude requires selected faces and nonzero offset")
            # The region operator takes the boundary connectivity as well as faces.
            geometry = set(faces)
            for face in faces:
                geometry.update(face.edges)
            ordered = [edge for edge in bm.edges if edge in geometry] + faces
            result = bmesh.ops.extrude_face_region(bm, geom=ordered, use_keep_orig=False)
            verts = [v for v in result["geom"] if isinstance(v, bmesh.types.BMVert)]
            bmesh.ops.translate(bm, verts=verts, vec=offset)
        elif op == "weld":
            bmesh.ops.remove_doubles(bm, verts=[v for v in bm.verts if v in included],
                                     dist=params["distance"])
        else:
            if not edges:
                raise Rejected("empty_selection", "No complete edges in region")
            if op == "bevel":
                if len(edges) > 12_000:
                    raise Rejected("resource_limit", "Bevel selection exceeds 12,000 edges")
                bmesh.ops.bevel(bm, geom=edges, offset=params["width"],
                                segments=params.get("segments", 1), affect="EDGES",
                                clamp_overlap=True)
            elif op == "subdivide":
                if len(edges) > 12_000:
                    raise Rejected("resource_limit", "Subdivision selection exceeds 12,000 edges")
                bmesh.ops.subdivide_edges(bm, edges=edges, cuts=params.get("cuts", 1),
                                          use_grid_fill=True)
            else:
                bridge_edges(edges)
                bmesh.ops.bridge_loops(bm, edges=edges)
        if (op == "bridge" and len(bm.faces) <= initial_faces
                or op == "weld" and len(bm.verts) >= initial_vertices
                or op in {"bevel", "subdivide", "extrude"} and len(bm.verts) <= initial_vertices):
            raise Rejected("postcondition", f"{op} did not produce the expected topology change")
        bm.normal_update()
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def ensure_basic(mesh):
    supported = {"sharp_face", "sharp_edge", "material_index"}
    unsupported = [
        attr.name for attr in mesh.attributes
        if not attr.is_internal
        and not attr.is_required
        and attr.name not in supported
    ]
    if (mesh.materials or mesh.shape_keys or mesh.has_custom_normals or mesh.uv_layers
            or unsupported or any(p.material_index != 0 for p in mesh.polygons)):
        raise Rejected(
            "unsupported_mesh",
            f"Join would discard unsupported mesh data: {unsupported}",
        )


def join(obj, source, before):
    if obj.modifiers or source.modifiers or obj.vertex_groups or source.vertex_groups:
        raise Rejected("unsupported_mesh", "Join requires base meshes without modifiers or groups")
    ensure_basic(obj.data)
    ensure_basic(source.data)
    other = snapshot(source.data, Matrix.Identity(4))
    local = snapshot(obj.data, Matrix.Identity(4))
    if not other.points or len(local.points) + len(other.points) > MAX_VERTICES:
        raise Rejected("resource_limit", "Source empty or joined vertex limit exceeded")
    mapping = obj.matrix_world.inverted() @ source.matrix_world
    reverse = mapping.to_3x3().determinant() < 0
    offset = len(before.points)
    points = (*local.points, *(tuple(mapping @ Vector(p)) for p in other.points))
    edges = (*local.edges, *(tuple(i + offset for i in e) for e in other.edges))
    faces = (*local.faces, *(tuple(i + offset for i in (f[::-1] if reverse else f))
                             for f in other.faces))
    mesh = bpy.data.meshes.new(f"{obj.name} Joined")
    mesh.from_pydata(points, edges, faces)
    if mesh.validate(verbose=False):
        raise Rejected("postcondition", "Joined mesh needed a Blender validity repair")
    smooth_flags = [
        p.use_smooth
        for data in (obj.data, source.data)
        for p in data.polygons
    ]
    for polygon, smooth in zip(mesh.polygons, smooth_flags, strict=True):
        polygon.use_smooth = smooth

    sharp_edges = set()
    for data, shift in ((obj.data, 0), (source.data, offset)):
        for edge in data.edges:
            if edge.use_edge_sharp:
                sharp_edges.add(
                    tuple(sorted(i + shift for i in edge.vertices))
                )

    for edge in mesh.edges:
        if tuple(sorted(edge.vertices)) in sharp_edges:
            edge.use_edge_sharp = True

    mesh.update()
    obj.data = mesh


def boolean(obj, source, kind, old):
    if obj.modifiers or source.modifiers or obj.data.shape_keys:
        raise Rejected("unsupported_mesh", "Boolean requires static base meshes")
    if not old.quality()["closed_oriented"] or not evaluated(source).quality()["closed_oriented"]:
        raise Rejected("open_operand", "Boolean operands need closed, consistently wound surfaces")
    modifier = obj.modifiers.new(name="KefDomain Exact", type="BOOLEAN")
    modifier.operation, modifier.solver, modifier.object = kind, "EXACT", source
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph),
                                          preserve_all_data_layers=True, depsgraph=graph)
    obj.modifiers.remove(modifier)
    if not mesh.polygons:
        raise Rejected("postcondition", "Boolean output has no faces")
    obj.data = mesh


def cut_loft(obj, params, base):
    """Bake a negative volume without registering a cutter as a scene part."""
    from uuid import uuid4

    if obj.modifiers or obj.data.shape_keys:
        raise Rejected("unsupported_mesh", "Opening requires a static base mesh")
    # Noise and taper can warp quads. Exact Boolean treats each face as planar,
    # which can change the wall volume by more than the opening itself.
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        # Repeated cuts can also leave concave n-gons around a previous opening.
        faces = [face for face in bm.faces if len(face.verts) > 3]
        if faces:
            bmesh.ops.triangulate(bm, faces=faces, quad_method="FIXED")
            bm.to_mesh(obj.data)
            obj.data.update()
            bpy.context.view_layer.update()
    finally:
        bm.free()
    cutter = create("mesh", {**params, "id": "Cut_" + uuid4().hex})
    data = cutter.data
    try:
        bpy.context.view_layer.update()
        operand = evaluated(cutter)
        wall = surface(base)
        center = (Vector(operand.bounds[0]) + Vector(operand.bounds[1])) / 2
        axis = (cutter.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        hits = [wall.ray_cast(center, direction) for direction in (axis, -axis)]
        nearest = min((h for h in hits if h[0] is not None), key=lambda h: h[3], default=None)
        depth = (params["sections"][-1]["center"][2] - params["sections"][0]["center"][2])
        depth = abs(depth * cutter.scale.z)
        # Only repair a near miss. Preserve intentional offsets for intersecting
        # cutters and provide an exact-position opt-out.
        near_miss = ("surface_snap" not in params and nearest is not None
                     and nearest[3] <= depth and not wall.overlap(surface(operand)))
        shift = Vector((0, 0, 0))
        if params.get("surface_snap") or near_miss:
            if nearest is None:
                raise Rejected("cut_missed", "Cut axis misses the target. Change location or rotation.")
            shift = nearest[0] - center
            cutter.location += shift
            bpy.context.view_layer.update()
            operand = evaluated(cutter)
        if not wall.overlap(surface(operand)):
            hint = ""
            if nearest is not None:
                suggested = [round(x, 6) for x in cutter.location + (nearest[0] - center)]
                hint = f" Center on the nearest wall with location={suggested} or surface_snap=true."
            raise Rejected("cut_missed", "Opening must intersect the target surface." + hint)
        boolean(obj, cutter, "DIFFERENCE", base)
    finally:
        bpy.data.objects.remove(cutter, do_unlink=True)
        bpy.data.meshes.remove(data)
    bpy.context.view_layer.update()
    before = base.quality()["signed_volume"]
    after = evaluated(obj).quality()["signed_volume"]
    if not before or not after or not 0 < after < before:
        raise Rejected("cut_missed", "Cut must reduce solid volume. Check position, depth and rotation.")
    return {"cutter_translation": list(shift), "removed_volume": before - after}


def fit_span(obj, start, end, *, default_width=False):
    """Fit local Z to two world-space hits, preserving any explicit thickness."""
    static_transform(obj)
    if obj.modifiers or obj.data.shape_keys or not obj.data.vertices:
        raise Rejected("unsupported_mesh", "Use a static mesh for a span")
    lower = Vector([min(v.co[i] for v in obj.data.vertices) for i in range(3)])
    upper = Vector([max(v.co[i] for v in obj.data.vertices) for i in range(3)])
    axis = end - start
    if axis.length < 1e-6 or upper.z - lower.z < 1e-6:
        raise Rejected("span_degenerate", "Choose distinct surface points and a nonzero local Z length")
    _, rotation, scale = obj.matrix_world.decompose()
    rotation = (rotation @ Vector((0, 0, 1))).rotation_difference(axis.normalized()) @ rotation
    if default_width:
        # A default unit cube can be wider than the gap it is meant to bridge.
        scale.x = scale.y = axis.length * 0.1
    scale.z = axis.length / (upper.z - lower.z)
    matrix = Matrix.LocRotScale((start + end) / 2, rotation, scale)
    matrix.translation -= matrix.to_3x3() @ ((lower + upper) / 2)
    obj.matrix_world = matrix
    return [abs(scale[i]) * (upper[i] - lower[i]) for i in (0, 1)]


def attach(obj, surface_obj, params):
    static_transform(obj)
    hit = query(surface_obj, params["point"], max_distance=params.get("max_distance", 100_000.))
    if not hit["hit"] or not Vector(hit["normal"]).length:
        raise Rejected("surface_miss", "No surface found within max_distance")
    current_up = obj.matrix_world.to_3x3() @ Vector(params["up"])
    if not current_up.length:
        raise Rejected("invalid_direction", "Up axis must be nonzero")
    normal = Vector(hit["normal"]).normalized()
    correction = current_up.normalized().rotation_difference(normal)
    location, rotation, scale = obj.matrix_world.decompose()
    matrix = Matrix.LocRotScale(location, correction @ rotation, scale)
    destination = Vector(hit["point"]) + normal * params.get("offset", 0.)
    matrix.translation += destination - matrix @ Vector(params["anchor"])
    obj.matrix_world = matrix
    bpy.context.view_layer.update()
    anchor_error = (obj.matrix_world @ Vector(params["anchor"]) - destination).length
    aligned = (obj.matrix_world.to_3x3() @ Vector(params["up"])).normalized().dot(normal)
    if anchor_error > max(1e-5, destination.length * 1e-6) or aligned < .99999:
        raise Rejected("postcondition", "Attachment anchor or normal does not match the hit")
    return hit


def apply(step):
    op, p = step["op"], step["params"]
    if op in {"create", "mesh", "duplicate", "implicit_mesh"}:
        obj = create(op, p)
        return {"affected": [obj.name]}
    obj = object_by_id(p["target"])
    name = obj.name
    if op == "surface_query":
        return {"affected": [], "measurement": query(
            obj, p["point"], p.get("direction"), p.get("max_distance", 100_000.))}
    if obj.library or obj.override_library:
        raise Rejected("linked_data", "Object is linked or overridden")
    if op == "remove":
        users = bpy.data.user_map(subset={obj}).get(obj, set())
        if (len(obj.users_scene) != 1 or any(user != bpy.context.scene
                                            and not isinstance(user, bpy.types.Collection)
                                            for user in users)):
            raise Rejected("dependent_object", "Target is referenced outside its scene collections")
        bpy.data.objects.remove(obj, do_unlink=True)
        return {"affected": [name]}
    if op == "transform":
        static_transform(obj)
        apply_transform(obj, p)
    elif op == "replace_mesh":
        static_transform(obj)
        if (obj.modifiers or obj.data.shape_keys or obj.data.uv_layers or obj.vertex_groups
                or any(slot.link == "OBJECT" for slot in obj.material_slots)):
            raise Rejected("unsupported_mesh", "Replace only a static mesh without UVs or deformation data")
        replacement = bpy.data.meshes.new(f"{name} geometry")
        populate_mesh(replacement, p)
        material = next((slot.material for slot in obj.material_slots if slot.material), None)
        if material:
            replacement.materials.append(material)
        obj.data = replacement
    elif op == "attach_path":
        from src.spatial_synthesis import path_position

        static_transform(obj)
        source = object_by_id(p["surface"])
        if source == obj:
            raise Rejected("same_object", "Path attachment requires distinct objects")
        destination = source.matrix_world @ Vector(path_position(p["path"], p["at"]))
        direction = Vector(p["direction"])
        up = obj.matrix_world.to_3x3() @ Vector(p["up"])
        if not direction.length or not up.length:
            raise Rejected("invalid_direction", "Attachment axes must be nonzero")
        correction = up.normalized().rotation_difference(direction.normalized())
        location, rotation, scale = obj.matrix_world.decompose()
        matrix = Matrix.LocRotScale(location, correction @ rotation, scale)
        matrix.translation += destination - matrix @ Vector(p["anchor"])
        obj.matrix_world = matrix
        bpy.context.view_layer.update()
        return {"affected": [name], "measurement": {"point": list(destination), "at": p["at"]}}
    elif op == "attach":
        if name == p["surface"]:
            raise Rejected("same_object", "Target and surface must differ")
        return {"affected": [name], "measurement": attach(obj, object_by_id(p["surface"]), p)}
    else:
        if obj.data.shape_keys and op != "material":
            raise Rejected("unsupported_mesh", "Base vertex edits require no shape keys")
        if obj.data.users > 1 or obj.data.library:
            obj.data = obj.data.copy()
        base = snapshot(obj.data, obj.matrix_world)
        selected = set(select(base, p.get("bounds")))
        if op == "material":
            faces = [f for f in obj.data.polygons if all(v in selected for v in f.vertices)]
            assign_material(obj, p["rgba"], faces)
        elif op == "repair_mesh":
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
                if any(len(edge.link_faces) > 2 for edge in bm.edges):
                    raise Rejected("nonmanifold_edges", "Rebuild ambiguous edge connectivity with replace_mesh")
                if p.get("fill_holes", False):
                    boundary = [edge for edge in bm.edges if edge.is_boundary]
                    graph = {}
                    for edge in boundary:
                        for vertex in edge.verts:
                            graph.setdefault(vertex, set()).add(edge.other_vert(vertex))
                    if any(len(neighbors) != 2 for neighbors in graph.values()):
                        raise Rejected("ambiguous_boundary", "Hole filling requires simple boundary loops")
                    unseen = set(graph)
                    count = 0
                    while unseen:
                        stack, visited = [unseen.pop()], set()
                        while stack:
                            vertex = stack.pop()
                            if vertex not in visited:
                                visited.add(vertex)
                                unseen.discard(vertex)
                                stack.extend(graph[vertex] - visited)
                        count += 1
                        if len(visited) > 32 or count > 16:
                            raise Rejected("resource_limit", "Hole repair permits 16 loops of at most 32 vertices")
                    if boundary:
                        bmesh.ops.holes_fill(bm, edges=boundary, sides=32)
                    if any(edge.is_boundary for edge in bm.edges):
                        raise Rejected("open_solid", "Some boundaries could not be filled")
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                bm.to_mesh(obj.data)
                obj.data.update()
            finally:
                bm.free()
        elif op == "recalculate_normals":
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                if not bm.faces or any(not edge.is_manifold for edge in bm.edges):
                    raise Rejected("open_solid", "Reorientation requires a closed mesh")
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                bm.to_mesh(obj.data)
                obj.data.update()
            finally:
                bm.free()
            quality = evaluated(obj).quality()
            if not quality["closed_oriented"] or not (quality["signed_volume"] or 0) > 0:
                raise Rejected("open_solid", "Reorientation did not produce a closed positive volume")
        elif op == "deform":
            kwargs = {key: value for key, value in p.items() if key not in {"target", "bounds"}}
            points = deform(base, selected, **kwargs)
            inverse = obj.matrix_world.inverted()
            for i in selected:
                obj.data.vertices[i].co = inverse @ Vector(points[i])
            obj.data.update()
        elif op == "cut_loft":
            return {"affected": [name], "measurement": cut_loft(obj, p, base)}
        elif op in {"join", "boolean"}:
            source = object_by_id(p["source"])
            if source == obj:
                raise Rejected("same_object", "Source and target must differ")
            if op == "join":
                join(obj, source, base)
            else:
                boolean(obj, source, p["kind"], base)
        else:
            topology(obj, op, p, selected)
    bpy.context.view_layer.update()
    return {"affected": [name]}
