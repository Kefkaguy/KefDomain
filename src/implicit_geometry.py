"""Bounded continuous implicit fields, adaptive interpolation and watertight extraction.

Analytic primitives are true SDFs. CSG min/max and offset are sign fields, not
necessarily Euclidean distance. Mesh signs are conditional on valid solid input.
"""
from collections import OrderedDict, Counter
from dataclasses import dataclass
from itertools import permutations, product
from math import dist, floor, isfinite, sqrt

from src.scene_mesh import add, bounds, cross, dot, length, mul, sub, xyz


@dataclass(frozen=True)
class Field:
    evaluate: object
    bounds: tuple
    metric: str = "signed_distance"
    certified: bool = True

    def __call__(self, p):
        v = float(self.evaluate(xyz(p)))
        if not isfinite(v):
            raise ValueError("Unknown or nonfinite field value")
        return v


def positive(v):
    if type(v) not in (int, float) or not isfinite(v) or v <= 0:
        raise ValueError("Expected positive finite scalar")
    return float(v)


def expanded(bb, amount):
    return tuple(tuple(x + sign * amount for x in row) for row, sign in zip(bb, (-1, 1)))


def primitive(node):
    kind = node["kind"]
    if kind in {"sphere", "box", "torus"}:
        c = xyz(node["center"])
        if kind == "sphere":
            r = positive(node["radius"])
            return Field(lambda p: dist(p, c)-r, expanded((c, c), r))
        if kind == "box":
            h = tuple(positive(v) for v in xyz(node["half_extents"]))

            def evaluate(p):
                q = tuple(abs(x-y)-z for x, y, z in zip(p, c, h))
                return length(tuple(max(0., v) for v in q))+min(max(q), 0.)

            return Field(evaluate, (sub(c, h), add(c, h)))
        r, tube = positive(node["radius"]), positive(node["tube"])
        if tube >= r:
            raise ValueError("Torus tube must be smaller than major radius")
        h = (r+tube, r+tube, tube)
        return Field(lambda p: sqrt((sqrt((p[0]-c[0])**2+(p[1]-c[1])**2)-r)**2
                                    +(p[2]-c[2])**2)-tube, (sub(c, h), add(c, h)))
    if kind in {"capsule", "cylinder"}:
        a, b, r = xyz(node["a"]), xyz(node["b"]), positive(node["radius"])
        axis = sub(b, a)
        size = length(axis)
        if size <= 1e-10:
            raise ValueError("Axis endpoints must differ")
        direction = mul(axis, 1/size)
        if kind == "capsule":
            def evaluate(p):
                t = max(0., min(size, dot(sub(p, a), direction)))
                return dist(p, add(a, mul(direction, t)))-r
        else:
            def evaluate(p):
                ap = sub(p, a)
                t = dot(ap, direction)
                radial = length(sub(ap, mul(direction, t)))-r
                axial = abs(t-size/2)-size/2
                return sqrt(max(radial, 0.)**2+max(axial, 0.)**2)+min(max(radial, axial), 0.)
        return Field(evaluate, expanded(bounds((a, b)), r))
    raise ValueError("Unknown primitive")


def mesh_field(mesh):
    if not mesh.closed_oriented:
        raise ValueError("Signed field requires a closed consistently oriented mesh")
    from src.shape_analysis import topology

    report = topology(mesh, limit=1)
    if report["noncycle_vertex_links"] or report["nonmanifold_edges"]:
        raise ValueError("Signed field requires manifold vertex links")

    def evaluate(p):
        d = mesh.nearest(p)["distance"]
        state = mesh.occupancy(p, d)
        if state == "unknown":
            raise ValueError("Ambiguous mesh occupancy; no signed value")
        return -d if state == "inside" else 0. if state == "surface" else d

    return Field(evaluate, mesh.bounds, certified=False)


NODE_KEYS = {
    "sphere": {"center", "radius"}, "box": {"center", "half_extents"},
    "torus": {"center", "radius", "tube"}, "capsule": {"a", "b", "radius"},
    "cylinder": {"a", "b", "radius"}, "mesh": {"source"},
    "union": {"left", "right"}, "intersection": {"left", "right"},
    "difference": {"left", "right"}, "offset": {"left", "amount"},
}


def validate_nodes(nodes):
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 32:
        raise ValueError("Expected 1..32 implicit field nodes")
    used = set()
    for i, node in enumerate(nodes):
        if not isinstance(node, dict) or node.get("kind") not in NODE_KEYS:
            raise ValueError("Invalid implicit node")
        if set(node) != NODE_KEYS[node["kind"]] | {"kind"}:
            raise ValueError(f"Unexpected or missing parameters at node {i}")
        for k in ("left", "right"):
            if k in node:
                if type(node[k]) is not int or not 0 <= node[k] < i:
                    raise ValueError("Field references must point to earlier nodes")
                used.add(node[k])
        if node["kind"] == "mesh":
            if not isinstance(node["source"], str) or not node["source"]:
                raise ValueError("Missing mesh source")
        elif node["kind"] == "offset":
            if type(node["amount"]) not in (int, float) or not isfinite(node["amount"]):
                raise ValueError("Invalid offset")
        elif "left" not in node:
            primitive(node)
    if used != set(range(len(nodes)-1)):
        raise ValueError("Every node must contribute to the last node")


def compile_field(nodes, mesh_resolver=None):
    """Compile a bounded DAG; each node is evaluated once per coordinate."""
    validate_nodes(nodes)
    fields, program = [], []
    for node in nodes:
        kind = node["kind"]
        if "left" not in node:
            if kind == "mesh" and mesh_resolver is None:
                raise ValueError("No mesh resolver configured")
            field = mesh_field(mesh_resolver(node["source"])) if kind == "mesh" else primitive(node)
            fields.append(field)
            program.append((kind, field))
            continue
        i = node["left"]
        a = fields[i]
        if kind == "offset":
            amount = node["amount"]
            bb = expanded(a.bounds, max(0., amount))
            fields.append(Field(None, bb, "implicit_sign_field", a.certified))
            program.append((kind, i, amount))
            continue
        j = node["right"]
        b = fields[j]
        if kind == "union":
            bb = bounds((*a.bounds, *b.bounds))
        elif kind == "intersection":
            bb = (tuple(max(x, y) for x, y in zip(a.bounds[0], b.bounds[0])),
                  tuple(min(x, y) for x, y in zip(a.bounds[1], b.bounds[1])))
            if any(x >= y for x, y in zip(*bb)):
                raise ValueError("Intersection bounds have no volume")
        else:
            bb = a.bounds
        fields.append(Field(None, bb, "implicit_sign_field", a.certified and b.certified))
        program.append((kind, i, j))

    def evaluate(p):
        values = []
        for row in program:
            kind = row[0]
            if len(row) == 2:
                v = row[1](p)
            elif kind == "offset":
                v = values[row[1]]-row[2]
            else:
                a, b = values[row[1]], values[row[2]]
                v = min(a, b) if kind == "union" else max(a, b if kind == "intersection" else -b)
            values.append(v)
        return values[-1]

    last = fields[-1]
    return Field(evaluate, last.bounds, last.metric, last.certified)


def root_cube(field):
    lo, hi = field.bounds
    c = mul(add(lo, hi), .5)
    width = max(y-x for x, y in zip(lo, hi))*1.25
    if not isfinite(width) or width <= 1e-10:
        raise ValueError("Field has no finite volume")
    return tuple(x-width/2 for x in c), width


class AdaptiveField:
    """Continuous multilevel trilinear interpolation with bounded LRU samples.

    Blend level transitions by continuous point-dependent error bounds. At the
    depth limit use the source field rather than silently violating tolerance.
    The 1-Lipschitz bound is conditional on valid solid input for mesh fields.
    """
    def __init__(self, field, *, max_depth=12, max_samples=4096):
        if type(max_depth) is not int or not 0 <= max_depth <= 20:
            raise ValueError("Invalid maximum depth")
        if type(max_samples) is not int or not 8 <= max_samples <= 65536:
            raise ValueError("Invalid sample budget")
        self.field, self.max_depth, self.max_samples = field, max_depth, max_samples
        self.origin, self.width = root_cube(field)
        self.cache = OrderedDict()

    def _corner(self, level, k):
        # Canonicalize dyadic coordinates so parent/child corner samples are shared.
        while level and all(i % 2 == 0 for i in k):
            k, level = tuple(i//2 for i in k), level-1
        key = (level, *k)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        step = self.width/(1 << level)
        value = self.field(tuple(a+b*step for a, b in zip(self.origin, k)))
        if len(self.cache) >= self.max_samples:
            self.cache.popitem(last=False)
        self.cache[key] = value
        return value

    def _estimate(self, p, level):
        n = 1 << level
        step = self.width/n
        local = tuple(max(0., min(float(n), (x-a)/step)) for x, a in zip(p, self.origin))
        base = tuple(min(n-1, floor(x)) for x in local)
        t = tuple(x-b for x, b in zip(local, base))
        total = error = 0.
        for bits in product((0, 1), repeat=3):
            w = 1.
            for f, b in zip(t, bits):
                w *= f if b else 1-f
            if not w:
                continue
            k = tuple(a+b for a, b in zip(base, bits))
            total += w*self._corner(level, k)
            error += w*step*sqrt(sum((f-b)**2 for f, b in zip(t, bits)))
        return total, error

    def query(self, point, tolerance=.01):
        p, tolerance = xyz(point), positive(tolerance)
        # Fade to the exact field at the root boundary for continuity with exterior queries.
        boundary = min(min(x-a, a+self.width-x) for x, a in zip(p, self.origin))
        if boundary <= 0:
            v, error, level = self.field(p), 0., 0
        else:
            def descend(level):
                v, e = self._estimate(p, level)
                if e <= tolerance/2:
                    return v, e, level
                if level == self.max_depth:
                    fine, fe, depth = self.field(p), 0., level
                else:
                    fine, fe, depth = descend(level+1)
                w = min(1., max(0., 2*e/tolerance-1))
                return (1-w)*v+w*fine, (1-w)*e+w*fe, depth

            v, error, level = descend(0)
            if boundary < tolerance:
                w = boundary/tolerance
                v, error = w*v+(1-w)*self.field(p), w*error
        return {"value": v, "error_bound": error, "bound_certified": self.field.certified,
                "metric": self.field.metric, "level": level, "cached_samples": len(self.cache),
                "occupancy": "inside" if v+error < 0 else "outside" if v-error > 0 else "unknown"}


# Six tetrahedra per cube, using the same body diagonal and face triangulations.
TETS = tuple((0, 1 << a, (1 << a) | (1 << b), 7) for a, b, _ in permutations(range(3)))


def extract_mesh(field, *, depth=5, max_visits=200000, max_faces=100000):
    """Sparse octree culling + common-depth marching tetrahedra (no LOD cracks).

    The zero set is an approximation; features smaller than a cell may be missed.
    No truncated, empty, open or inconsistently oriented surface is returned.
    """
    if type(depth) is not int or not 2 <= depth <= 7:
        raise ValueError("Extraction depth must be 2..7")
    if type(max_visits) is not int or not 1 <= max_visits <= 300000:
        raise ValueError("Invalid visit budget")
    if type(max_faces) is not int or not 1 <= max_faces <= 150000:
        raise ValueError("Invalid face budget")
    origin, width = root_cube(field)
    n, step = 1 << depth, width/(1 << depth)
    values, vertex_ids, vertices, faces = {}, {}, [], []
    visited = 0

    def coord(k):
        return tuple(a+b*step for a, b in zip(origin, k))

    def value(k):
        if k not in values:
            values[k] = field(coord(k))
        return values[k]

    def edge(a, b):
        va, vb = value(a), value(b)
        key = (a, a) if va == 0 else (b, b) if vb == 0 else tuple(sorted((a, b)))
        if key not in vertex_ids:
            t = va/(va-vb)
            vertex_ids[key] = len(vertices)
            vertices.append(add(coord(a), mul(sub(coord(b), coord(a)), t)))
            if len(vertices) > 100000:
                raise ValueError("Extraction vertex budget exhausted")
        return vertex_ids[key]

    def triangle(ids, direction):
        if len(set(ids)) != 3:
            return
        a, b, c = (vertices[i] for i in ids)
        normal = cross(sub(b, a), sub(c, a))
        if length(normal) <= step**2*1e-14:
            return
        if dot(normal, direction) < 0:
            ids = (ids[0], ids[2], ids[1])
        faces.append(ids)
        if len(faces) > max_faces:
            raise ValueError("Extraction face budget exhausted")

    def leaf(k):
        corners = [tuple(k[j]+((i >> j)&1) for j in range(3)) for i in range(8)]
        for tet in TETS:
            inside = [corners[i] for i in tet if value(corners[i]) < 0]
            outside = [corners[i] for i in tet if value(corners[i]) >= 0]
            if not inside or not outside:
                continue
            mean = lambda rows: tuple(sum(p[i] for p in rows)/len(rows) for i in range(3))
            direction = sub(mean(outside), mean(inside))
            if len(inside) == 1:
                triangle(tuple(edge(inside[0], b) for b in outside), direction)
            elif len(outside) == 1:
                triangle(tuple(edge(a, outside[0]) for a in inside), direction)
            else:
                a, b = inside
                c, d = outside
                i, j, k1, l = edge(a, c), edge(a, d), edge(b, d), edge(b, c)
                triangle((i, j, k1), direction)
                triangle((i, k1, l), direction)

    stack = [((0, 0, 0), n)]
    while stack:
        k, size = stack.pop()
        visited += 1
        if visited > max_visits:
            raise ValueError("Extraction cell budget exhausted")
        center = coord(tuple(x+size/2 for x in k))
        if abs(field(center)) > sqrt(3)*step*size/2 + step*1e-10:
            continue
        if size == 1:
            leaf(k)
        else:
            half = size//2
            stack.extend((tuple(x+b*half for x, b in zip(k, bits)), half)
                         for bits in product((0, 1), repeat=3))
    if not faces:
        raise ValueError("No resolved surface; increase resolution or change the field")
    incidence, directed = Counter(), Counter()
    for f in faces:
        for a, b in zip(f, (f[1], f[2], f[0])):
            incidence[min(a, b), max(a, b)] += 1
            directed[min(a, b), max(a, b)] += 1 if a < b else -1
    if any(n != 2 or directed[e] for e, n in incidence.items()):
        raise ValueError("Extracted surface is open or nonmanifold; change resolution")
    used = sorted({i for f in faces for i in f})
    remap = {i: j for j, i in enumerate(used)}
    return {"vertices": [vertices[i] for i in used], "triangles": [tuple(remap[i] for i in f) for f in faces],
            "cell_size": step, "visited": visited, "field_metric": field.metric,
            "source_bound_certified": field.certified, "topology": "closed_oriented_edges",
            "feature_resolution_guaranteed": False}
