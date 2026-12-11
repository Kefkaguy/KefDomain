"""Bounded mesh contracts using exact predicates on stored binary floating-point coordinates."""

from collections import Counter, defaultdict
from fractions import Fraction

from src.scene_mesh import cross, dot, sub
from src.shape_analysis import topology

DEFAULT_PAIR_BUDGET = 50000
MAX_CERTIFICATION_FACES = 4096


def _mix(a, b, t):
    return tuple(x + t * (y - x) for x, y in zip(a, b))


def _orient(a, b, p, axis):
    indices = [i for i in range(3) if i != axis]
    u, v = indices
    return (b[u] - a[u]) * (p[v] - a[v]) - (b[v] - a[v]) * (p[u] - a[u])


def _contains(point, triangle, normal):
    axis = max(range(3), key=lambda i: abs(normal[i]))
    a, b, c = triangle
    sign = _orient(a, b, c, axis)
    return all(_orient(x, y, point, axis) * sign >= 0
               for x, y in ((a, b), (b, c), (c, a)))


def _coplanar_intersection(first, second, normal):
    axis = max(range(3), key=lambda i: abs(normal[i]))
    sign = _orient(*second, axis)
    polygon = list(first)
    for a, b in zip(second, (second[1], second[2], second[0])):
        output = []
        if not polygon:
            break
        previous = polygon[-1]
        previous_distance = _orient(a, b, previous, axis) * sign
        for current in polygon:
            distance = _orient(a, b, current, axis) * sign
            if (distance >= 0) != (previous_distance >= 0):
                output.append(_mix(previous, current, previous_distance / (previous_distance - distance)))
            if distance >= 0:
                output.append(current)
            previous, previous_distance = current, distance
        polygon = output
    return polygon


def _intersection_points(first, second):
    normals = [cross(sub(t[1], t[0]), sub(t[2], t[0])) for t in (first, second)]
    distances = [[dot(sub(p, other[0]), normal) for p in triangle]
                 for triangle, other, normal in ((first, second, normals[1]),
                                                  (second, first, normals[0]))]
    if any(all(v > 0 for v in row) or all(v < 0 for v in row) for row in distances):
        return []
    if all(v == 0 for v in distances[0]):
        return _coplanar_intersection(first, second, normals[0])
    result = []
    for triangle, other, normal, ds in ((first, second, normals[1], distances[0]),
                                       (second, first, normals[0], distances[1])):
        for i in range(3):
            a, b = triangle[i], triangle[(i + 1) % 3]
            da, db = ds[i], ds[(i + 1) % 3]
            if da == 0 and _contains(a, other, normal):
                result.append(a)
            if da * db < 0:
                point = _mix(a, b, da / (da - db))
                if _contains(point, other, normal):
                    result.append(point)
    return result


def _in_shared_simplex(point, shared):
    if not shared:
        return False
    if len(shared) == 1:
        return point == shared[0]
    a, b = shared[:2]
    direction = sub(b, a)
    offset = sub(point, a)
    return (cross(direction, offset) == (0, 0, 0)
            and 0 <= dot(offset, direction) <= dot(direction, direction))


def _singular_surface_vertices(triangles):
    links = defaultdict(lambda: defaultdict(list))
    for a, b, c in triangles:
        for v, x, y in ((a, b, c), (b, c, a), (c, a, b)):
            links[v][x].append(y)
            links[v][y].append(x)
    singular = 0
    for graph in links.values():
        remaining = set(graph)
        stack = [next(iter(remaining))]
        while stack:
            node = stack.pop()
            if node in remaining:
                remaining.remove(node)
                stack.extend(graph[node])
        degrees = [len(neighbors) for neighbors in graph.values()]
        if remaining or any(d not in (1, 2) for d in degrees) or degrees.count(1) not in (0, 2):
            singular += 1
    return singular


def certify_mesh(mesh, kind="solid", *, pair_budget=DEFAULT_PAIR_BUDGET):
    """Certify a single embedded solid or an orientable surface within explicit work bounds.

    Exact rational predicates describe the supplied float coordinates, not uncertain
    source measurements. Solids require one connected closed outward-oriented component.
    """
    if kind not in {"solid", "surface"}:
        raise ValueError("Expected a solid or surface geometry contract")
    if type(pair_budget) is not int or not 0 <= pair_budget <= 500000:
        raise ValueError("Invalid certification pair budget")
    report = {"kind": kind, "status": "unresolved", "solid_validity_certified": False,
              "surface_validity_certified": False, "self_intersection_certified_absent": False,
              "method": "exact_rational_predicates_on_stored_float_coordinates",
              "face_limit": MAX_CERTIFICATION_FACES,
              "pair_budget": pair_budget, "pairs_visited": 0, "failures": [], "repair_hints": []}
    if len(mesh.triangles) > MAX_CERTIFICATION_FACES:
        report["failures"].append("Certification face budget exceeded")
        report["repair_hints"].append("Reduce mesh complexity or use a larger validated certification backend")
        return report
    topo = topology(mesh, limit=8)
    report["topology"] = topo
    failures = report["failures"]
    if topo["unused_vertices"]:
        failures.append("Unused vertices")
    if topo["nonmanifold_edges"]:
        failures.append("Nonmanifold edges")
    if kind == "solid":
        if topo["boundary_edges"]:
            failures.append("Open boundary edges")
        if not mesh.closed_oriented:
            failures.append("Inconsistent winding or unclosed edges")
        if topo["noncycle_vertex_links"]:
            failures.append("Nonmanifold vertex links")
        if topo["edge_connected_components"]["count"] != 1:
            failures.append("Solid requires one edge-connected component; model assemblies as separate objects")
    else:
        if _singular_surface_vertices(mesh.triangles):
            failures.append("Nonmanifold surface vertex links")
        directions = defaultdict(list)
        for t in mesh.triangles:
            for a, b in zip(t, (t[1], t[2], t[0])):
                directions[min(a, b), max(a, b)].append(1 if a < b else -1)
        if any(len(ds) == 2 and sum(ds) != 0 for ds in directions.values()):
            failures.append("Inconsistent surface winding")
    duplicate = Counter(tuple(sorted(t)) for t in mesh.triangles)
    if any(count > 1 for count in duplicate.values()):
        failures.append("Duplicate triangles")
    vertices = [tuple(Fraction(x) for x in p) for p in mesh.vertices]
    triangles = [tuple(vertices[i] for i in t) for t in mesh.triangles]
    if kind == "solid":
        origin = vertices[0]
        volume6 = sum(dot(sub(a, origin), cross(sub(b, origin), sub(c, origin)))
                      for a, b, c in triangles)
        report["positive_volume"] = volume6 > 0
        if volume6 <= 0:
            failures.append("Nonpositive oriented volume")
    if failures:
        report["status"] = "invalid"
        report["repair_hints"] = [
            "Use recalculate_normals for a closed mesh with inconsistent winding",
            "Use replace_mesh to close boundaries, remove unused vertices or rebuild singular topology",
        ]
        return report
    # Only overlapping AABBs consume the exact-predicate budget. Inclusive
    # comparisons preserve touching candidates and avoid false certification.
    axis = max(range(3), key=lambda k: mesh.bounds[1][k] - mesh.bounds[0][k])
    order = sorted(range(len(triangles)), key=lambda i: (mesh.boxes[i][0][axis], i))
    active = []
    for i in order:
        first = triangles[i]
        a = mesh.boxes[i]
        active = [j for j in active if mesh.boxes[j][1][axis] >= a[0][axis]]
        for j in active:
            b = mesh.boxes[j]
            if any(a[1][k] < b[0][k] or b[1][k] < a[0][k] for k in range(3)):
                continue
            if report["pairs_visited"] >= pair_budget:
                failures.append("Self-intersection pair budget exhausted")
                report["repair_hints"].append("Simplify the mesh and request certification again")
                return report
            report["pairs_visited"] += 1
            shared_ids = set(mesh.triangles[i]).intersection(mesh.triangles[j])
            shared = [vertices[k] for k in sorted(shared_ids)]
            points = _intersection_points(first, triangles[j])
            if any(not _in_shared_simplex(point, shared) for point in points):
                report.update(status="invalid", intersection_triangles=sorted((i, j)))
                failures.append("Self-intersection or contact beyond shared topology")
                report["repair_hints"].append("Rebuild the intersecting faces with replace_mesh")
                return report
        active.append(i)
    report.update(status="certified", self_intersection_certified_absent=True)
    topo["self_intersection_certified_absent"] = True
    report["solid_validity_certified" if kind == "solid" else "surface_validity_certified"] = True
    return report
