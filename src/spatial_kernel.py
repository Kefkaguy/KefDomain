"""Immutable mesh math. Coordinates are tuples; the Blender adapter owns tessellation."""

from dataclasses import dataclass
from math import acos, cos, dist, hypot, isfinite, pi, sin
from random import Random


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def scale(v, s):
    return tuple(x * s for x in v)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def unit(v):
    length = hypot(*v)
    return scale(v, 1 / length) if length else (0., 0., 0.)


def transform(matrix, point):
    """Apply an affine 4x4 matrix to a point in homogeneous coordinates."""
    return tuple(dot(row, (*point, 1.)) for row in matrix[:3])


@dataclass(frozen=True)
class MeshSnapshot:
    points: tuple
    edges: tuple
    faces: tuple
    triangles: tuple

    def __post_init__(self):
        for key in ("points", "edges", "faces", "triangles"):
            object.__setattr__(self, key, tuple(tuple(row) for row in getattr(self, key)))

    @property
    def bounds(self):
        return tuple(tuple(fn(axis) for axis in zip(*self.points)) for fn in (min, max)) if (
            self.points
        ) else None

    @property
    def tolerance(self):
        return max(1e-12, dist(*self.bounds) * 1e-7) if self.points else 1e-12

    def adjacency(self):
        neighbors = [set() for _ in self.points]
        for a, b in self.edges:
            neighbors[a].add(b)
            neighbors[b].add(a)
        return tuple(tuple(sorted(row)) for row in neighbors)

    def components(self, adjacency=None):
        graph = self.adjacency() if adjacency is None else adjacency
        seen = set()
        result = []
        for root in range(len(graph)):
            if root in seen:
                continue
            stack = [root]
            seen.add(root)
            component = []
            while stack:
                vertex = stack.pop()
                component.append(vertex)
                for neighbor in graph[vertex]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        stack.append(neighbor)
            result.append(tuple(sorted(component)))
        return tuple(result)

    def normals(self):
        normals = [(0., 0., 0.)] * len(self.points)
        for indices in self.triangles:
            a, b, c = (self.points[i] for i in indices)
            normal = cross(sub(b, a), sub(c, a))
            for i in indices:
                normals[i] = add(normals[i], normal)
        return tuple(unit(v) for v in normals)

    def quality(self):
        if any(not all(isfinite(x) for x in v) for v in self.points):
            raise ValueError("Nonfinite vertex coordinates")
        incidence = {}
        winding = {}
        for face in self.faces:
            for a, b in zip(face, (*face[1:], face[0])):
                key = (min(a, b), max(a, b))
                incidence[key] = incidence.get(key, 0) + 1
                winding[key] = winding.get(key, 0) + (1 if a < b else -1)
        eps = self.tolerance
        collapsed = sum(dist(self.points[a], self.points[b]) <= eps for a, b in self.edges)
        degenerate, aspect, area, volume = 0, 0., 0., 0.
        origin = self.points[0] if self.points else (0., 0., 0.)
        for i, j, k in self.triangles:
            a, b, c = (sub(self.points[n], origin) for n in (i, j, k))
            twice_area = hypot(*cross(sub(b, a), sub(c, a)))
            longest = max(dist(a, b), dist(b, c), dist(a, c))
            if twice_area <= eps * longest or longest <= eps:
                degenerate += 1
            else:
                aspect = max(aspect, longest**2 / twice_area)
            area += twice_area / 2
            volume += dot(a, cross(b, c)) / 6
        graph = self.adjacency()
        normals = self.normals()
        angles = [acos(max(-1., min(1., dot(normals[a], normals[b]))))
                  for a, b in self.edges if any(normals[a]) and any(normals[b])]
        boundary = sum(n == 1 for n in incidence.values())
        nonmanifold = sum(n > 2 for n in incidence.values())
        loose = sum(tuple(sorted(edge)) not in incidence for edge in self.edges)
        consistent_closed = bool(self.faces and not (boundary or nonmanifold or loose)
                                 and all(value == 0 for value in winding.values())
                                 and all(graph))
        return {"vertices": len(self.points), "edges": len(self.edges), "faces": len(self.faces),
                "triangles": len(self.triangles), "bounds": self.bounds, "area": area,
                "collapsed_edges": collapsed, "degenerate_triangles": degenerate,
                "max_triangle_aspect": aspect, "boundary_edges": boundary,
                "nonmanifold_edges": nonmanifold, "loose_edges": loose,
                "components": len(self.components(graph)), "closed_oriented": consistent_closed,
                "signed_volume": volume if consistent_closed and not degenerate else None,
                "mean_normal_change_rad": sum(angles) / len(angles) if angles else 0.}


def select(snapshot, bounds=None):
    if bounds is None:
        return tuple(range(len(snapshot.points)))
    low, high = bounds
    tolerance = snapshot.tolerance
    return tuple(
        i for i, point in enumerate(snapshot.points)
        if all(
            a - tolerance <= x <= b + tolerance
            for a, x, b in zip(low, point, high, strict=True)
        )
    )


def deform(mesh, indices, *, mode, amount, direction=(0., 0., 1.), center=(0., 0., 0.),
           radius=None, seed=0, frequency=1., limit=None):
    """Evaluate one displacement per selected vertex against the same snapshot."""
    axis = unit(direction)
    if mode in {"directional", "noise", "bend", "twist", "taper"} and not any(axis):
        raise ValueError("Direction must be nonzero")
    normals = mesh.normals() if mode == "normal" else None
    graph = mesh.adjacency() if mode == "smooth" else None
    rng = Random(seed)
    waves = [(unit(tuple(rng.uniform(-1, 1) for _ in range(3))), rng.random() * 2*pi)
             for _ in range(4)] if mode == "noise" else ()
    output = list(mesh.points)
    selected = sorted(set(indices))
    if not selected:
        raise ValueError("Region contains no vertices")
    cap = limit if limit is not None else dist(*mesh.bounds) or mesh.tolerance
    for i in selected:
        point = mesh.points[i]
        offset = sub(point, center)
        height = dot(offset, axis)
        weight = max(0., 1. - hypot(*offset) / radius) if radius is not None else 1.
        if mode == "directional":
            change = scale(axis, amount)
        elif mode == "normal":
            change = scale(normals[i], amount)
        elif mode == "noise":
            field = sum(sin(dot(offset, wave) * frequency + phase) for wave, phase in waves) / 4
            change = scale(axis, amount * field)
        elif mode == "smooth":
            neighbors = graph[i]
            change = tuple(amount * sum(mesh.points[j][k] - point[k] for j in neighbors)
                           / len(neighbors) if neighbors else 0. for k in range(3))
        elif mode == "taper":
            change = scale(sub(offset, scale(axis, height)), height * amount)
        elif mode == "twist":
            angle = height * amount
            radial = sub(offset, scale(axis, height))
            change = add(scale(radial, cos(angle) - 1), scale(cross(axis, radial), sin(angle)))
        elif mode == "bend":
            # Bend the direction axis itself into a circular arc, retaining cross sections.
            other = (1., 0., 0.) if abs(axis[0]) < 0.9 else (0., 1., 0.)
            side = unit(cross(axis, other))
            angle = height * amount
            transverse = dot(offset, side)
            axial = sin(angle) / amount - height - transverse * sin(angle) if amount else 0.
            lateral = (2*sin(angle/2)**2 / amount + transverse * (cos(angle) - 1)
                       if amount else 0.)
            change = add(scale(axis, axial), scale(side, lateral))
        else:
            raise ValueError(f"Unknown deformation: {mode}")
        move = scale(change, weight)
        if hypot(*move) > cap + mesh.tolerance:
            raise ValueError(f"Vertex {i} exceeds displacement limit {cap:g}")
        output[i] = add(point, move)
    return tuple(output)


def mesh_delta(before, after):
    same = (len(before.points) == len(after.points) and before.edges == after.edges
            and before.faces == after.faces)
    if not same:
        return {"topology_preserved": False, "max_displacement": None, "max_edge_strain": None}
    motion = max((dist(a, b) for a, b in zip(before.points, after.points, strict=True)), default=0.)
    eps = before.tolerance
    strain = 0.
    for a, b in before.edges:
        old, new = dist(before.points[a], before.points[b]), dist(after.points[a], after.points[b])
        strain = max(strain, abs(new - old) / max(old, eps))
    return {"topology_preserved": True, "max_displacement": motion, "max_edge_strain": strain}
