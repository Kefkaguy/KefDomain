"""Platform-neutral triangle geometry with a BVH and explicit sign uncertainty."""
from collections import defaultdict
from heapq import heappop, heappush
from math import acos, atan2, dist, isfinite, pi, sqrt
import os


def xyz(p):
    p = tuple(float(x) for x in p)
    if len(p) != 3 or not all(isfinite(x) for x in p):
        raise ValueError("Expected finite XYZ")
    return p


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def mul(a, k):
    return tuple(x * k for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def length(a):
    return sqrt(dot(a, a))


def bounds(points):
    axes = tuple(zip(*points))
    if len(axes) != 3 or not all(axes):
        raise ValueError("Expected nonempty XYZ bounds")
    return tuple(tuple(fn(axis) for axis in axes) for fn in (min, max))


def box_distance2(p, bb):
    return sum(max(lo-x, 0., x-hi)**2 for x, lo, hi in zip(p, *bb))


def closest(p, a, b, c):
    """Closest point on a nondegenerate triangle, including its boundary."""
    ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return a
    bp = sub(p, b)
    d3, d4 = dot(ab, bp), dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1*d4-d3*d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return add(a, mul(ab, d1/(d1-d3)))
    cp = sub(p, c)
    d5, d6 = dot(ab, cp), dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5*d2-d1*d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return add(a, mul(ac, d2/(d2-d6)))
    va = d3*d6-d5*d4
    if va <= 0 and d4-d3 >= 0 and d5-d6 >= 0:
        return add(b, mul(sub(c, b), (d4-d3)/(d4-d3+d5-d6)))
    inv = 1/(va+vb+vc)
    return add(a, add(mul(ab, vb*inv), mul(ac, vc*inv)))


class TriangleMesh:
    """Immutable-by-contract world-space snapshot; no Blender dependency."""

    def __init__(self, vertices, triangles):
        self.vertices = tuple(xyz(p) for p in vertices)
        self.triangles = tuple(tuple(t) for t in triangles)
        if not self.vertices or not self.triangles:
            raise ValueError("Mesh must contain triangles")
        self.bounds = bounds(self.vertices)
        self.epsilon = max(dist(*self.bounds)*1e-10, 1e-12)
        edges = defaultdict(list)
        self.normals, self.feature, self.variation, self.boxes = [], [], [], []
        self.area = self.oriented_volume = 0.
        origin = self.vertices[0]
        for i, t in enumerate(self.triangles):
            if (len(t) != 3 or any(type(k) is not int or not 0 <= k < len(self.vertices)
                                   for k in t) or len(set(t)) != 3):
                raise ValueError("Invalid triangle indices")
            a, b, c = (self.vertices[k] for k in t)
            n = cross(sub(b, a), sub(c, a))
            if length(n) <= self.epsilon**2:
                raise ValueError("Degenerate triangle")
            self.normals.append(mul(n, 1/length(n)))
            self.area += length(n)/2
            self.oriented_volume += dot(sub(a, origin), cross(sub(b, origin), sub(c, origin)))/6
            self.feature.append(min(dist(a, b), dist(b, c), dist(c, a)))
            self.variation.append(0.)
            self.boxes.append(bounds((a, b, c)))
            for u, v in zip(t, (t[1], t[2], t[0])):
                edges[min(u, v), max(u, v)].append((i, 1 if u < v else -1))
        self.closed_oriented = all(len(e) == 2 and e[0][1] != e[1][1]
                                   for e in edges.values())
        for edge in edges.values():
            for i, _ in edge:
                for j, _ in edge:
                    if i != j:
                        angle = acos(max(-1., min(1., dot(self.normals[i], self.normals[j]))))
                        self.variation[i] = max(self.variation[i], angle)
        self.nodes = []
        self.native = None
        library = os.environ.get("KEFDOMAIN_NATIVE_LIBRARY")
        if library:
            from src.native_geometry import NativeMesh

            self.native = NativeMesh(library, self.vertices, self.triangles)
            self.root = None
        else:
            self.root = self._build(tuple(range(len(self.triangles))))

    @property
    def native_bytes(self):
        return self.native.resident_bytes if self.native else 0

    def _build(self, ids):
        bb = bounds(p for i in ids for p in self.boxes[i])
        idx = len(self.nodes)
        self.nodes.append(None)
        if len(ids) <= 8:
            self.nodes[idx] = (bb, None, None, ids)
        else:
            axis = max(range(3), key=lambda k: bb[1][k]-bb[0][k])
            order = sorted(ids, key=lambda i: self.boxes[i][0][axis]+self.boxes[i][1][axis])
            mid = len(order)//2
            self.nodes[idx] = (bb, self._build(order[:mid]), self._build(order[mid:]), ())
        return idx

    def nearest(self, point):
        p = xyz(point)
        if self.native:
            i, q, distance = self.native.nearest(p)
            return {"distance": distance, "point": q, "normal": self.normals[i],
                    "triangle": i, "normal_variation": self.variation[i],
                    "feature_scale": self.feature[i]}
        best, found = float("inf"), None
        queue = [(box_distance2(p, self.bounds), self.root)]
        while queue:
            lower, node = heappop(queue)
            if lower > best:
                break
            _, left, right, ids = self.nodes[node]
            for i in ids:
                q = closest(p, *(self.vertices[k] for k in self.triangles[i]))
                delta = sub(p, q)
                d2 = dot(delta, delta)
                if d2 < best or (d2 == best and found is not None and i < found[0]):
                    best, found = d2, (i, q)
            if left is not None:
                for child in (left, right):
                    lower = box_distance2(p, self.nodes[child][0])
                    if lower <= best:
                        heappush(queue, (lower, child))
        i, q = found
        return {"distance": sqrt(best), "point": q, "normal": self.normals[i],
                "triangle": i, "normal_variation": self.variation[i],
                "feature_scale": self.feature[i]}

    def occupancy(self, point, distance):
        """Winding estimate, not a certificate of solid validity."""
        if distance <= self.epsilon:
            return "surface"
        if not self.closed_oriented:
            return "unknown"
        if box_distance2(point, self.bounds) > 0:
            return "outside"
        if self.native:
            winding = self.native.winding(point)
        else:
            total = 0.
            for t in self.triangles:
                a, b, c = (sub(self.vertices[i], point) for i in t)
                la, lb, lc = length(a), length(b), length(c)
                denominator = la*lb*lc+dot(a, b)*lc+dot(b, c)*la+dot(c, a)*lb
                total += 2*atan2(dot(a, cross(b, c)), denominator)
            winding = abs(total)/(4*pi)
        if winding < 1e-5:
            return "outside"
        if abs(winding-1) < 1e-5:
            return "inside"
        return "unknown"

    def complexity(self):
        return [{"triangle": i, "normal_variation": n, "feature_scale": self.feature[i]}
                for i, n in enumerate(self.variation)]
