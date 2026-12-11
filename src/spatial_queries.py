"""Platform-neutral, bounded world-space ray queries."""
from math import isfinite

from src.scene_mesh import add, cross, dot, length, mul, sub, xyz


def ray_hit(vertices, triangles, point, direction, max_distance=100000., *,
            triangle_budget=200000):
    origin, vector = xyz(point), xyz(direction)
    size = length(vector)
    if not size or not isfinite(size) or not isfinite(max_distance) or max_distance <= 0:
        raise ValueError("Ray needs nonzero finite direction and positive distance")
    if len(triangles) > triangle_budget:
        raise ValueError("Ray triangle budget exceeded")
    vector = mul(vector, 1/size)
    best = None
    for i, face in enumerate(triangles):
        a,b,c = (vertices[k] for k in face)
        edge1, edge2 = sub(b,a), sub(c,a)
        p = cross(vector, edge2)
        det = dot(edge1, p)
        normal = cross(edge1, edge2)
        area = length(normal)
        if not area or abs(det) <= area*1e-12:
            continue
        offset = sub(origin, a)
        u = dot(offset,p)/det
        q = cross(offset,edge1)
        v = dot(vector,q)/det
        t = dot(edge2,q)/det
        if min(u,v,1-u-v) < -1e-10 or not 0 <= t <= max_distance:
            continue
        if best is None or t < best["distance"]:
            best = {"hit": True, "distance": t, "triangle": i,
                    "point": add(origin,mul(vector,t)), "normal": mul(normal,1/area)}
    return best if best is not None else {"hit": False}
