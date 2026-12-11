"""Bounded profile lofts and raw mesh preflight, independent of Blender."""
from math import isfinite


class InvalidFace(ValueError):
    code = "invalid_face"


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _intersects(a, b, c, d):
    def on(p, q, r):
        return (_cross(p, q, r) == 0 and
                all(min(x, y) <= z <= max(x, y) for x, y, z in zip(p, q, r)))
    x, y, z, w = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    return ((x > 0 > y or y > 0 > x) and (z > 0 > w or w > 0 > z)
            or on(a, b, c) or on(a, b, d) or on(c, d, a) or on(c, d, b))


def loft(profile, sections):
    """Close a simple XY perimeter across ordered horizontal sections."""
    profile = [tuple(p) for p in profile]
    n = len(profile)
    if not 3 <= n <= 32 or len(set(profile)) != n or not 2 <= len(sections) <= 12:
        raise InvalidFace("Loft requires 3..32 distinct profile vertices and 2..12 sections")
    if any(not isfinite(x) for p in profile for x in p):
        raise InvalidFace("Nonfinite profile")
    for i in range(n):
        a, b = profile[i], profile[(i+1) % n]
        if _cross(profile[i-1], a, b) == 0:
            raise InvalidFace("Remove collinear profile corners")
        for j in range(i+1, n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            if _intersects(a, b, profile[j], profile[(j+1) % n]):
                raise InvalidFace("Profile perimeter self-intersects")
    area = sum(a[0]*b[1]-a[1]*b[0] for a, b in zip(profile, profile[1:]+profile[:1]))
    if not area:
        raise InvalidFace("Zero-area profile")
    if area < 0:
        profile.reverse()
    vertices = []
    previous_z = float("-inf")
    for section in sections:
        x, y, z = section["center"]
        sx, sy = section["scale"]
        if z <= previous_z or min(sx, sy) <= 0:
            raise InvalidFace("Section heights must strictly increase and scales must be positive")
        previous_z = z
        vertices.extend((x+u*sx, y+v*sy, z) for u, v in profile)
    if any(not isfinite(x) or abs(x) > 10000 for p in vertices for x in p):
        raise InvalidFace("Loft coordinates outside allowed bounds")
    faces = [tuple(reversed(range(n)))]
    for k in range(len(sections)-1):
        low, high = k*n, (k+1)*n
        for i in range(n):
            j = (i+1) % n
            faces.append((low+i, low+j, high+j, high+i))
    faces.append(tuple(range(len(vertices)-n, len(vertices))))
    return vertices, faces


def mesh_payload(params):
    raw = {"vertices", "faces"}
    procedural = {"profile", "sections"}
    keys = set(params)
    if keys & procedural:
        if not procedural <= keys or keys & raw:
            raise InvalidFace("Use exactly profile/sections or vertices/faces")
        return loft(params["profile"], params["sections"])
    if not raw <= keys:
        raise InvalidFace("Provide vertices and faces, or profile and sections")
    points, faces = params["vertices"], params["faces"]
    if any(len(set(f)) != len(f) or min(f) < 0 or max(f) >= len(points) for f in faces):
        raise InvalidFace("Face has repeated or out-of-range vertex indices")
    if len({tuple(sorted(f)) for f in faces}) != len(faces):
        raise InvalidFace("Duplicate face vertex sets")
    return points, faces
