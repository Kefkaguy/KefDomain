"""Bounded profile lofts and raw mesh preflight, independent of Blender."""
from math import cos, isfinite, pi, sin, sqrt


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
    if all(a["center"][2] > b["center"][2] for a, b in zip(sections, sections[1:])):
        sections = list(reversed(sections))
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


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _cross3(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _unit(a):
    length = sqrt(_dot(a, a))
    if length <= 1e-9:
        raise InvalidFace("Sweep contains a zero-length segment or reversal")
    return tuple(x/length for x in a)


def sweep(path, radii, sides=8):
    """Closed polygonal tube with parallel-transport-like frames and variable radius."""
    if not 2 <= len(path) <= 24 or len(radii) != len(path) or not 3 <= sides <= 24:
        raise InvalidFace("Sweep requires 2..24 points, one radius per point and 3..24 sides")
    if any(not isfinite(x) for p in path for x in p) or any(not isfinite(r) or r <= 0 for r in radii):
        raise InvalidFace("Sweep requires finite coordinates and positive radii")
    directions = [_unit(_sub(b, a)) for a, b in zip(path, path[1:])]
    tangents = [directions[0]]
    tangents.extend(_unit(tuple(x+y for x, y in zip(a,b))) for a,b in zip(directions,directions[1:]))
    tangents.append(directions[-1])
    normal = None
    vertices = []
    for p, r, t in zip(path, radii, tangents):
        if normal is None or abs(_dot(normal, t)) > .999:
            seed = min(((1,0,0),(0,1,0),(0,0,1)), key=lambda a: abs(_dot(a,t)))
        else:
            seed = normal
        projection = _dot(seed,t)
        normal = _unit(tuple(x-projection*y for x,y in zip(seed,t)))
        binormal = _cross3(t, normal)
        for i in range(sides):
            angle = 2*pi*i/sides
            vertices.append(tuple(x+r*(cos(angle)*u+sin(angle)*v)
                                  for x,u,v in zip(p,normal,binormal)))
    if any(abs(x)>10000 or not isfinite(x) for p in vertices for x in p):
        raise InvalidFace("Sweep exceeds coordinate limits")
    faces = [tuple(reversed(range(sides)))]
    for k in range(len(path)-1):
        a,b = k*sides,(k+1)*sides
        for i in range(sides):
            j = (i+1)%sides
            # Triangulate bent, potentially nonplanar side quads deterministically.
            faces.extend(((a+i,a+j,b+j),(a+i,b+j,b+i)))
    faces.append(tuple(range(len(vertices)-sides,len(vertices))))
    return vertices, faces


def mesh_payload(params):
    raw = {"vertices", "faces"}
    procedural = {"profile", "sections"}
    keys = set(params)
    sweep_keys = {"path", "radii", "sides"}
    if keys & sweep_keys:
        if not {"path","radii"} <= keys or keys & (raw | procedural):
            raise InvalidFace("Use path/radii (optional sides) without other mesh representations")
        return sweep(params["path"],params["radii"],params.get("sides",8))
    if keys & procedural:
        if not procedural <= keys or keys & raw:
            raise InvalidFace("loft_mesh needs profile and sections only; raw_mesh needs vertices and faces only")
        return loft(params["profile"], params["sections"])
    if not raw <= keys:
        raise InvalidFace("Provide vertices and faces, or profile and sections")
    points, faces = params["vertices"], params["faces"]
    if any(len(set(f)) != len(f) or min(f) < 0 or max(f) >= len(points) for f in faces):
        raise InvalidFace("Face has repeated or out-of-range vertex indices")
    if len({tuple(sorted(f)) for f in faces}) != len(faces):
        raise InvalidFace("Duplicate face vertex sets")
    return points, faces
