"""Deterministic spatial construction helpers; no object-specific semantics."""
import itertools
from math import dist, isfinite


def path_position(path, at):
    """Interpolate by arc length along a local structural path."""
    if (not isinstance(path, (list, tuple)) or not 2 <= len(path) <= 32
            or not isfinite(at) or not 0 <= at <= 1
            or any(len(p) != 3 or not all(isfinite(v) for v in p) for p in path)):
        raise ValueError("Provide a finite structural path and a normalized position in 0..1")
    lengths = [dist(a, b) for a, b in itertools.pairwise(path)]
    if not all(length > 1e-9 for length in lengths):
        raise ValueError("Structural path segments must have positive length")
    distance = at * sum(lengths)
    for index, length in enumerate(lengths):
        if distance <= length or index == len(lengths) - 1:
            fraction = min(1, distance / length)
            return tuple(a + (b - a) * fraction for a, b in zip(path[index], path[index + 1]))
        distance -= length


def top_at(x, y, vertices, triangles):
    """Highest vertical ray hit on a triangle mesh at world XY; None for empty space."""
    hits = []
    for ia, ib, ic in triangles:
        a,b,c = vertices[ia],vertices[ib],vertices[ic]
        if not min(a[0],b[0],c[0])-1e-9 <= x <= max(a[0],b[0],c[0])+1e-9:
            continue
        if not min(a[1],b[1],c[1])-1e-9 <= y <= max(a[1],b[1],c[1])+1e-9:
            continue
        ux,uy = b[0]-a[0],b[1]-a[1]
        vx,vy = c[0]-a[0],c[1]-a[1]
        determinant = ux*vy-uy*vx
        if determinant == 0:
            continue
        s = ((x-a[0])*vy-(y-a[1])*vx)/determinant
        t = (ux*(y-a[1])-uy*(x-a[0]))/determinant
        if min(s,t,1-s-t) >= -1e-9:
            z = a[2]+s*(b[2]-a[2])+t*(c[2]-a[2])
            if isfinite(z):
                hits.append(z)
    return max(hits, default=None)


def support_offset(upper, lower_vertices, lower_triangles, *, max_work=2000000):
    """Compute vertical translation using actual mesh vertices and local surface hits.

    Positive offset lifts the object; negative lowers it. This is a bounded
    sampled placement, not a full collision or static-stability certificate.
    """
    if not upper or not lower_triangles:
        raise ValueError("Support requires nonempty geometry")
    ordered = sorted(upper, key=lambda p:(p[2],p[0],p[1]))
    if len(ordered)*len(lower_triangles) > max_work:
        raise ValueError("Support sampling budget exceeded; simplify or use explicit attachment")
    gaps = []
    for x,y,z in ordered:
        hit = top_at(x,y,lower_vertices,lower_triangles)
        if hit is not None:
            gaps.append(hit-z)
    if not gaps:
        raise ValueError("No supporting surface below object footprint")
    return max(gaps)

def footprint_shift(upper, lower, uv):
    """Translate bounding-box XY center to normalized coordinates of a supporting mesh."""
    if not upper or not lower:
        raise ValueError("Footprint placement needs nonempty meshes")
    return tuple(min(p[k] for p in lower) + uv[k]*(max(p[k] for p in lower)-min(p[k] for p in lower))
                 - (min(p[k] for p in upper)+max(p[k] for p in upper))/2
                 for k in (0,1))


def relative_point(vertices, uvw):
    """An explicitly chosen normalized anchor within world-space bounds."""
    return tuple(min(p[k] for p in vertices) + uvw[k]*(max(p[k] for p in vertices)-min(p[k] for p in vertices))
                 for k in range(3))


def span_endpoints(start, end, rule):
    """Find two surface anchors with an unobstructed straight centerline."""
    from src.scene_mesh import add, length, mul, sub
    from src.spatial_queries import ray_hit

    a, b = (mesh.nearest(relative_point(mesh.vertices, rule[key + "_at"]))["point"]
            for mesh, key in ((start, "start"), (end, "end")))
    axis = sub(b, a)
    size = length(axis)
    if size < 1e-6:
        raise ValueError("Choose distinct surface points for the span")
    middle = add(a, mul(axis, .5))
    # Exclude the two intended contacts from the finite segment test.
    inset = min(.01, max(1e-7, 2 * max(start.epsilon, end.epsilon) / size))
    origin = add(a, mul(axis, inset))
    for mesh, key in ((start, "start"), (end, "end")):
        hit = ray_hit(mesh.vertices, mesh.triangles, origin, axis, size * (1 - 2 * inset))
        if hit["hit"] or mesh.occupancy(middle, mesh.nearest(middle)["distance"]) == "inside":
            raise ValueError(f"{rule['object']}: span crosses {rule[key]}. Choose facing surfaces. "
                             "Keep both seeds on the same side for an exterior brace.")
    return a, b


def attachment_delta(child_vertices, parent_mesh, rule):
    """Translate a child anchor to a measured parent surface, preserving orientation."""
    anchor = relative_point(child_vertices,rule["anchor"])
    seed = relative_point(parent_mesh.vertices,rule["at"])
    hit = parent_mesh.nearest(seed)
    inset = rule.get("inset",0.)
    destination = tuple(x-inset*n for x,n in zip(hit["point"],hit["normal"]))
    return tuple(x-y for x,y in zip(destination,anchor))
