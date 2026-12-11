"""Deterministic spatial construction helpers; no object-specific semantics."""
from math import isfinite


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


def attachment_delta(child_vertices, parent_mesh, rule):
    """Translate a child anchor to a measured parent surface, preserving orientation."""
    anchor = relative_point(child_vertices,rule["anchor"])
    seed = relative_point(parent_mesh.vertices,rule["at"])
    hit = parent_mesh.nearest(seed)
    inset = rule.get("inset",0.)
    destination = tuple(x-inset*n for x,n in zip(hit["point"],hit["normal"]))
    return tuple(x-y for x,y in zip(destination,anchor))
