"""Bounded geometric seating checks for flat, world-Z-up support interfaces.

This measures planar contact, not load capacity, balance, or arbitrary collision.
Non-planar seats require a different explicit attachment contract.
"""
from math import fsum, isfinite


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _area(poly):
    if len(poly) < 3:
        return 0.
    return abs(fsum(_cross(poly[0], poly[i], poly[i+1])
                    for i in range(1, len(poly)-1)))/2


def _clip(subject, clipper):
    """Intersection of two convex projected triangles (CCW clip edges)."""
    if _cross(*clipper) < 0:
        clipper = clipper[::-1]
    out = list(subject)
    for a, b in zip(clipper, clipper[1:]+clipper[:1]):
        if not out:
            break
        previous = out[-1]
        dp = _cross(a, b, previous)
        result = []
        for current in out:
            dc = _cross(a, b, current)
            if (dp >= 0) != (dc >= 0):
                t = dp/(dp-dc)
                result.append(tuple(x+t*(y-x) for x, y in zip(previous, current)))
            if dc >= 0:
                result.append(current)
            previous, dp = current, dc
        out = result
    return out


def extremal_cap(vertices, triangles, *, top):
    """Return oriented horizontal triangles on the highest or lowest plane."""
    if not vertices or not triangles:
        raise ValueError("Support requires nonempty triangle geometry")
    z = (max if top else min)(p[2] for p in vertices)
    extent = max(max(p[k] for p in vertices)-min(p[k] for p in vertices)
                 for k in range(3))
    eps = max(extent*1e-7, 1e-10)
    faces = []
    for face in triangles:
        points = [vertices[i] for i in face]
        if not all(abs(p[2]-z) <= eps for p in points):
            continue
        xy = [tuple(p[:2]) for p in points]
        signed = _cross(*xy)
        if (signed if top else -signed) > eps**2:
            faces.append(xy)
    return z, faces


def _height(point, triangle):
    a, b, c = triangle
    total = _cross(a, b, c)
    u = _cross(a, point, c)/total
    v = _cross(a, b, point)/total
    return a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])


def support_measurement(upper_vertices, upper_triangles, lower_vertices,
                        lower_triangles, *, min_fraction=.05, max_pairs=200000):
    """Find the highest lower surface overlapping the upper bottom footprint.

    Intersect actual projected triangles, then evaluate their linear height
    fields at overlap vertices. A positive-area horizontal contact patch must
    exist at the limiting height; an apex or sloped surface is not a seat.
    For certified single solids, coplanar cap triangles have disjoint interiors.
    The minimum fraction is a geometric policy, not a stability certificate.
    """
    if not isfinite(min_fraction) or not 0 < min_fraction <= 1:
        raise ValueError("Support minimum fraction must be in (0, 1]")
    bottom, upper = extremal_cap(upper_vertices, upper_triangles, top=False)
    top, _ = extremal_cap(lower_vertices, lower_triangles, top=True)
    base_area = fsum(_area(t) for t in upper)
    result = {"delta_z": top-bottom, "upper_area": base_area,
              "lower_area": 0., "overlap_area": 0.,
              "fraction": 0., "min_fraction": min_fraction}
    if not upper:
        return dict(result, status="upper_has_no_flat_base")
    if len(upper)*len(lower_triangles) > max_pairs:
        return dict(result, status="pair_budget_exceeded")
    extent = max(max(p[k] for p in lower_vertices)-min(p[k] for p in lower_vertices)
                 for k in range(3))
    eps = max(extent*1e-7, 1e-10)
    faces = []
    hits = []
    highest = None
    for face in lower_triangles:
        points = [lower_vertices[i] for i in face]
        xy = [tuple(p[:2]) for p in points]
        signed = _cross(*xy)
        if abs(signed) <= eps**2:
            continue
        flat = signed > 0 and max(p[2] for p in points)-min(p[2] for p in points) <= eps
        height = max(p[2] for p in points)
        if flat:
            faces.append((height, _area(xy)))
        for base in upper:
            overlap = _clip(base, xy)
            area = _area(overlap)
            if area <= eps**2:
                continue
            local_top = max(_height(q, points) for q in overlap)
            highest = local_top if highest is None else max(highest, local_top)
            if flat:
                hits.append((height, area))
    if highest is None:
        return dict(result, status="insufficient_overlap")
    result["delta_z"] = highest-bottom
    result["seat_z"] = highest
    result["lower_area"] = fsum(a for z, a in faces if abs(z-highest) <= eps)
    area = fsum(a for z, a in hits if abs(z-highest) <= eps)
    fraction = min(1., area/base_area)
    result.update(overlap_area=area, fraction=fraction)
    if not area:
        return dict(result, status="lower_has_no_flat_seat")
    return dict(result, status="supported" if fraction >= min_fraction else "insufficient_overlap")
