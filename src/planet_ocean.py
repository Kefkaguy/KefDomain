"""Deterministic continent field and shared-edge shoreline triangulation."""

import math
from functools import lru_cache


def continent_field(direction, seed):
    x, y, z = direction
    phase = (seed % 10000) * 0.013
    return (
        0.48 * math.sin(2.8 * x + 1.2 * z + phase) * math.cos(2.3 * y - phase)
        + 0.30 * math.sin(3.1 * z - 1.8 * y + phase)
        + 0.14 * math.cos(5.3 * x + 4.7 * y - 2.1 * z)
        + 0.08 * math.sin(8.1 * y + 4.2 * z)
    )


@lru_cache(maxsize=128)
def sea_threshold(seed, coverage):
    """Approximate angular coverage by a fixed equal-area spherical sample."""
    count = 4096
    golden_angle = math.pi * (3 - math.sqrt(5))
    values = []
    for i in range(count):
        z = 1 - 2 * (i + 0.5) / count
        radius = math.sqrt(1 - z * z)
        phi = golden_angle * i
        values.append(continent_field((radius * math.cos(phi), radius * math.sin(phi), z), seed))
    values.sort()
    index = max(1, min(count - 1, round(coverage * count)))
    return (values[index - 1] + values[index]) / 2


def signed_land(direction, spec):
    return continent_field(direction, spec.seed) - sea_threshold(spec.seed, spec.ocean_coverage)


def inland_direction(direction, spec):
    """Conservative field margin; actual mesh raycasts also verify land placement."""
    return not spec.ocean_coverage or signed_land(direction, spec) > 0.06


def unit(vector):
    length = math.sqrt(sum(v * v for v in vector))
    return tuple(v / length for v in vector)


def coast_mesh(directions, faces, spec):
    """Split crossed triangles; coast vertices shared by both land and water.

    Returns positions, triangular faces, water-face flags. A single closed
    exterior mesh avoids coincident shells and hidden sea-floor geometry.
    Ocean points lie on the sea-level sphere; land rises radially from it.
    """
    if spec.ocean_coverage <= 0:
        raise ValueError("Coastal mesh requires positive ocean coverage.")
    directions = [unit(v) for v in directions]
    scores = [signed_land(v, spec) for v in directions]
    scores = [s if abs(s) > 1e-9 else 1e-9 for s in scores]
    positions = []
    for direction, score in zip(directions, scores, strict=True):
        elevation = math.sqrt(min(1.0, max(0.0, score) / 0.8))
        if spec.terrain_style == "alpine":
            x, y, z = direction
            ridge = 1 - abs(math.sin(3.5 * x + 2 * y - z + spec.seed * 0.013))
            elevation *= 0.50 + 0.50 * ridge**3
        radius = spec.radius * (1 + spec.relief * elevation)
        positions.append(tuple(radius * v for v in direction))
    crossings = {}
    triangles, water = [], []

    def crossing(a, b):
        key = tuple(sorted((a, b)))
        if key not in crossings:
            t = scores[a] / (scores[a] - scores[b])
            direction = unit(tuple(
                (1 - t) * u + t * v
                for u, v in zip(directions[a], directions[b], strict=True)
            ))
            crossings[key] = len(positions)
            positions.append(tuple(spec.radius * v for v in direction))
        return crossings[key]

    for face in faces:
        if len(face) != 3:
            raise ValueError("Coastal mesh input must be triangulated.")
        for is_water in (False, True):
            polygon = []
            for a, b in zip(face, (*face[1:], face[0]), strict=True):
                a_inside = (scores[a] < 0) == is_water
                b_inside = (scores[b] < 0) == is_water
                if a_inside:
                    polygon.append(a)
                if a_inside != b_inside:
                    polygon.append(crossing(a, b))
            for i in range(1, len(polygon) - 1):
                triangles.append((polygon[0], polygon[i], polygon[i + 1]))
                water.append(is_water)
    return positions, triangles, water


def angular_area(a, b, c):
    """Solid angle of a spherical triangle, in steradians."""
    a, b, c = unit(a), unit(b), unit(c)

    def dot(u, v):
        return sum(x * y for x, y in zip(u, v, strict=True))

    cross = (b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2],
             b[0] * c[1] - b[1] * c[0])
    return 2 * math.atan2(abs(dot(a, cross)), 1 + dot(a, b) + dot(b, c) + dot(c, a))
