import json
import math
from collections import Counter

import pytest

from src.art_director import validate_art_plan
from src.planet_ocean import angular_area, coast_mesh, inland_direction, unit
from src.planet_spec import PlanetSpec, scatter_directions


def sphere_fixture():
    # An independently subdivided octahedron, with shared midpoint vertices.
    vertices = [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0),
                (0, 0, 1), (0, 0, -1)]
    faces = [(i, (i + 1) % 4, 4) for i in range(4)]
    faces += [((i + 1) % 4, i, 5) for i in range(4)]
    for _ in range(4):
        midpoints = {}
        refined = []

        def midpoint(a, b, cache):
            key = tuple(sorted((a, b)))
            if key not in cache:
                cache[key] = len(vertices)
                vertices.append(unit(tuple(x + y for x, y in zip(
                    vertices[a], vertices[b], strict=True,
                ))))
            return cache[key]

        for a, b, c in faces:
            ab = midpoint(a, b, midpoints)
            bc = midpoint(b, c, midpoints)
            ca = midpoint(c, a, midpoints)
            refined.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        faces = refined
    return vertices, faces


@pytest.mark.parametrize("coverage", [0.25, 0.5, 0.65])
def test_coast_mesh_is_closed_and_matches_coverage(coverage):
    spec = PlanetSpec(ocean_coverage=coverage, relief=0.09)
    vertices, faces = sphere_fixture()
    positions, triangles, water = coast_mesh(vertices, faces, spec)
    assert (positions, triangles, water) == coast_mesh(vertices, faces, spec)
    assert any(water) and not all(water)
    counts = Counter(
        tuple(sorted((a, b)))
        for tri in triangles
        for a, b in zip(tri, (*tri[1:], tri[0]), strict=True)
    )
    assert all(count == 2 for count in counts.values())
    areas = [angular_area(*(positions[i] for i in tri)) for tri in triangles]
    assert all(area > 0 for area in areas)
    assert math.isclose(sum(areas), 4 * math.pi, rel_tol=1e-8)
    measured = sum(area for area, wet in zip(areas, water, strict=True) if wet) / (4 * math.pi)
    assert abs(measured - coverage) < 0.05
    for tri, wet in zip(triangles, water, strict=True):
        if wet:
            assert all(math.isclose(math.dist(positions[i], (0, 0, 0)), spec.radius) for i in tri)
    assert max(math.dist(p, (0, 0, 0)) for p in positions) <= spec.radius * (
        1 + spec.relief + 1e-9
    )


def test_inland_scatter():
    spec = PlanetSpec(ocean_coverage=0.5, tree_count=45)
    points = scatter_directions(spec)
    assert len(points) == spec.tree_count
    assert points == scatter_directions(spec)
    assert all(inland_direction(p, spec) for p in points)
    assert all(
        math.dist(a, b) >= spec.min_chord
        for i, a in enumerate(points) for b in points[i + 1:]
    )


@pytest.mark.parametrize("value", [-0.1, 0.71, True, float("nan")])
def test_invalid_ocean_coverage(value):
    with pytest.raises(ValueError):
        PlanetSpec(ocean_coverage=value)


def test_reference_plan_can_request_ocean():
    current = PlanetSpec()
    raw = json.dumps({
        "tree_count": 45, "relief": 0.08, "distribution": "groves",
        "tree_style": "varied", "palette": "green", "lighting": "soft",
        "terrain_style": "rolling", "ocean_coverage": 0.5, "reason": "Add blue oceans.",
    })
    planned, _ = validate_art_plan(current, raw, reference=True)
    assert planned.ocean_coverage == 0.5
    with pytest.raises(ValueError, match="Unexpected"):
        validate_art_plan(current, raw)
