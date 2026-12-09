import math

import pytest

from src.planet_spec import PlanetSpec, scatter_directions, terrain_radius


def test_scatter_determinism_and_spacing():
    spec = PlanetSpec()
    a = scatter_directions(spec)
    assert a == scatter_directions(spec)
    assert a != scatter_directions(PlanetSpec(seed=43))
    assert len(a) == spec.tree_count
    assert all(math.isclose(math.hypot(*p), 1.0) for p in a)
    assert all(
        math.dist(p, q) >= spec.min_chord
        for i, p in enumerate(a)
        for q in a[i + 1:]
    )


def test_relief_bounds():
    spec = PlanetSpec()
    for direction in scatter_directions(spec):
        assert spec.radius * (1 - spec.relief) <= terrain_radius(direction, spec)
        assert terrain_radius(direction, spec) <= spec.radius * (1 + spec.relief)


@pytest.mark.parametrize("kwargs", [
    {"radius": 0}, {"radius": float("nan")}, {"tree_count": True},
    {"subdivisions": 7}, {"relief": 0.5}, {"min_chord": 0},
])
def test_invalid_spec(kwargs):
    with pytest.raises(ValueError):
        PlanetSpec(**kwargs)


def test_empty_scatter():
    assert scatter_directions(PlanetSpec(tree_count=0)) == []


def test_infeasible_scatter():
    with pytest.raises(ValueError, match="Cannot place"):
        scatter_directions(PlanetSpec(tree_count=300, min_chord=0.8))


def test_alpine_relief_is_bounded_and_distinct():
    spec = PlanetSpec(terrain_style="alpine", relief=0.12)
    rolling = PlanetSpec(relief=0.12)
    directions = scatter_directions(spec)
    values = [terrain_radius(p, spec) for p in directions]
    assert all(spec.radius * 0.88 <= v <= spec.radius * 1.12 for v in values)
    assert values != [terrain_radius(p, rolling) for p in directions]
