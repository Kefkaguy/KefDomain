import json
import math

import pytest

from src.art_director import validate_art_plan
from src.planet_spec import PlanetSpec, scatter_directions

PLAN = {
    "tree_count": 70, "relief": 0.08, "distribution": "groves",
    "tree_style": "varied", "palette": "autumn", "lighting": "cinematic",
    "terrain_style": "alpine", "reason": "Introduce a varied forest and stronger lighting.",
}


def test_art_plan_preserves_geometry_contract():
    current = PlanetSpec(seed=99, radius=4, subdivisions=4)
    proposed, reason = validate_art_plan(current, json.dumps(PLAN))
    assert proposed.seed == current.seed
    assert proposed.radius == current.radius
    assert proposed.subdivisions == current.subdivisions
    assert proposed.min_chord == current.min_chord
    assert proposed.lighting == "cinematic"
    assert proposed.tree_style == "varied"
    assert proposed.terrain_style == "alpine"
    assert reason == PLAN["reason"]


def test_grove_sampling_determinism_and_spacing():
    spec = PlanetSpec(distribution="groves")
    points = scatter_directions(spec)
    assert points == scatter_directions(spec)
    assert points != scatter_directions(PlanetSpec())
    assert len(points) == 70
    assert all(
        math.dist(a, b) >= spec.min_chord
        for i, a in enumerate(points) for b in points[i + 1:]
    )


@pytest.mark.parametrize("patch", [
    {"lighting": "execute"}, {"tree_style": "custom"}, {"tree_count": 151},
    {"tree_count": True}, {"relief": float("nan")}, {"radius": 4},
    {"reason": ""}, {"code": "print(1)"}, {"distribution": []},
])
def test_reject_unsupported_art_plan(patch):
    with pytest.raises(ValueError):
        validate_art_plan(PlanetSpec(), json.dumps(PLAN | patch))


def test_reject_duplicate_field():
    raw = json.dumps(PLAN).replace('"tree_count": 70', '"tree_count": 70, "tree_count": 71')
    with pytest.raises(ValueError, match="Duplicate"):
        validate_art_plan(PlanetSpec(), raw)


def test_reject_no_op():
    raw = json.dumps(PLAN | {
        "relief": 0.055, "distribution": "uniform", "tree_style": "classic",
        "palette": "green", "lighting": "soft", "terrain_style": "rolling",
    })
    with pytest.raises(ValueError, match="No change"):
        validate_art_plan(PlanetSpec(), raw)


def test_initial_reference_plan_can_choose_default_spec():
    raw = json.dumps(PLAN | {
        "relief": 0.055, "distribution": "uniform", "tree_style": "classic",
        "palette": "green", "lighting": "soft", "terrain_style": "rolling",
    })
    proposed, reason = validate_art_plan(PlanetSpec(), raw, require_change=False)
    assert proposed == PlanetSpec()
    assert reason == PLAN["reason"]


def test_initial_reference_plan_still_enforces_bounds():
    with pytest.raises(ValueError):
        validate_art_plan(PlanetSpec(), json.dumps(PLAN | {"tree_count": 999}), require_change=False)
