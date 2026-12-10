from math import isclose

import pytest

from src.scene_space import SceneSpace, box, sphere


def test_lazy_error_bounds_and_occupancy():
    space = SceneSpace(max_cells=64)
    oracle = sphere((0, 0, 0), 0.5)
    space.register("sphere", oracle)
    assert space.cached_cells == 0
    for point in [(0, 0, 0), (0.5, 0, 0), (1, 1, 1), (0.2, -0.3, 0.4)]:
        sample = space.query("sphere", point, tolerance=0.01)
        assert abs(sample.estimate - oracle(point)) <= sample.error_bound + 1e-12
        assert sample.tolerance_met
    assert space.query("sphere", (0, 0, 0), tolerance=0.01).occupancy == "inside"
    assert space.query("sphere", (1, 1, 1), tolerance=0.01).occupancy == "outside"
    assert space.query("sphere", (0.5, 0, 0), tolerance=0.01).occupancy == "unknown"


def test_budget_sleep_and_revision():
    space = SceneSpace(max_cells=3)
    space.register("a", sphere((0, 0, 0), 0.5))
    before = space.query("a", (0.1, 0.2, 0.3), tolerance=0.005)
    assert space.cached_cells <= 3
    assert space.evictions > 0
    assert space.sleep("a") > 0
    assert space.cached_cells == 0
    assert space.query("a", (0.1, 0.2, 0.3), tolerance=0.005) == before
    assert space.register("a", sphere((0, 0, 0), 0.9)) == 2
    assert space.cached_cells == 0
    after = space.query("a", (0.1, 0.2, 0.3), tolerance=0.005)
    assert after.revision == 2
    assert isclose(before.estimate - after.estimate, 0.4)


def test_depth_limit_and_fixed_depth():
    space = SceneSpace(max_depth=2)
    space.register("box", box((0, 0, 0), (0.3, 0.4, 0.5)))
    result = space.query("box", (1, 1, 1), tolerance=0.001)
    assert not result.tolerance_met
    assert len(result.path) == 2
    fixed = space.query("box", (0, 0, 0), tolerance=0.001, uniform_depth=2)
    assert len(fixed.path) == 2


def test_invalid_inputs():
    with pytest.raises(ValueError):
        SceneSpace(max_cells=0)
    space = SceneSpace()
    space.register("a", sphere((0, 0, 0), 0.5))
    with pytest.raises(ValueError):
        space.query("a", (2, 0, 0), tolerance=0.1)
    with pytest.raises(ValueError):
        space.query("a", (0, 0, 0), tolerance=0)
    with pytest.raises(ValueError):
        space.query("a", (float("nan"), 0, 0), tolerance=0.1)
