import json
import math

import pytest

from src.spatial_inspection import aabb_distance, validate_inspection


def bounds(low, high):
    return {"world_aabb_min": low, "world_aabb_max": high}


def test_aabb_gap_and_overlap():
    a = bounds([0, 0, 0], [1, 1, 1])
    assert aabb_distance(a, bounds([1, 0, 0], [2, 1, 1])) == 0
    assert aabb_distance(a, bounds([0.5, 0, 0], [2, 1, 1])) == 0
    b = bounds([2, 3, 0], [3, 4, 1])
    assert math.isclose(aabb_distance(a, b), math.sqrt(5))
    assert aabb_distance(a, b) == aabb_distance(b, a)


def test_review_uses_real_ids():
    data = {
        "preferred_view": "positive_y", "reason": "Clear view.",
        "findings": [{"object_id": "seat", "observation": "Visible surface."}],
    }
    assert validate_inspection(json.dumps(data), ["seat"]) == data
    with pytest.raises(ValueError, match="Unknown object"):
        validate_inspection(json.dumps(data), ["leg"])
    with pytest.raises(ValueError, match="Unknown view"):
        validate_inspection(json.dumps(data | {"preferred_view": "front"}), ["seat"])
