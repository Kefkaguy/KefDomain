import json

import pytest

from src.planet_planner import validate_edit
from src.planet_spec import PlanetSpec


def test_edit_preserves_other_fields():
    current = PlanetSpec(seed=123, radius=4, subdivisions=4)
    proposed, reason = validate_edit(
        current, '{"tree_count":100,"relief":0.08,"reason":"More trees and relief."}',
    )
    assert proposed == PlanetSpec(
        seed=123, radius=4, subdivisions=4, tree_count=100, relief=0.08,
    )
    assert reason == "More trees and relief."


@pytest.mark.parametrize("patch", [
    {"tree_count": True}, {"tree_count": 301}, {"relief": -1},
    {"relief": float("nan")}, {"seed": 5}, {"code": "print(1)"}, {"reason": ""},
])
def test_reject_invalid_edit(patch):
    value = {"tree_count": 100, "relief": 0.08, "reason": "test"} | patch
    with pytest.raises(ValueError):
        validate_edit(PlanetSpec(), json.dumps(value))


def test_reject_infeasible_edit():
    with pytest.raises(ValueError, match="Cannot place"):
        validate_edit(
            PlanetSpec(tree_count=1, min_chord=0.8),
            '{"tree_count":300,"relief":0.08,"reason":"test"}',
        )
