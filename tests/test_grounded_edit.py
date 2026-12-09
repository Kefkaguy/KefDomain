import json

import pytest

from src.grounded_edit import (
    apply_grounded_edit,
    authorize_target,
    verify_candidate,
    verify_resize,
)

SEAT = {
    "id": "seat", "primitive": "box", "location": [0.0, 0.0, 1.0],
    "dimensions": [6.0, 2.0, 0.3], "rotation_deg": [0.0, 0.0, 0.0],
    "color": [0.5, 0.3, 0.1],
}
LEG = SEAT | {"id": "leg"}
PLAN = {"objects": [SEAT, LEG], "reason": "Fixture."}
TASKS = [
    {"target": "seat surface", "points": [{"object_id": "seat"}]},
    {"target": "support", "points": []},
]
REVIEW = {
    "findings": [
        {"target": "seat surface", "object_id": "seat", "observation": "Hit."},
        {"target": "support", "object_id": "unresolved", "observation": "No point."},
    ],
    "summary": "One resolved target.",
}


def patch(obj):
    return json.dumps({"object": obj, "reason": "Resize."})


def test_authorize_and_apply_single_target():
    obj = authorize_target(PLAN, TASKS, REVIEW, "seat surface")
    assert obj == SEAT
    target, diff = apply_grounded_edit(PLAN, obj, patch(SEAT | {"dimensions": [7.2, 2, 0.3]}))
    assert diff["modified"] == ["seat"]
    assert diff["unchanged"] == ["leg"]
    assert target["objects"][1] == LEG
    assert PLAN["objects"][0] == SEAT


def test_block_unresolved_target():
    with pytest.raises(ValueError, match="unresolved"):
        authorize_target(PLAN, TASKS, REVIEW, "support")


def test_block_ambiguous_hits():
    tasks = [{"target": "seat surface", "points": [
        {"object_id": "seat"}, {"object_id": "leg"},
    ]}, TASKS[1]]
    with pytest.raises(ValueError, match="ambiguous"):
        authorize_target(PLAN, tasks, REVIEW, "seat surface")


def test_block_missing_target():
    with pytest.raises(ValueError, match="missing"):
        authorize_target(PLAN, TASKS, REVIEW, "unknown")


@pytest.mark.parametrize("obj", [
    LEG | {"dimensions": [7.2, 2, 0.3]},
    SEAT | {"id": "new"},
    SEAT | {"primitive": "sphere"},
    SEAT | {"code": "invalid"},
    SEAT,
])
def test_reject_invalid_scoped_edit(obj):
    with pytest.raises(ValueError):
        apply_grounded_edit(PLAN, SEAT, patch(obj))


def test_resize_oracle():
    proposed = SEAT | {"dimensions": [7.2, 2, 0.3]}
    assert verify_resize(SEAT, proposed, "x", 1.2) == [6 * 1.2, 2, 0.3]
    with pytest.raises(ValueError):
        verify_resize(SEAT, proposed | {"location": [0, 0, 2]}, "x", 1.2)
    with pytest.raises(ValueError):
        verify_resize(SEAT, proposed, "y", 1.2)


def record(spec):
    return {
        "id": spec["id"], "primitive": spec["primitive"],
        "local_dimensions": spec["dimensions"], "world_aabb_min": [0, 0, 0],
        "world_aabb_max": spec["dimensions"], "world_matrix": [
            [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1],
        ],
        "triangles": 12,
    }


def test_candidate_measurements():
    obj = SEAT | {"dimensions": [7.2, 2, 0.3]}
    approved = {"objects": [obj, LEG], "reason": "Resize."}
    before = {"objects": [record(SEAT), record(LEG)]}
    after = {
        "passed": True, "completed": True, "execution": "edit_saved_scene",
        "object_count": 2, "plan": approved, "objects": [record(obj), record(LEG)],
    }
    result = verify_candidate(before, after, approved, "seat", [7.2, 2, 0.3])
    assert result["resize_postcondition_passed"]
    assert result["protected_object_ids"] == ["leg"]
    after["objects"][1]["world_aabb_min"] = [0, 0, 1]
    with pytest.raises(ValueError, match="protected"):
        verify_candidate(before, after, approved, "seat", [7.2, 2, 0.3])


def test_candidate_wrong_dimensions():
    approved = PLAN
    before = {"objects": [record(SEAT), record(LEG)]}
    after = {
        "passed": True, "completed": True, "execution": "edit_saved_scene",
        "object_count": 2, "plan": approved, "objects": [record(SEAT), record(LEG)],
    }
    with pytest.raises(ValueError, match="resize postcondition"):
        verify_candidate(before, after, approved, "seat", [7.2, 2, 0.3])
