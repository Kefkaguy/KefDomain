import json

import pytest

from src.topology_edit import validate_bevel, verify_bevel

BOX = {"id": "seat", "primitive": "box", "dimensions": [6.0, 2.0, 0.3]}
OP = {
    "operation": "bevel_edges", "object_id": "seat", "width": 0.04,
    "segments": 3, "reason": "Soften the sharp edges.",
}


def test_valid_bevel():
    assert validate_bevel(json.dumps(OP), BOX) == OP


@pytest.mark.parametrize("change", [
    {"object_id": "other"}, {"operation": "delete"}, {"width": 0},
    {"width": 0.061}, {"width": True}, {"width": float("nan")},
    {"segments": 0}, {"segments": 7}, {"segments": 2.5}, {"segments": True},
    {"reason": ""}, {"code": "invalid"},
])
def test_reject_invalid_bevel(change):
    with pytest.raises(ValueError):
        validate_bevel(json.dumps(OP | change), BOX)


def test_reject_nonbox():
    with pytest.raises(ValueError):
        validate_bevel(json.dumps(OP), BOX | {"primitive": "sphere"})


def fixture():
    seat = {
        "id": "seat", "primitive": "box", "local_dimensions": BOX["dimensions"],
        "world_aabb_min": [-3, -1, -0.15], "world_aabb_max": [3, 1, 0.15],
        "world_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "triangles": 12,
    }
    leg = seat | {"id": "leg"}
    plan = {"objects": [], "reason": "Test report contract."}
    before = {"objects": [seat, leg]}
    after = {
        "passed": True, "completed": True, "execution": "edit_saved_scene",
        "object_count": 2, "plan": plan, "objects": [seat | {"triangles": 100}, leg],
        "topology_operation": OP,
        "topology_verification": {
            "before_vertices": 8, "after_vertices": 56, "after_faces": 54,
            "before_volume": 3.6, "after_volume": 3.5,
            "protected_mesh_fingerprints_unchanged": True,
        },
    }
    return before, after, plan


def test_verified_topology_change():
    before, after, plan = fixture()
    result = verify_bevel(before, after, plan, BOX, OP)
    assert result["topology_postconditions_passed"]
    assert result["triangles_after"] > result["triangles_before"]


@pytest.mark.parametrize("change", [
    {"after_volume": 3.7}, {"after_vertices": 8},
    {"protected_mesh_fingerprints_unchanged": False},
])
def test_reject_invalid_topology_result(change):
    before, after, plan = fixture()
    after["topology_verification"].update(change)
    with pytest.raises(ValueError, match="topology postconditions"):
        verify_bevel(before, after, plan, BOX, OP)
