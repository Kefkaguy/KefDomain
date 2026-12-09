import json

import pytest

from src.scene_plan import validate_scene

OBJECT = {
    "id": "body", "primitive": "box", "location": [0, 0, 1],
    "dimensions": [2, 1, 2], "rotation_deg": [0, 0, 0], "color": [0.2, 0.4, 0.6],
}


def plan(*objects):
    return json.dumps({"objects": list(objects), "reason": "Build an editable scene."})


def test_normalizes_valid_plan():
    result = validate_scene(plan(OBJECT))
    assert result["objects"][0] == OBJECT
    assert type(result["objects"][0]["location"][0]) is float


@pytest.mark.parametrize("patch", [
    {"primitive": "script"}, {"id": "../bad"}, {"id": ""},
    {"location": [0, 0]}, {"location": [0, 0, float("inf")]},
    {"dimensions": [0, 1, 2]}, {"dimensions": [True, 1, 2]},
    {"dimensions": [21, 1, 2]}, {"rotation_deg": [0, 0, 361]},
    {"color": [1.1, 0, 0]}, {"code": "print(1)"},
])
def test_reject_invalid_object(patch):
    with pytest.raises(ValueError):
        validate_scene(plan(OBJECT | patch))


def test_reject_duplicate_id():
    with pytest.raises(ValueError):
        validate_scene(plan(OBJECT, OBJECT | {"id": "BODY"}))


def test_reject_empty_or_excessive_plan():
    with pytest.raises(ValueError):
        validate_scene(plan())
    with pytest.raises(ValueError):
        validate_scene(plan(*(OBJECT | {"id": f"item{i}"} for i in range(33))))


def test_reject_duplicate_json_key():
    raw = plan(OBJECT).replace('"id": "body"', '"id": "body", "id": "other"')
    with pytest.raises(ValueError):
        validate_scene(raw)


def test_reject_unexpected_root_field():
    with pytest.raises(ValueError):
        validate_scene(json.dumps({"objects": [OBJECT], "reason": "test", "code": "bad"}))
