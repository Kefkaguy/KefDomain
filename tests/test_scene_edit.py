import json

import pytest

from src.scene_edit import apply_scene_edit

BODY = {
    "id": "body", "primitive": "box", "location": [0, 0, 1],
    "dimensions": [2, 1, 2], "rotation_deg": [0, 0, 0], "color": [0.2, 0.4, 0.6],
}
LEG = BODY | {"id": "leg"}
SOURCE = {"objects": [BODY, LEG], "reason": "Initial scene."}


def edit(upsert=(), remove=()):
    return json.dumps({"upsert": list(upsert), "remove": list(remove), "reason": "Edit."})


def test_modify_and_add_without_mutating_source():
    target, diff = apply_scene_edit(SOURCE, edit([BODY | {"location": [0, 0, 2]},
                                                 BODY | {"id": "support"}]))
    assert diff == {
        "added": ["support"], "removed": [], "modified": ["body"], "unchanged": ["leg"],
    }
    assert target["objects"][0]["location"] == [0, 0, 2]
    assert SOURCE["objects"][0]["location"] == [0, 0, 1]


def test_remove():
    target, diff = apply_scene_edit(SOURCE, edit(remove=["leg"]))
    assert len(target["objects"]) == 1
    assert diff["removed"] == ["leg"]


@pytest.mark.parametrize("raw", [
    edit(), edit([BODY]), edit(remove=["missing"]), edit(remove=["body", "body"]),
    edit([BODY], ["body"]), edit(remove=["body", "leg"]),
    edit([BODY | {"id": "BODY"}]), edit([BODY | {"dimensions": [0, 1, 2]}]),
    edit([BODY | {"code": "bad"}]),
])
def test_reject_invalid_edit(raw):
    with pytest.raises(ValueError):
        apply_scene_edit(SOURCE, raw)
