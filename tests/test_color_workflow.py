import json

import pytest

from src.color_workflow import validate_color_plan, verify_color_proposal, verify_color_result

STEP = {"object_id": "body", "target": "gray body", "goal": "Darken to charcoal."}


def test_plan_expected_ids():
    raw = json.dumps({"steps": [STEP], "reason": "Improve contrast."})
    assert validate_color_plan(raw, ["body", "lid"], ["body"])["steps"] == [STEP]
    with pytest.raises(ValueError, match="expected target"):
        validate_color_plan(raw, ["body", "lid"], ["lid"])


def test_repeated_targets_rejected():
    with pytest.raises(ValueError, match="repeated"):
        validate_color_plan(json.dumps({"steps": [STEP, STEP], "reason": "Edit."}), ["body"])


def test_color_only_guard():
    old = {"id": "body", "dimensions": [1, 2, 3], "color": [0.3, 0.3, 0.3]}
    new = old | {"color": [0.1, 0.1, 0.1]}
    verify_color_proposal(old, new)
    with pytest.raises(ValueError, match="other attributes"):
        verify_color_proposal(old, new | {"dimensions": [1, 2, 4]})


def test_color_result():
    plan = {"objects": [{"id": "body", "color": [0.1, 0.1, 0.1]}]}
    result = {
        "transition": {"before_mesh_fingerprints": {"body": "same"}},
        "objects": [{"id": "body", "mesh_fingerprint": "same", "base_color": [0.1, 0.1, 0.1]}],
    }
    assert verify_color_result(result, plan)["all_mesh_fingerprints_unchanged"]
    result["objects"][0]["base_color"] = [0.2, 0.2, 0.2]
    with pytest.raises(ValueError, match="shader color"):
        verify_color_result(result, plan)
    result["objects"][0]["mesh_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="geometry"):
        verify_color_result(result, plan)
