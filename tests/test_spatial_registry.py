import json

import pytest

from src.proposal_retry import validated_proposal
from src.spatial_constraints_host import score
from src.spatial_registry import catalog, decision, prompt_catalog


def decision_text(op="create", **params):
    return json.dumps({"action": "execute", "reason": "fixture", "revision": 2,
                       "operations": [{"op": op, "params": params}]})


def test_registry_and_composition():
    assert all(op["limits"] and op["parameters"] for op in catalog().values())
    value = json.loads(decision_text(id="Panel", kind="plane"))
    value["operations"].append({"op": "deform", "params": {
        "target": "Panel", "mode": "directional", "amount": .2}})
    assert decision(json.dumps(value), 2) == value


@pytest.mark.parametrize("raw", [decision_text("python", code="print('no')"),
                                 decision_text(id="Box", kind="box", scale=[0, 1, 1]),
                                 decision_text(id="Box", kind="box", unused=True),
                                 decision_text(id="Box", kind="box", location=[1, 2, float("nan")]),
                                 '{"action":"finish","action":"execute"}', "{"])
def test_invalid_operations_are_rejected(raw):
    with pytest.raises(ValueError):
        decision(raw, 2)


def test_stale_revision_and_retry_model_selects_operation():
    raw = decision_text(id="Generated", kind="icosphere")
    with pytest.raises(ValueError, match="Stale revision"):
        decision(raw, 3)
    prompts = []
    recorded = []

    def model(feedback, attempt):
        prompts.append(feedback)
        if attempt == 1:
            raise ValueError("Model endpoint disconnected")
        return raw

    result = validated_proposal(model, lambda data: decision(data, 2),
                                lambda *row: recorded.append(row))
    assert "disconnected" in prompts[1]
    assert len(recorded) == 2
    assert result["operations"][0]["params"]["kind"] == "icosphere"


def test_bounds_objective_has_target_and_weight():
    rows = {key: {"type": "MESH", "evaluated": {"bounds": bounds}}
            for key, bounds in (("a", [[0, 0, 0], [1, 1, 1]]), ("b", [[2, 0, 0], [3, 1, 1]]))}
    candidate = {"scene": {"objects": rows}}
    obj = {"metric": "bounds_clearance", "weight": 2, "target": 1.5, "objects": ["a", "b"]}
    assert score(candidate, [obj], None) == pytest.approx(1.0)


def test_prompt_catalog_exposes_actual_ranges_and_primitive_behavior():
    prompt = prompt_catalog()
    assert "segments?:integer[8,64]" in prompt
    assert "segments?:integer[1,4]" in prompt
    assert "cuts?:integer[1,3]" in prompt
    assert "omit segments for box, plane and icosphere" in prompt
    assert "fixed subdivisions=2" in prompt
    assert "directional|normal|noise|smooth|taper|twist|bend" in prompt
    assert "not radial noise" in prompt


def test_invalid_segments_retry_exposes_allowed_range():
    invalid = decision_text(id="Generated", kind="icosphere", segments=3)
    corrected = decision_text(id="Generated", kind="icosphere")
    prompts = []
    recorded = []

    def model(feedback, attempt):
        prompts.append(feedback)
        return invalid if attempt == 1 else corrected

    result = validated_proposal(model, lambda data: decision(data, 2),
                                lambda *row: recorded.append(row))
    assert "operations[0].segments" in prompts[1]
    assert "[8, 64]" in prompts[1]
    assert "(got 3)" in prompts[1]
    assert result["operations"][0]["params"] == {"id": "Generated", "kind": "icosphere"}
    assert len(recorded) == 2
