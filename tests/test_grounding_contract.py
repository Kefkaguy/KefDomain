import json

import pytest

from src.grounding_contract import summarize_grounding, valid_points, validate_interpretation


def test_points_reject_invalid_coordinates_and_image_index():
    answer = {"multi_modal": [{"type": "points", "coordinates": [
        {"x": 20, "y": 30, "mm_ix": 0},
        {"x": 384, "y": 30, "mm_ix": 0},
        {"x": float("nan"), "y": 30, "mm_ix": 0},
        {"x": True, "y": 30, "mm_ix": 0},
        {"x": 20, "y": 30, "mm_ix": 1},
    ]}]}
    assert valid_points(answer, 384, 384) == [{"x": 20, "y": 30}]


def test_grounding_coverage_is_not_semantic_accuracy():
    result = summarize_grounding([
        {"points": [{"object_id": "seat"}, {"object_id": None}]},
        {"points": []},
        {"points": [{"object_id": "seat"}]},
    ])
    assert result["targets"] == 3
    assert result["valid_points"] == 3
    assert result["grounded_points"] == 2
    assert result["targets_with_hits"] == 2
    assert result["unique_object_ids"] == ["seat"]
    assert result["semantic_accuracy_verified"] is False


def test_target_specific_grounding():
    tasks = [{"target": "surface", "points": [{"object_id": "seat"}]}]
    review = {
        "findings": [{"target": "surface", "object_id": "seat", "observation": "Visible."}],
        "summary": "One grounded target.",
    }
    assert validate_interpretation(json.dumps(review), tasks) == review
    review["findings"][0]["object_id"] = "leg"
    with pytest.raises(ValueError, match="not grounded"):
        validate_interpretation(json.dumps(review), tasks)
    review["findings"][0]["object_id"] = "unresolved"
    assert validate_interpretation(json.dumps(review), tasks) == review
