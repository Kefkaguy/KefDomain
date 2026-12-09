"""CPU-only Molmo point grounding tests."""
from src.molmo_inventory import decoded_points


def test_points_are_unique_valid_pixels():
    answer = {"multi_modal": [{"type": "points", "coordinates": [
        {"mm_ix": 0, "x": 10.2, "y": 20.9},
        {"mm_ix": 0, "x": 10.8, "y": 20.1},
        {"mm_ix": 0, "x": 30, "y": 40},
        {"mm_ix": 1, "x": 5, "y": 5},
        {"mm_ix": 0, "x": float("nan"), "y": 5},
        {"mm_ix": 0, "x": 100, "y": 5},
    ]}]}
    assert decoded_points(answer, 100, 100) == [[10, 20], [30, 40]]
    assert decoded_points(answer, 100, 100, limit=1) == [[10, 20]]


def test_missing_points_are_not_invented():
    assert decoded_points({"text": "tree"}, 100, 100) == []
    assert decoded_points("tree", 100, 100) == []
