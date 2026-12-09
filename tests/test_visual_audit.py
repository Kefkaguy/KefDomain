import pytest

from src.visual_audit import counterbalanced_result, parse_preference


@pytest.mark.parametrize(("a", "b", "expected"), [
    ("right", "left", "candidate"),
    ("left", "right", "previous"),
    ("left", "left", "inconclusive"),
    ("right", "right", "inconclusive"),
    ("tie", "tie", "tie"),
    ("tie", "left", "inconclusive"),
    ("right", "tie", "inconclusive"),
])
def test_counterbalance(a, b, expected):
    result = counterbalanced_result(a, b)
    assert result["consensus"] == expected
    assert result["consistent"] == (expected != "inconclusive")
    assert result["same_side_twice"] == (a == b and a != "tie")


@pytest.mark.parametrize("raw", [
    '{"preferred":"new","reason":"x"}',
    '{"preferred":"left","reason":""}',
    '{"preferred":"left","preferred":"right","reason":"x"}',
    '{"preferred":"left","reason":"x","score":1}',
])
def test_invalid_review(raw):
    with pytest.raises(ValueError):
        parse_preference(raw)


def test_valid_review():
    assert parse_preference('{"preferred":"tie","reason":"Equal quality."}')["preferred"] == "tie"
