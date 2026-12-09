import pytest

from src.proposal_retry import validated_proposal
from src.topology_edit import bevel_width_limit, validate_bevel


def test_retry_feedback_and_success():
    prompts, attempts = [], []

    def propose(feedback, attempt):
        prompts.append(feedback)
        return "bad" if attempt == 1 else "good"

    def validate(raw):
        if raw == "bad":
            raise ValueError("width too high")
        return raw

    result = validated_proposal(
        propose, validate, lambda *entry: attempts.append(entry),
    )
    assert result == "good"
    assert "width too high" in prompts[1]
    assert "bad" in prompts[1]
    assert attempts == [(1, "bad", "width too high"), (2, "good", None)]


def test_retry_exhaustion():
    attempts = []

    def validate(raw):
        raise ValueError("invalid")

    with pytest.raises(ValueError, match="invalid"):
        validated_proposal(
            lambda feedback, attempt: "bad", validate,
            lambda *entry: attempts.append(entry),
        )
    assert len(attempts) == 3


def test_exact_decimal_width_boundary():
    spec = {"id": "lid", "primitive": "box", "dimensions": [5, 4, 0.7]}
    assert bevel_width_limit(spec) == 0.14
    raw = (
        '{"operation":"bevel_edges","object_id":"lid","width":0.14,'
        '"segments":3,"reason":"Round edges."}'
    )
    assert validate_bevel(raw, spec)["width"] == 0.14
    with pytest.raises(ValueError, match="expected 0.001 through 0.14"):
        validate_bevel(raw.replace("0.14", "0.14001"), spec)
