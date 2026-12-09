import json

import pytest

from src.revision_policy import validate_review

VALID = {"preferred": "candidate", "reason": "Clearer silhouette.", "next_change": "Refine terrain."}


@pytest.mark.parametrize("preferred", ["previous", "candidate", "tie"])
def test_valid_comparison(preferred):
    assert validate_review(json.dumps(VALID | {"preferred": preferred}))["preferred"] == preferred


@pytest.mark.parametrize("patch", [
    {"preferred": "both"}, {"reason": ""}, {"next_change": None}, {"score": 10},
])
def test_invalid_comparison(patch):
    with pytest.raises(ValueError):
        validate_review(json.dumps(VALID | patch))
