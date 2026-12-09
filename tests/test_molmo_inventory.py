"""CPU-only tests for semantic output parsing, no model downloads."""

import json

import pytest

from src.molmo_inventory import decode_inventory

PAYLOAD = {"concepts": [{"label": "chair", "shape": "four legs and flat seat"},
                        {"label": "table", "shape": "rectangular top"}]}


@pytest.mark.parametrize("answer", [
    json.dumps(PAYLOAD),
    {"text": json.dumps(PAYLOAD), "multi_modal": []},
    {"text": "```json\n" + json.dumps(PAYLOAD) + "\n```"},
])
def test_inventory_decodes_molmo_text(answer):
    assert decode_inventory(answer) == PAYLOAD["concepts"]


@pytest.mark.parametrize("answer", [
    {"multi_modal": []},
    {"text": "<points>chair</points>"},
    '{"concepts":[]}',
    '{"concepts":[{"label":"chair"}]}',
    '{"concepts":[{"label":"chair","shape":"seat","shape":"unknown"}]}',
    "Some prose " + json.dumps(PAYLOAD),
])
def test_invalid_inventory_is_not_invented(answer):
    with pytest.raises(ValueError):
        decode_inventory(answer)
