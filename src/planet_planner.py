"""Validate a bounded, model-proposed planet edit without executing model code."""

import json
from dataclasses import asdict

from src.planet_spec import PlanetSpec, scatter_directions

EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "tree_count": {"type": "integer", "minimum": 0, "maximum": 300},
        "relief": {"type": "number", "minimum": 0.0, "maximum": 0.12},
        "reason": {"type": "string", "minLength": 1, "maxLength": 500},
    },
    "required": ["tree_count", "relief", "reason"],
    "additionalProperties": False,
}


def validate_edit(current: PlanetSpec, raw: str) -> tuple[PlanetSpec, str]:
    """Accept only two editable numeric fields and a short explanation."""
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {"tree_count", "relief", "reason"}:
        raise ValueError("Expected exactly tree_count, relief and reason.")
    reason = value["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 500:
        raise ValueError("Expected a nonempty reason of at most 500 characters.")
    proposed = PlanetSpec(**(asdict(current) | {
        "tree_count": value["tree_count"], "relief": value["relief"],
    }))
    scatter_directions(proposed)
    return proposed, reason.strip()
