"""Strict contract for model-directed forest planet revisions."""

import json
from dataclasses import asdict

from src.planet_spec import ART_CHOICES, PlanetSpec, scatter_directions

FIELDS = ("tree_count", "relief", *ART_CHOICES)
ART_SCHEMA = {
    "type": "object",
    "properties": {
        "tree_count": {"type": "integer", "minimum": 20, "maximum": 150},
        "relief": {"type": "number", "minimum": 0.0, "maximum": 0.12},
        **{key: {"type": "string", "enum": list(values)} for key, values in ART_CHOICES.items()},
        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": [*FIELDS, "reason"],
    "additionalProperties": False,
}


REFERENCE_ART_SCHEMA = {
    **ART_SCHEMA,
    "properties": {
        **ART_SCHEMA["properties"],
        "ocean_coverage": {"type": "number", "minimum": 0, "maximum": 0.70},
    },
    "required": [*ART_SCHEMA["required"], "ocean_coverage"],
}


def validate_art_plan(
    current: PlanetSpec, raw: str, *, require_change: bool = True, reference: bool = False,
) -> tuple[PlanetSpec, str]:
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate field: {key}")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=unique_keys)
    required = set(REFERENCE_ART_SCHEMA["required"] if reference else ART_SCHEMA["required"])
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Unexpected artistic plan fields.")
    reason = value.pop("reason")
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
        raise ValueError("A concise nonempty artistic rationale is required.")
    proposed = PlanetSpec(**(asdict(current) | value))
    if not 20 <= proposed.tree_count <= 150:
        raise ValueError("Artistic revision tree count must be 20 to 150.")
    if require_change and proposed == current:
        raise ValueError("No change proposed for the revision experiment.")
    scatter_directions(proposed)
    return proposed, reason.strip()
