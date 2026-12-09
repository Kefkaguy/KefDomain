import json

import pytest

from src.tool_routing import available_tools, routing_schema, validate_route

BOX = {"id": "panel", "primitive": "box"}
FACTS = {"triangles": 12}
ROUTE = {"object_id": "panel", "tool": "bevel", "reason": "Round the edges."}


def test_route_bevel():
    assert validate_route(json.dumps(ROUTE), BOX, FACTS) == ROUTE


def test_route_unsupported():
    route = ROUTE | {"tool": "unsupported"}
    assert validate_route(json.dumps(route), BOX, FACTS) == route


@pytest.mark.parametrize("change", [
    {"object_id": "another"}, {"tool": "python"}, {"reason": ""},
    {"extra": "not allowed"},
])
def test_reject_invalid_routes(change):
    with pytest.raises(ValueError):
        validate_route(json.dumps(ROUTE | change), BOX, FACTS)


def test_reject_tool_not_available():
    with pytest.raises(ValueError):
        validate_route(json.dumps(ROUTE), BOX, {"triangles": 188})


def test_reject_wrong_experimental_tool():
    with pytest.raises(ValueError, match="independent"):
        validate_route(json.dumps(ROUTE), BOX, FACTS, expected="primitive")


def test_dynamic_allowlist():
    assert available_tools(BOX, FACTS) == ["primitive", "bevel", "unsupported"]
    assert routing_schema(BOX | {"primitive": "sphere"}, FACTS)["properties"]["tool"][
        "enum"
    ] == ["primitive", "unsupported"]
