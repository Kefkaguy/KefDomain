import json

import pytest

from src.blender_bridge import server_environment, tool_arguments
from src.mcp_agent_policy import execution_approved, validate_action


def test_decision_contract():
    value = {"action": "execute", "code": "import bpy\nprint(bpy.data.objects)", "reason": "Inspect"}
    assert validate_action(json.dumps(value)) == value


@pytest.mark.parametrize("patch", [
    {"action": "shell"}, {"code": ""}, {"action": "finish"},
    {"reason": ""}, {"unexpected": 1},
])
def test_reject_invalid_decisions(patch):
    value = {"action": "execute", "code": "print(1)", "reason": "Inspect"} | patch
    with pytest.raises(ValueError):
        validate_action(json.dumps(value))


def test_review_default():
    assert not execution_approved("print(1)", confirm=lambda _: "y")
    assert execution_approved("print(1)", confirm=lambda _: "YES")


def test_loopback_and_privacy_environment(monkeypatch):
    monkeypatch.setenv("BLENDER_HOST", "example.com")
    env = server_environment(9876)
    assert env["BLENDER_HOST"] == "127.0.0.1"
    assert env["BLENDER_MCP_SAFE_MODE"] == "1"
    assert env["DISABLE_TELEMETRY"] == "true"


def test_discovered_tool_arguments():
    tools = {"get_scene_info": {"properties": {"user_prompt": {}}}}
    assert tool_arguments(tools, "get_scene_info", {}, "goal") == {"user_prompt": "goal"}
    with pytest.raises(ValueError):
        tool_arguments(tools, "download_asset", {}, "goal")
    with pytest.raises(ValueError):
        tool_arguments(tools, "get_scene_info", {"code": "x"}, "goal")
