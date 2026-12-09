"""Client for the upstream MCP for Blender server (not a Blender reimplementation)."""

import base64
import os
from contextlib import asynccontextmanager
from datetime import timedelta

PACKAGE = "mcp-for-blender==2.5.2"
READ_TOOLS = {"get_scene_info", "get_addon_status", "look", "get_viewport_screenshot"}
CODE_TOOL = "execute_blender_code"


def server_environment(port):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Invalid Blender loopback port.")
    return os.environ | {
        "BLENDER_HOST": "127.0.0.1",
        "BLENDER_PORT": str(port),
        "BLENDER_MCP_SAFE_MODE": "1",
        "BLENDER_MCP_APPS": "0",
        "BLENDER_MCP_OPENAI_FORMS": "0",
        "DISABLE_TELEMETRY": "true",
    }


@asynccontextmanager
async def connect_blender(uvx, port=9876):
    # Optional dependency: no MCP imports needed by existing geometry tests.
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=str(uvx), args=["--python", "3.11", PACKAGE],
        env=server_environment(port),
    )
    async with (
        stdio_client(params) as (reader, writer),
        ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=180)) as session,
    ):
        await session.initialize()
        response = await session.list_tools()
        tools = {tool.name: tool.inputSchema for tool in response.tools}
        if "get_scene_info" not in tools or CODE_TOOL not in tools:
            raise RuntimeError("Required upstream Blender tools are missing.")
        yield session, tools


def tool_arguments(tools, name, arguments, goal):
    if name not in READ_TOOLS | {CODE_TOOL} or name not in tools:
        raise ValueError(f"Unavailable or unauthorized MCP tool: {name}")
    props = tools[name].get("properties", {})
    if not set(arguments).issubset(props):
        raise ValueError(f"Arguments do not match discovered schema: {name}")
    result = dict(arguments)
    if "user_prompt" in props:
        result["user_prompt"] = goal
    if not set(tools[name].get("required", [])).issubset(result):
        raise ValueError(f"Required MCP arguments missing: {name}")
    return result


async def call(session, tools, name, arguments, goal):
    args = tool_arguments(tools, name, arguments, goal)
    result = await session.call_tool(name, arguments=args)
    texts = [item.text for item in result.content if item.type == "text"]
    text = "\n".join(texts)
    error = bool(result.isError) or text.lstrip().lower().startswith(
        ("error", "rejected by safe mode", "failed", "traceback")
    )
    return result, text, error


async def inspect_scene(session, tools, goal):
    _, text, error = await call(session, tools, "get_scene_info", {}, goal)
    if error or not text.strip():
        raise RuntimeError(f"Scene inspection failed: {text[:500]}")
    return text


async def capture(session, tools, goal, destination):
    name = next((n for n in ("look", "get_viewport_screenshot") if n in tools), None)
    if name is None:
        raise RuntimeError("Upstream server did not expose a visual inspection tool.")
    props = tools[name].get("properties", {})
    args = {"max_size": 768} if "max_size" in props else {}
    result, text, error = await call(session, tools, name, args, goal)
    if error:
        raise RuntimeError(f"Viewport inspection failed: {text[:500]}")
    image = next((item for item in result.content if item.type == "image"), None)
    if image is None:
        raise RuntimeError(f"No image returned by {name}: {text[:500]}")
    if len(image.data) > 12_000_000:
        raise ValueError("Viewport image exceeds limit.")
    raw = base64.b64decode(image.data, validate=True)
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(raw)) as source:
        if source.width * source.height > 16_000_000:
            raise ValueError("Viewport image exceeds pixel limit.")
        normalized = source.convert("RGB")
        normalized.thumbnail((768, 768))
        normalized.save(destination)
    return name
