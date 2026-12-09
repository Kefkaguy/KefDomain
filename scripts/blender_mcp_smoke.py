"""Verify real MCP discovery, Blender inspection and image capture without modifying a scene."""

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.blender_bridge import capture, connect_blender, inspect_scene
from src.live_geometry import frame, measure


async def run(args):
    exe = shutil.which(args.uvx)
    if exe is None:
        raise RuntimeError("uvx not found; provide its absolute path with --uvx.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    async with connect_blender(exe, args.port) as (session, tools):
        (output / "tools.json").write_text(json.dumps(tools, indent=2), encoding="utf-8")
        print("Discovered tools:", ", ".join(sorted(tools)), flush=True)
        scene = await inspect_scene(session, tools, "Inspect the current test scene.")
        (output / "scene.txt").write_text(scene, encoding="utf-8")
        print(scene, flush=True)
        if args.measure:
            data = await measure(session, tools, "Measure the current test scene.")
            (output / "geometry.json").write_text(
                json.dumps(data, indent=2), encoding="utf-8",
            )
            print(f"Measured {data['mesh_objects']} meshes, {data['triangles']} triangles.")
        if args.frame:
            await frame(session, tools, "Frame the current test scene for inspection.")
        name = await capture(session, tools, "Inspect the current test scene.", output / "view.png")
        print(f"Visual observation returned by {name}: {output / 'view.png'}", flush=True)
    print("MCP inspection smoke test passed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uvx", default="uvx")
    parser.add_argument("--port", type=int, default=9876)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--frame", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
