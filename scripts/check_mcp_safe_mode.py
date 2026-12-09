"""Check fixed Blender scripts against the pinned upstream safe-mode validator."""

import json
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.blender_bridge import PACKAGE
from src.live_geometry import FRAME_CODE, GEOMETRY_PAGE_CODE, MEASURE_CODE


def main():
    from blender_mcp.safe_mode import validate_code

    expected = PACKAGE.split("==", 1)[1]
    actual = version("mcp-for-blender")
    if actual != expected:
        raise RuntimeError(f"Expected MCP package {expected}, found {actual}.")
    requests = [["Example", "vertices", 0, 2], ["Example", "faces", 0, 1]]
    page_code = GEOMETRY_PAGE_CODE.replace(
        "KEFDOMAIN_REQUESTS", repr(json.dumps(requests)), 1,
    )
    for name, code in (
        ("mesh measurement", MEASURE_CODE),
        ("geometry page", page_code),
        ("viewport framing", FRAME_CODE),
    ):
        validate_code(code)
        print(f"Safe-mode validation passed: {name}", flush=True)
    print(f"All fixed inspection scripts passed MCP {actual} static validation.")


if __name__ == "__main__":
    main()
