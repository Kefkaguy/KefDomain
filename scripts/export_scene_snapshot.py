"""Export static editable triangle data from a KefDomain scene database."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.platform_exchange import (
    AXES,
    export_scene,
    write_glb,
    write_snapshot,
    write_unity_snapshot,
)
from src.scene_world import SceneWorld


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--axes", choices=AXES)
    parser.add_argument("--meters-per-unit", type=float)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Scene database does not exist")
    suffix = args.output.suffix.lower()
    axes = args.axes or {".glb": "gltf", ".kefscene": "unity"}.get(suffix, "canonical")
    writer = {".glb": write_glb, ".kefscene": write_unity_snapshot}.get(suffix, write_snapshot)
    with SceneWorld(args.database) as world:
        snapshot = export_scene(world, axes, meters_per_unit=args.meters_per_unit)
        writer(args.output, snapshot)


if __name__ == "__main__":
    main()
