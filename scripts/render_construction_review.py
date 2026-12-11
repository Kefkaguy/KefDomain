"""Render separate viewpoints from an accepted Blender checkpoint."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from spatial_worker import camera_settings, preview

from src.spatial_constraints import collect

VIEWS = {"front": (3, -4, 2.8), "rear": (-3, 4, 2.8),
         "side": (4, 3, 2), "top": (.05, -.05, 5)}


def main():
    output = Path(sys.argv[sys.argv.index("--") + 1]).resolve(strict=True)
    measurements, _ = collect()
    for label, direction in VIEWS.items():
        preview(camera_settings(measurements, direction), output / f"{label}.png")


if __name__ == "__main__":
    main()
