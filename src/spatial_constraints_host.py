"""Metrics for bounded parameter search and experiment summaries, independent of Blender."""

from math import dist, isfinite
from pathlib import Path


def score(candidate, objectives, reference):
    rows = candidate["scene"]["objects"]
    total = 0.
    for spec in objectives:
        metric = spec["metric"]
        names = spec.get("objects", [])
        if metric == "triangles" and not names:
            value = candidate["scene"]["evaluated_triangles"]
        elif metric == "reference_pixels":
            if reference is None:
                raise ValueError("Reference image required for reference_pixels")
            from PIL import Image, ImageChops, ImageOps, ImageStat

            with Image.open(reference) as ref, Image.open(Path(candidate["directory"]) / "preview.png") as out:
                a, b = (ImageOps.pad(im.convert("RGB"), (128, 128)) for im in (ref, out))
                value = sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / (3 * 255)
        else:
            if not names or any(n not in rows or rows[n]["type"] != "MESH" for n in names):
                raise ValueError(f"{metric} requires known mesh objects")
            items = [rows[n]["evaluated"] for n in names]
            if metric in {"center_distance", "bounds_clearance"}:
                if len(items) != 2 or any(not item["bounds"] for item in items):
                    raise ValueError(f"{metric} requires two nonempty meshes")
                a, b = [item["bounds"] for item in items]
                if metric == "center_distance":
                    value = dist(*[[(x + y) / 2 for x, y in zip(*box)] for box in (a, b)])
                else:
                    value = dist((0, 0, 0), [max(0, lo1 - hi2, lo2 - hi1)
                                             for lo1, hi1, lo2, hi2 in zip(*a, *b)])
            elif metric == "extent_ratio":
                if len(items) != 1 or not items[0]["bounds"] or "axes" not in spec:
                    raise ValueError("extent_ratio requires one nonempty mesh and two axes")
                a, b = spec["axes"]
                low, high = items[0]["bounds"]
                if high[b] == low[b]:
                    raise ValueError("Extent ratio denominator is zero")
                value = (high[a] - low[a]) / (high[b] - low[b])
            elif metric in {"displacement", "edge_strain"}:
                values = [candidate["changes"].get(n, {}).get("evaluated", {}).get(f"max_{metric}")
                          for n in names]
                if any(val is None for val in values):
                    raise ValueError(f"{metric} requires measurable shape changes with stable topology")
                value = max(values)
            else:
                field = {"triangles": "triangles", "aspect": "max_triangle_aspect",
                         "irregularity": "mean_normal_change_rad"}[metric]
                values = [item[field] for item in items]
                value = sum(values) if metric == "triangles" else max(values)
        if metric in {"center_distance", "bounds_clearance", "extent_ratio"} and "target" not in spec:
            raise ValueError(f"{metric} needs a numeric target")
        penalty = (max(0., spec["target"] - value) if metric == "bounds_clearance"
                   else abs(value - spec["target"]) if "target" in spec else value)
        total += spec["weight"] * penalty
    if not isfinite(total):
        raise ValueError("Nonfinite objective")
    return total
