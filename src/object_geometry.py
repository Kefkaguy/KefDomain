"""Model-independent fusion of text-prompted instance masks and aligned XYZ maps."""

import re

import numpy as np

MAX_CONCEPTS = 12
MAX_INSTANCES = 48


def validate_inventory(value):
    if not isinstance(value, dict) or set(value) != {"concepts"}:
        raise ValueError("Expected a concepts object")
    rows = value["concepts"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CONCEPTS:
        raise ValueError("Expected 1 to 12 object concepts")
    result, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"label", "shape"}:
            raise ValueError("Each concept requires label and shape")
        label, shape = row["label"], row["shape"]
        if (not isinstance(label, str) or not isinstance(shape, str)
                or not 1 <= len(label.strip()) <= 80 or not 1 <= len(shape.strip()) <= 180):
            raise ValueError("Invalid concept label or shape")
        label, shape = label.strip(), shape.strip()
        if label.casefold() not in seen:
            result.append({"label": label, "shape": shape})
            seen.add(label.casefold())
    return result


def bbox(mask):
    y, x = np.where(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def numbers(values):
    return np.round(values, 5).tolist()


def fuse_instances(maps, detections):
    """Return JSON-safe visible geometry and aligned masks, not hidden object geometry."""
    valid = np.asarray(maps["valid"], dtype=bool)
    points = np.asarray(maps["points"])
    rgb = np.asarray(maps["rgb"])
    normals = np.asarray(maps["normal"])
    normal_valid = np.asarray(maps["normal_valid"], dtype=bool)
    if (points.shape != (*valid.shape, 3) or rgb.shape != points.shape
            or normals.shape != points.shape or normal_valid.shape != valid.shape):
        raise ValueError("MoGe arrays are not pixel-aligned")
    valid = valid & np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    if not valid.any():
        raise ValueError("No usable MoGe geometry")
    all_world = points[valid][:, [0, 2, 1]].astype(np.float64) * [1, 1, -1]
    low, high = np.percentile(all_world, [1, 99], axis=0)
    center = (low + high) / 2
    extent = float((high - low).max())
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Invalid shared scene scale")
    scale = 2 / extent
    rows, masks = [], []
    # Keep small independent instances; suppress almost identical masks only.
    for detection in sorted(detections, key=lambda d: -float(d["score"])):
        mask = np.asarray(detection["mask"], dtype=bool)
        score = float(detection["score"])
        if mask.shape != valid.shape or not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid instance mask or score")
        pixels = int(mask.sum())
        if pixels < 8:
            continue
        duplicate = None
        for i, previous in enumerate(masks):
            overlap = int((mask & previous).sum())
            if overlap / max(1, int((mask | previous).sum())) >= .85:
                duplicate = i
                break
        if duplicate is not None:
            label = detection["label"]
            if label != rows[duplicate]["label"] and label not in rows[duplicate]["aliases"]:
                rows[duplicate]["aliases"].append(label)
            continue
        if len(rows) >= MAX_INSTANCES:
            break
        intersection = mask & valid
        box = bbox(mask)
        w, h = box[2] - box[0], box[3] - box[1]
        row = {"id": f"obj_{len(rows) + 1:03d}", "label": detection["label"],
               "shape_hint": detection["shape"], "aliases": [], "score": round(score, 4),
               "bbox_xyxy_exclusive": box, "mask_pixels": pixels,
               "mask_fill_ratio": round(pixels / (w * h), 4),
               "valid_points": int(intersection.sum()),
               "valid_fraction": round(float(intersection.sum() / pixels), 4),
               "median_rgb": np.median(rgb[mask], axis=0).astype(int).tolist(),
               "visible_geometry": None}
        if intersection.sum() >= 3:
            world = points[intersection][:, [0, 2, 1]].astype(np.float64) * [1, 1, -1]
            world = (world - center) * scale
            lo, hi = np.percentile(world, [2, 98], axis=0)
            centroid = world.mean(axis=0)
            centered = world - centroid
            values, axes = np.linalg.eigh(centered.T @ centered / len(world))
            axes = axes[:, ::-1]
            values = values[::-1]
            projection = centered @ axes
            a, b = np.percentile(projection, [2, 98], axis=0)
            row["visible_geometry"] = {
                "centroid": numbers(centroid), "bounds_2_98": [numbers(lo), numbers(hi)],
                "axis_aligned_extent": numbers(hi - lo),
                "pca_axes_columns": numbers(axes), "pca_variance": numbers(values),
                "pca_extent_2_98": numbers(b - a),
                "depth_percentiles": numbers(np.percentile(points[intersection, 2], [5, 50, 95])),
                "mean_visible_normal": None,
            }
            use = intersection & normal_valid & np.isfinite(normals).all(axis=-1)
            if use.any():
                n = (normals[use][:, [0, 2, 1]] * [1, 1, -1]).mean(axis=0)
                length = np.linalg.norm(n)
                if length > 1e-8:
                    row["visible_geometry"]["mean_visible_normal"] = numbers(n / length)
        masks.append(mask)
        rows.append(row)
    # AABB gap is only a proximity hint, not contact or support certification.
    for row in rows:
        near = []
        g = row["visible_geometry"]
        if g:
            lo, hi = np.asarray(g["bounds_2_98"])
            for other in rows:
                if other is row or not other["visible_geometry"]:
                    continue
                a, b = np.asarray(other["visible_geometry"]["bounds_2_98"])
                gap = np.linalg.norm(np.maximum(0, np.maximum(lo - b, a - hi)))
                near.append({"id": other["id"], "aabb_gap": round(float(gap), 5)})
        row["nearby_candidates"] = sorted(near, key=lambda x: (x["aabb_gap"], x["id"]))[:3]
    # Flag only distinct high-score, nonoverlapping detections for a minimal finish gate.
    distinct = []
    for i, row in enumerate(rows):
        if row["score"] < .75:
            continue
        if all((masks[i] & masks[j]).sum() / min(masks[i].sum(), masks[j].sum()) < .2
               for j in distinct):
            distinct.append(i)
    graph = {"schema_version": 1, "image_size": [valid.shape[1], valid.shape[0]],
             "frame": "shared normalized Blender axes (CV x, CV z, -CV y)",
             "source_center_blender_axes": numbers(center), "scale": scale,
             "instances": rows, "distinct_high_score_ids": [rows[i]["id"] for i in distinct],
             "note": "Visible estimates only; PCA signs and near-equal axes are ambiguous. "
                     "Overlapping masks may be parts or duplicate concepts. Nearby AABB gaps "
                     "are not evidence of contact. No hidden geometry or metric scale guaranteed."}
    return graph, np.stack(masks) if masks else np.zeros((0, *valid.shape), dtype=bool)


def object_coverage(graph, scene):
    """Check distinct named editable mesh objects; names alone do not prove fidelity."""
    mesh_names = [name for name, row in scene["objects"].items()
                  if row["type"] == "MESH" and row["evaluated"]["triangles"] > 0
                  and not row.get("hidden", False)]
    matches = {}
    for row in graph["instances"]:
        key = row["id"]
        matches[key] = [name for name in mesh_names
                        if re.match(r"^" + re.escape(key) + r"(?:$|[_\.])", name)]
    distinct = graph["distinct_high_score_ids"]
    matched_distinct = sum(bool(matches[k]) for k in distinct)
    return {"matches": matches, "matched_instances": sum(bool(v) for v in matches.values()),
            "instance_count": len(matches), "distinct_high_score_count": len(distinct),
            "matched_distinct": matched_distinct,
            "minimum_structure_met": matched_distinct >= min(2, len(distinct))}
