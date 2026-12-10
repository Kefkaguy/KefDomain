"""Fit a shared orthogonal frame to image evidence and build closed part meshes."""

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class SolidFrame:
    axes: np.ndarray
    low: np.ndarray
    high: np.ndarray
    points: np.ndarray
    rgb: np.ndarray
    axis_labels: np.ndarray
    alignment: float


def fit_frame(evidence, normals):
    valid = evidence.valid & np.isfinite(normals).all(axis=2)
    p = evidence.points[valid].astype(float)
    n = normals[valid].astype(float)
    length = np.linalg.norm(n, axis=1)
    use = length > .5
    if use.sum() < 50:
        raise ValueError("Not enough reliable normals to fit an orthogonal frame")
    p, n = p[use], n[use] / length[use, None]
    colors = evidence.rgb[valid][use]
    sample = n[np.linspace(0, len(n) - 1, min(len(n), 9000), dtype=int)]
    candidates = sample[np.linspace(0, len(sample) - 1, min(len(sample), 128), dtype=int)]
    best, error = None, float("inf")
    rng = np.random.default_rng(0)
    for i, j in rng.integers(0, len(candidates), size=(160, 2)):
        a, b = candidates[i], candidates[j]
        b = b - (b @ a) * a
        if np.linalg.norm(b) < .8:
            continue
        b /= np.linalg.norm(b)
        axes = np.column_stack((a, b, np.cross(a, b)))
        residual = np.mean(1 - np.max((sample @ axes) ** 2, axis=1))
        if residual < error:
            best, error = axes, residual
    if best is None:
        raise ValueError("Unable to find distinct perpendicular surface directions")
    for _ in range(5):
        alignment = sample @ best
        cluster = np.abs(alignment).argmax(axis=1)
        means = []
        for axis in range(3):
            m = (cluster == axis) & (np.abs(alignment[:, axis]) > .87)
            means.append((sample[m] * np.sign(alignment[m, axis])[:, None]).mean(axis=0)
                         if m.any() else best[:, axis])
        u, _, v = np.linalg.svd(np.column_stack(means))
        best = u @ v
    support = np.abs(sample @ best).max(axis=1)
    if np.mean(support > .94) < .64:
        raise ValueError("Surface normals do not support orthogonal solids")
    up = int(np.argmax(abs(best[1, :])))
    right = max((i for i in range(3) if i != up), key=lambda i: abs(best[0, i]))
    z = best[:, up] * (-1 if best[1, up] > 0 else 1)
    x = best[:, right] * (1 if best[0, right] > 0 else -1)
    axes = np.column_stack((x, np.cross(z, x), z))
    local = p @ axes
    low, high = np.percentile(local, [.15, 99.85], axis=0)
    if min(high - low) <= 0:
        raise ValueError("Observed geometry has no extent along a fitted axis")
    label = np.abs(n @ axes).argmax(axis=1)
    return SolidFrame(axes, low, high, (local - low) / (high - low) * 100,
                      colors, label, float(np.mean(support > .94)))


def inspection_image(frame, evidence, path):
    """The image and three measurements share an explicit 0–100 coordinate grid."""
    tile, margin = 400, 36
    output = Image.new("RGB", (tile * 2, tile * 2), (24, 27, 31))
    draw = ImageDraw.Draw(output)
    image = Image.fromarray(evidence.rgb)
    image.thumbnail((tile - 2 * margin, tile - 2 * margin))
    output.paste(image, ((tile - image.width) // 2, (tile - image.height) // 2))
    draw.text((margin, 15), "Reference image", fill="white")
    size = tile - 2 * margin
    for index, (horizontal, vertical, normal) in enumerate(((0, 1, 2), (0, 2, 1), (1, 2, 0)), 1):
        left = (index % 2) * tile + margin
        top = (index // 2) * tile + margin
        names = "XYZ"
        draw.text((left, top - 22), f"{names[horizontal]} horizontal, {names[vertical]} vertical", fill="white")
        for tick in range(0, 101, 10):
            offset = tick * size / 100
            draw.line((left + offset, top, left + offset, top + size), fill=(59, 62, 68))
            draw.line((left, top + offset, left + size, top + offset), fill=(59, 62, 68))
            draw.text((left + offset - 5, top + size + 6), str(tick), fill="lightgray")
            draw.text((left - 25, top + size - offset - 5), str(tick), fill="lightgray")
        selection = np.argsort(frame.points[:, normal], kind="stable")
        for point, color in zip(frame.points[selection], frame.rgb[selection], strict=True):
            x, y = point[[horizontal, vertical]]
            if 0 <= x <= 100 and 0 <= y <= 100:
                a, b = int(left + x * size / 100), int(top + (100 - y) * size / 100)
                draw.point((a, b), fill=tuple(int(n) for n in color))
    output.save(path)


def face_peaks(frame):
    """Report well supported plane coordinates with in-plane bounds."""
    rows = []
    for axis, name in enumerate("XYZ"):
        points = frame.points[frame.axis_labels == axis]
        other = [i for i in range(3) if i != axis]
        hist, edges = np.histogram(points[:, axis], bins=50, range=(0, 100))
        order = np.argsort(-hist)
        reported = []
        for i in order:
            value = (edges[i] + edges[i + 1]) / 2
            use = points[np.abs(points[:, axis] - value) <= 2.5]
            if len(use) < max(80, .03 * len(points)) or any(abs(value - x) < 5 for x in reported):
                continue
            reported.append(value)
            rows.append({"axis": name, "at": round(float(np.median(use[:, axis])), 1),
                         "other_axes": ["XYZ"[k] for k in other],
                         "span": np.percentile(use[:, other], [3, 97], axis=0).round(1).T.tolist()})
            if len(reported) == 8:
                break
    return rows


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != {"parts"} or not isinstance(plan["parts"], list):
        raise ValueError("Expected a parts list from the reconstruction model")
    if not 1 <= len(plan["parts"]) <= 48:
        raise ValueError("Model returned an unsupported number of closed parts")
    seen = set()
    for row in plan["parts"]:
        if not isinstance(row, dict) or set(row) != {"id", "low", "high", "inferred"}:
            raise ValueError("Solid parts need ID, bounds, and inference status")
        key = row["id"]
        if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key) or key in seen:
            raise ValueError("Solid parts need unique lowercase identifiers")
        seen.add(key)
        if (type(row["inferred"]) is not bool or any(not isinstance(row[k], list) or len(row[k]) != 3
                or any(type(x) not in (int, float) or not -15 <= x <= 115 for x in row[k])
                for k in ("low", "high"))):
            raise ValueError(f"Invalid bounds or inference status for {key}")
        if any(b - a < .3 for a, b in zip(row["low"], row["high"], strict=True)):
            raise ValueError(f"Solid part {key} has a collapsed dimension")
    return plan


def refine_bounds(frame, evidence, plan):
    """Refine the model's coordinates against silhouette and visible depth, preserving shared planes."""
    parts = validate_plan(plan)["parts"]
    bounds = np.asarray([[r["low"], r["high"]] for r in parts], dtype=float)
    original = bounds.copy()
    height, width = evidence.valid.shape
    y, x = np.mgrid[2:height:5, 2:width:5]
    k = evidence.intrinsics
    rays = np.stack((((x + .5) / width - k[0, 2]) / k[0, 0],
                     ((y + .5) / height - k[1, 2]) / k[1, 1], np.ones_like(x)), axis=-1)
    axes = rays.reshape(-1, 3) @ frame.axes
    # Keep the slab intersection calculation defined even for parallel rays.
    ray = np.where(np.abs(axes) < 1e-10, np.where(axes < 0, -1e-10, 1e-10), axes)
    valid = evidence.valid[y, x].ravel()
    depth = evidence.points[y, x, 2].ravel()
    span = frame.high - frame.low
    scale = span.max()

    def cast(box):
        low, high = frame.low + box / 100 * span
        a, b = low / ray, high / ray
        near = np.minimum(a, b).max(axis=1)
        far = np.maximum(a, b).min(axis=1)
        return np.where((far >= near) & (near > 0), near, np.inf)

    def score(z, candidate):
        hit = np.isfinite(z)
        matched = valid & hit
        union = np.count_nonzero(valid | hit)
        overlap = np.count_nonzero(matched) / max(union, 1)
        error = np.minimum(.25, np.abs(z[matched] - depth[matched]) / scale)
        loss = 1 - overlap + 1.8 * (float(error.mean()) if len(error) else .25)
        loss += .008 * np.mean(np.abs(candidate - original))
        return float(loss), float(overlap)

    rendered = np.array([cast(box) for box in bounds])
    initial = score(rendered.min(axis=0), bounds)
    best = initial
    for step in (4., 2., 1., .5):
        for axis in range(3):
            for value in np.unique(original[:, :, axis]):
                group = original[:, :, axis] == value
                changed = group.any(axis=1)
                fixed = rendered[~changed].min(axis=0, initial=np.inf)
                for delta in (-2 * step, 2 * step, -step, step):
                    candidate = bounds.copy()
                    candidate[:, :, axis][group] += delta
                    sizes = candidate[:, 1, :] - candidate[:, 0, :]
                    if (np.any(np.abs(candidate - original) > 9) or np.any(sizes < .3)
                            or np.any(candidate < -15) or np.any(candidate > 115)):
                        continue
                    trial = np.array([cast(box) for box in candidate[changed]])
                    result = score(np.minimum(fixed, trial.min(axis=0)), candidate)
                    if result[0] + 1e-7 < best[0]:
                        bounds, best = candidate, result
                        rendered[changed] = trial
    fitted = {"parts": [{**row, "low": b[0].tolist(), "high": b[1].tolist()}
                        for row, b in zip(parts, bounds, strict=True)]}
    return fitted, {"initial_sampled_iou": initial[1], "refined_sampled_iou": best[1],
                    "initial_objective": initial[0], "refined_objective": best[0]}


def solids_spec(frame, evidence, plan):
    height, width = evidence.valid.shape
    span = frame.high - frame.low
    center = (frame.low + frame.high) / 2
    scale = span.max() / 2
    camera = {"origin": (-center / scale).tolist(), "intrinsics": evidence.intrinsics.tolist(),
              "rotation_cv": frame.axes.T.tolist(), "width": width, "height": height}
    objects = []
    for row in validate_plan(plan)["parts"]:
        lo, hi = np.asarray(row["low"]), np.asarray(row["high"])
        near = ((frame.points >= lo - 2) & (frame.points <= hi + 2)).all(axis=1)
        color = np.median(frame.rgb[near] if near.any() else frame.rgb, axis=0).astype(int).tolist()
        # Vertices use part-local coordinates with a stable editable origin.
        s = (hi - lo) / 100 * span / scale / 2
        corners = np.asarray([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                              [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
        faces = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        location = ((lo + hi) / 200 - .5) * span / scale
        objects.append({**row, "kind": "solid_part", "rgb": color, "location": location.tolist(),
                        "vertices": (corners * s).tolist(), "faces": faces})
    return {"schema_version": 1, "evidence": evidence.provenance, "camera": camera,
            "fit": {"scale_cv": float(scale), "axes_cv": frame.axes.tolist(), "center_cv": (frame.axes @ center).tolist(),
                    "aligned_normal_fraction": frame.alignment},
            "requested_ids": [row["id"] for row in objects], "skipped": {}, "objects": objects}


def contact_groups(objects):
    """Report connected groups of orthogonal solids using their part bounds."""
    bounds = np.asarray([[row["low"], row["high"]] for row in objects])
    low, high = bounds[:, 0, :], bounds[:, 1, :]
    overlap = np.minimum(high[:, None], high) - np.maximum(low[:, None], low)
    touch = (overlap.min(axis=2) >= -.25) & ((overlap > .25).sum(axis=2) >= 2)
    remaining = set(range(len(objects)))
    groups = []
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        group, frontier = [first], [first]
        while frontier:
            for other in np.flatnonzero(touch[frontier.pop()]):
                if other in remaining:
                    remaining.remove(other)
                    group.append(other)
                    frontier.append(other)
        groups.append([objects[i]["id"] for i in sorted(group)])
    return groups
