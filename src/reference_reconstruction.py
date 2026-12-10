"""Fit an editable scene specification to saved, aligned reference evidence."""

import json
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.reference_volume import closed_patch, crown_volume, terrain_relief
from src.spatial_transaction import digest


@dataclass
class Evidence:
    points: np.ndarray
    valid: np.ndarray
    rgb: np.ndarray
    intrinsics: np.ndarray
    masks: dict
    provenance: dict


def load_evidence(run):
    paths = {"image": run / "moge/input.png", "maps": run / "moge/geometry.npz",
             "masks": run / "sam/object_masks.npz", "graph": run / "sam/scene_graph.json"}
    hashes = {key: digest(path) for key, path in paths.items()}
    graph = json.loads(paths["graph"].read_text(encoding="utf-8"))
    if (graph.get("schema_version") != 1 or graph.get("completed") is not True
            or any(graph.get(field) != hashes[key] for field, key in (
                ("image_sha256", "image"), ("moge_maps_sha256", "maps"),
                ("object_masks_sha256", "masks")))):
        raise ValueError("Saved SAM graph and MoGe evidence do not match")
    with np.load(paths["maps"], allow_pickle=False) as data:
        points, valid, rgb, k = (data[key] for key in ("points", "valid", "rgb", "intrinsics"))
    with np.load(paths["masks"], allow_pickle=False) as data:
        ids, masks = data["ids"].tolist(), data["masks"]
    with Image.open(paths["image"]) as image:
        width, height = image.size
        if not np.array_equal(rgb, np.asarray(image.convert("RGB"))):
            raise ValueError("Reference pixels do not match MoGe RGB")
    if (graph.get("image_size") != [width, height] or not 1 <= len(ids) <= 48
            or ids != [row["id"] for row in graph["instances"]] or len(set(ids)) != len(ids)
            or any(not isinstance(key, str) or not re.fullmatch(r"obj_[0-9]{3}", key) for key in ids)
            or masks.shape != (len(ids), height, width) or masks.dtype != bool
            or points.shape != (height, width, 3) or valid.shape != (height, width)
            or valid.dtype != bool or k.shape != (3, 3) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[[0, 1], [1, 0]], 0)
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("Invalid saved evidence dimensions, mask IDs, or camera intrinsics")
    valid &= np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    return Evidence(points, valid, rgb, k, dict(zip(ids, masks, strict=True)), hashes)


def fit_sphere(points):
    """Algebraic initialization followed by robust radial least squares in NumPy."""
    points = np.asarray(points, dtype=float)
    if len(points) < 64:
        raise ValueError("Sphere fit needs at least 64 valid base samples")
    points = points[np.linspace(0, len(points) - 1, min(len(points), 16000), dtype=int)]
    origin = np.median(points, axis=0)
    scale = np.median(np.linalg.norm(points - origin, axis=1))
    if scale <= 0:
        raise ValueError("Sphere samples have no spatial spread")
    p = (points - origin) / scale
    if np.linalg.svd(p - p.mean(axis=0), compute_uv=False)[-1] < .025 * np.sqrt(len(p)):
        raise ValueError("Sphere samples have too little depth variation")
    solution = np.linalg.lstsq(np.column_stack((2 * p, np.ones(len(p)))),
                               np.sum(p * p, axis=1), rcond=None)[0]
    center = solution[:3]
    radius = np.median(np.linalg.norm(p - center, axis=1))
    for _ in range(24):
        delta = center - p
        distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-10)
        error = distance - radius
        cutoff = max(.015, 2.5 * np.median(np.abs(error)))
        weight = np.sqrt(np.minimum(1, cutoff / np.maximum(np.abs(error), 1e-10)))
        jacobian = np.column_stack((delta / distance[:, None], -np.ones(len(p))))
        step = np.linalg.lstsq(jacobian * weight[:, None], -error * weight, rcond=None)[0]
        center = center + step[:3]
        radius += step[3]
        if np.linalg.norm(step) < 1e-7:
            break
    residual = np.abs(np.linalg.norm(p - center, axis=1) - radius)
    if radius <= 0 or radius > 8 or np.median(residual) > .12 * radius:
        raise ValueError("Base samples do not support a stable sphere fit")
    return center * scale + origin, float(radius * scale), {
        "samples": len(p), "median_radial_error_over_radius": float(np.median(residual) / radius),
        "p90_radial_error_over_radius": float(np.percentile(residual, 90) / radius),
    }


def blender_axes(xyz):
    return np.asarray(xyz)[..., [0, 2, 1]] * [1, 1, -1]


def interior(mask):
    padded = np.pad(mask, 1)
    return mask & padded[1:-1, :-2] & padded[1:-1, 2:] & padded[:-2, 1:-1] & padded[2:, 1:-1]


def color(rgb, mask, *, dominant=False):
    inside = interior(mask)
    pixels = rgb[inside if inside.any() else mask]
    if dominant:
        # A single base mask can include multiple materials. Sample a populated RGB cluster.
        bins = pixels // 24
        values, counts = np.unique(bins, axis=0, return_counts=True)
        pixels = pixels[(bins == values[counts.argmax()]).all(axis=1)]
    return np.rint(np.median(pixels, axis=0)).astype(int).tolist()


def split_diagonal_corners(use, faces):
    """Keep diagonally touching grid cells from sharing a shell wall edge."""
    a, b, c, d = use[:-1, :-1], use[:-1, 1:], use[1:, :-1], use[1:, 1:]
    cell_ids = np.full(use.shape, -1, dtype=int)
    cell_ids[use] = np.arange(len(faces))
    y0, x0 = np.where(a & d & ~b & ~c)
    y1, x1 = np.where(b & c & ~a & ~d)
    cells = np.r_[cell_ids[y0 + 1, x0 + 1], cell_ids[y1 + 1, x1]]
    corners = np.r_[np.zeros(len(y0), dtype=int), np.full(len(y1), 3, dtype=int)]
    faces = faces.copy()
    duplicates = faces[cells, corners].copy()
    faces[cells, corners] = faces.max() + 1 + np.arange(len(cells))
    return faces, duplicates


def region_mesh(mask, k, center, radius, stride, relief):
    """Project occupied image cells, preserving the grid contour, islands and holes."""
    height, width = mask.shape
    xs, ys = np.arange(0, width, stride), np.arange(0, height, stride)
    xx, yy = np.meshgrid(np.r_[xs, width], np.r_[ys, height])
    rays = np.stack(((xx / width - k[0, 2]) / k[0, 0],
                     (yy / height - k[1, 2]) / k[1, 1], np.ones_like(xx)), axis=-1)
    a = np.sum(rays * rays, axis=-1)
    b = rays @ center
    lifts = relief[yy, xx]
    d = b * b - a * (center @ center - (radius * (1 + lifts)) ** 2)
    depth = (b - np.sqrt(np.maximum(d, 0))) / a
    hit = (d >= 0) & (depth > 0)
    vectors = (rays * depth[..., None] - center) / radius
    # Intersect the raised surface along the original rays to preserve the projected coastline.
    selected = mask[np.ix_(np.minimum(ys + stride // 2, height - 1),
                           np.minimum(xs + stride // 2, width - 1))]
    use = selected & hit[:-1, :-1] & hit[:-1, 1:] & hit[1:, 1:] & hit[1:, :-1]
    y, x = np.where(use)
    if not len(x):
        return None
    cols = len(xs) + 1
    i = y * cols + x
    faces = np.column_stack((i, i + cols, i + cols + 1, i + 1))
    used, inverse = np.unique(faces, return_inverse=True)
    neighbours = interior(use)
    split_faces, duplicates = split_diagonal_corners(use, inverse.reshape(-1, 4))
    top = vectors.reshape(-1, 3)[np.r_[used, used[duplicates]]]
    top_lifts = lifts.ravel()[used]
    bottom = top / np.linalg.norm(top, axis=1)[:, None] * .993
    vertices, shell = closed_patch(top, bottom, split_faces.tolist())
    return {"vertices": blender_axes(vertices).tolist(), "faces": shell, "grid_stride_px": stride,
            "surface_vertices": len(top), "relief_range_over_radius": [float(top_lifts.min()),
            float(top_lifts.max())],
            "boundary_cells": int((use & ~neighbours).sum()),
            "projected_cell_fraction": float(use.sum() / selected.sum())}


def attachment(points, camera, mask, regions):
    if len(points) < 12:
        return None
    distances = np.linalg.norm(points, axis=1)
    # Use samples close to the support to estimate the direction of the base.
    close = points[np.argsort(abs(distances - 1))[:max(6, len(points) // 5)]]
    direction = np.median(close, axis=0)
    norm = np.linalg.norm(direction)
    if norm < .5:
        return None
    normal = direction / norm
    # Sample support under the anchor. The camera and normal use the same CV axes.
    position = normal - camera["origin_cv"]
    height, width = mask.shape
    k = camera["intrinsics"]
    if position[2] <= 0:
        return None
    u, v = (k @ (position / position[2]))[:2]
    x, y = int(np.floor(u * width)), int(np.floor(v * height))
    radius, support = max((((r[y, x] if isinstance(r, np.ndarray) else r), key) for key, r, region in regions
                           if 0 <= y < height and 0 <= x < width and region[y, x]),
                          default=(1., camera["base_id"]))
    axis = points @ normal
    vertical = np.percentile(axis, 95) - radius
    tangent = points - axis[:, None] * normal
    footprint = np.linalg.norm(tangent - np.median(tangent, axis=0), axis=1)
    width = 2 * np.percentile(footprint, 90)
    if not .012 <= vertical <= .7 or not .008 <= width <= .6:
        return None
    return {"location": blender_axes(normal * radius).tolist(), "up": blender_axes(normal).tolist(),
            "height": float(vertical), "width": float(width), "support_id": support,
            "samples": len(points)}


def surface_alignment(points, mask, support, center, radius):
    """Recognize wide, shallow features that conform to an already fitted support."""
    if len(points) < 64:
        return None
    vectors = (points - center) / radius
    lengths = np.linalg.norm(vectors, axis=1)
    if (lengths < .5).any():
        return None
    directions = vectors / lengths[:, None]
    mean = directions.mean(axis=0)
    magnitude = np.linalg.norm(mean)
    if magnitude < .25:
        return None
    angles = np.arccos(np.clip(directions @ (mean / magnitude), -1, 1))
    spread = float(np.percentile(angles, 90))
    radial = float(np.percentile(np.abs(lengths - 1), 90))
    overlap = float((mask & support).sum() / mask.sum())
    return {"angular_spread_rad": spread, "radial_error_over_radius": radial,
            "inside_support_fraction": overlap, "surface_like": overlap >= .90 and spread >= .22
            and radial <= min(.075, .20 * spread)}


def mask_components(mask, minimum):
    """Yield flat index lists for connected regions above a pixel budget."""
    width = mask.shape[1]
    remaining = set(np.flatnonzero(mask).tolist())
    while remaining:
        first = remaining.pop()
        queue = [first]
        group = [first]
        while queue:
            i = queue.pop()
            x = i % width
            for j in (i - width, i + width, i - 1 if x else -1,
                      i + 1 if x < width - 1 else -1):
                if j in remaining:
                    remaining.remove(j)
                    queue.append(j)
                    group.append(j)
        if len(group) >= minimum:
            yield group


def large_components(mask, minimum):
    """Discard tiny disconnected color matches."""
    keep = np.zeros(mask.size, dtype=bool)
    for group in mask_components(mask, minimum):
        keep[group] = True
    return keep.reshape(mask.shape)


def extend_surface_region(evidence, seed, available, center, radius):
    """Recover coherent shell regions with the same measured chromaticity as a seed."""
    rgb = evidence.rgb.astype(float)
    brightness = rgb.sum(axis=-1)
    chromaticity = rgb / np.maximum(brightness[..., None], 1)
    inside = interior(seed) & evidence.valid & (brightness > 30)
    if inside.sum() < 48 or available.sum() < 48:
        return seed
    center_color = np.median(chromaticity[inside], axis=0)
    distance = np.linalg.norm(chromaticity - center_color, axis=-1)
    cutoff = min(.15, float(np.percentile(distance[inside], 97)) + .014)
    if (np.linalg.norm(center_color - 1 / 3) < .13
            or np.percentile(distance[available], 50) < 2.4 * cutoff):
        return seed
    radial_error = np.full(seed.shape, np.inf)
    radial_error[available] = abs(np.linalg.norm(evidence.points[available] - center, axis=-1) / radius - 1)
    candidate = available & (brightness > 30) & (distance <= cutoff) & (radial_error <= .095)
    padded = np.pad(candidate, 1)
    neighbors = sum(padded[y:y + seed.shape[0], x:x + seed.shape[1]].astype(np.uint8)
                    for y in range(3) for x in range(3))
    # One local cleanup pass fills pinholes without inventing distant shapes.
    candidate = (candidate | ((neighbors >= 7) & (distance < 1.25 * cutoff))) & available & (radial_error <= .095)
    return seed | large_components(candidate, max(28, int(seed.sum() * .012)))


def reconstruct(evidence, base, regions, attachments, *, check_roles=False):
    ids = [base, *regions, *attachments]
    if (len(set(ids)) != len(ids) or any(key not in evidence.masks for key in ids)
            or any(not evidence.masks[key].any() for key in ids)):
        raise ValueError("Choose distinct, nonempty evidence IDs for the base, regions and attachments")
    masks = dict(evidence.masks)
    regions, attachments = list(regions), list(attachments)
    exclude = np.zeros_like(evidence.valid)
    for key in ids[1:]:
        exclude |= masks[key]
    center, radius, fit = fit_sphere(evidence.points[evidence.valid & interior(masks[base]) & ~exclude])
    if center[2] <= radius:
        raise ValueError("Fitted sphere intersects or lies behind the estimated camera")
    corrections = []
    if check_roles:
        for key in tuple(attachments):
            mask = masks[key]
            alignment = surface_alignment(evidence.points[evidence.valid & mask], mask, masks[base], center, radius)
            if alignment and alignment["surface_like"]:
                attachments.remove(key)
                regions.append(key)
                recovered = extend_surface_region(evidence, mask, masks[base] & evidence.valid & ~exclude,
                                                  center, radius)
                corrections.append({"id": key, "from": "attachment", "to": "surface_region", **alignment,
                                    "additional_surface_pixels": int(recovered.sum() - mask.sum())})
                masks[key] = recovered
                exclude |= recovered
    origin_cv = -center / radius
    height, width = evidence.valid.shape
    camera = {"origin": blender_axes(origin_cv).tolist(), "intrinsics": evidence.intrinsics.tolist(),
              "width": width, "height": height}
    base_color = masks[base] & ~exclude
    objects = [{"id": base, "kind": "sphere", "rgb": color(evidence.rgb, base_color, dominant=True)}]
    skipped, supports = {}, []
    stride = max(2, int(np.ceil(np.sqrt(sum(masks[key].sum() for key in regions) / 6000))))
    xx, yy = np.meshgrid(np.arange(width + 1), np.arange(height + 1))
    for rank, key in enumerate(regions):
        mask = masks[key]
        points = evidence.points[mask & evidence.valid]
        if not len(points):
            skipped[key] = "Region has no usable depth evidence"
            continue
        radial = np.linalg.norm((points - center) / radius, axis=-1)
        lift = float(np.clip(np.median(radial) - 1, .008, .12))
        # Stably separate patches where masks overlap at equal heights.
        lift += rank * .0001
        relief = terrain_relief(mask, evidence.valid, evidence.points, center, radius, lift, xx, yy)
        mesh = region_mesh(mask, evidence.intrinsics, center, radius, stride, relief)
        if mesh is None:
            skipped[key] = "Region did not project onto the visible fitted surface"
            continue
        objects.append({"id": key, "kind": "patch", "rgb": color(evidence.rgb, mask),
                        "lift_over_radius": lift, **mesh})
        supports.append((key, 1 + relief, mask))
    placement = {"origin_cv": origin_cv, "intrinsics": evidence.intrinsics, "base_id": base}
    for key in attachments:
        mask = masks[key]
        proxy = attachment((evidence.points[mask & evidence.valid] - center) / radius,
                           placement, mask, supports)
        if proxy is None:
            skipped[key] = "Depth samples did not support a stable placement"
            continue
        anchor = np.asarray(proxy["location"])
        anchor_cv = anchor[[0, 2, 1]] * [1, -1, 1]
        vertices, faces = crown_volume(mask, placement, evidence.points[..., 2] / radius,
                                       evidence.valid, anchor_cv)
        objects.append({"id": key, "kind": "tree_volume", "rgb": color(evidence.rgb, mask),
                        **proxy, "vertices": (blender_axes(vertices) - anchor).tolist(),
                        "faces": faces})
    return {"schema_version": 1, "evidence": evidence.provenance, "camera": camera,
            "fit": {**fit, "center_cv": center.tolist(), "radius_cv": radius},
            "requested_ids": ids, "objects": objects, "skipped": skipped, "role_corrections": corrections}
