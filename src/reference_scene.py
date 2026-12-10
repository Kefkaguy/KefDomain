"""Build a full scene of independently editable closed volumes from depth and segmentation."""

import re

import numpy as np

from src.reference_reconstruction import blender_axes, mask_components
from src.reference_surface import sample_surface


def separate_residual(evidence, group):
    """Separate connected unlabeled areas with distinct measured colors before fitting hulls."""
    rgb = evidence.rgb.reshape(-1, 3)[group].astype(float)
    chroma = rgb / np.maximum(rgb.sum(axis=1, keepdims=True), 1)
    if len(group) < 500 or np.percentile(np.linalg.norm(chroma - np.median(chroma, axis=0), axis=1), 90) < .11:
        return [group]
    centers = [np.median(chroma, axis=0)]
    for _ in range(4):
        error = np.min(np.linalg.norm(chroma[:, None] - centers, axis=2), axis=1)
        if np.percentile(error, 94) < .075:
            break
        centers.append(chroma[np.argsort(error)[int(.94 * len(error))]])
    for _ in range(5):
        assignment = np.argmin(np.linalg.norm(chroma[:, None] - centers, axis=2), axis=1)
        centers = [np.median(chroma[assignment == i], axis=0) if (assignment == i).any() else old
                   for i, old in enumerate(centers)]
    output = []
    group = np.asarray(group)
    for i in range(len(centers)):
        mask = np.zeros(evidence.valid.size, dtype=bool)
        mask[group[assignment == i]] = True
        output.extend(mask_components(mask.reshape(evidence.valid.shape), 100))
    return output or [group.tolist()]


def scene_masks(evidence, graph):
    """Partition foreground pixels, completing isolated components that were partially detected."""
    occupied = np.zeros_like(evidence.valid)
    masks = {}
    names = {}
    foreground = sorted(mask_components(evidence.valid, 24), key=len, reverse=True)
    if not foreground:
        raise ValueError("No usable foreground in the depth evidence")
    rows = [row for row in graph["instances"] if row["valid_fraction"] >= .5]
    rows.sort(key=lambda row: row["mask_pixels"])
    # An isolated foreground component supplies the missing contour around a partial mask.
    for index, group in enumerate(foreground[1:18], 1):
        if len(group) < 42:
            continue
        overlaps = [(int(evidence.masks[row["id"]].ravel()[group].sum()), row)
                    for row in rows]
        count, row = max(overlaps, key=lambda value: value[0], default=(0, None))
        if count < max(8, .14 * len(group)):
            row = None
        elif count >= .85 * len(group):
            # Preserve individual full masks when detection already covers the component.
            continue
        mask = np.zeros_like(occupied)
        mask.ravel()[group] = True
        name = row["label"] if row else "unlabeled foreground"
        key = f"component_{index:03d}"
        masks[key], names[key] = mask, name
        occupied |= mask
    for row in rows:
        key = row["id"]
        mask = evidence.masks[key] & evidence.valid & ~occupied
        if mask.sum() < 24 or len(masks) >= 40:
            continue
        masks[key], names[key] = mask, row["label"]
        occupied |= mask
    # Keep visible structures the segmentation model did not label.
    residual = [part for group in mask_components(evidence.valid & ~occupied, 60)
                for part in separate_residual(evidence, group)]
    residual.sort(key=len, reverse=True)
    for index, group in enumerate(residual[:48 - len(masks)], 1):
        mask = np.zeros_like(occupied)
        mask.ravel()[group] = True
        key = f"residual_{index:03d}"
        masks[key], names[key] = mask, "unlabeled foreground"
    return masks, names


def volume_points(front, scale):
    """Give a convex fit plausible depth using the part's measured axes and footprint."""
    location = np.median(front, axis=0)
    relative = front - location
    _, basis = np.linalg.eigh(relative.T @ relative)
    uvw = relative @ basis
    span = np.ptp(np.percentile(uvw, [4, 96], axis=0), axis=0)
    # Close nearly planar parts along their measured normal. For rounded parts,
    # add a smaller, recessed support surface instead of dragging every rim point back.
    normal = basis[:, 0]
    if normal @ location < 0:
        normal = -normal
    thickness = max(.004 * scale, min(.35 * span[1], .18 * span[2]))
    if span[0] < .13 * span[1]:
        back = relative * .96 + thickness * normal
    else:
        direction = location / np.linalg.norm(location)
        back = relative * .62 + thickness * direction
    return np.concatenate((relative, back)), location, thickness


def scene_spec(evidence, graph):
    masks, names = scene_masks(evidence, graph)
    observed = evidence.points[evidence.valid]
    low, high = np.percentile(observed, [.1, 99.9], axis=0)
    center = (low + high) / 2
    scale = (high - low).max() / 2
    if scale <= 0:
        raise ValueError("Reference has no spatial extent")
    h, w = evidence.valid.shape
    stride = max(3, int(np.ceil(np.sqrt(evidence.valid.sum() / 16000))))
    camera = {"origin": blender_axes(-center / scale).tolist(), "intrinsics": evidence.intrinsics.tolist(),
              "width": w, "height": h}
    background = evidence.rgb[~evidence.valid]
    if len(background):
        camera["background_rgb"] = np.median(background, axis=0).astype(int).tolist()
    objects, skipped = [], {}
    for key, mask in masks.items():
        step = min(stride, 2) if mask.sum() < 1300 else stride
        try:
            front, _, y, x = sample_surface(evidence, mask, stride=step)
        except ValueError:
            try:
                front, _, y, x = sample_surface(evidence, mask, stride=1)
            except ValueError as exc:
                skipped[key] = str(exc)
                continue
        if key.startswith("component_"):
            # Small detached objects have no distant supporting surface to constrain depth.
            # Preserve the projected outline and bound depth spread by their own footprint.
            z = np.median(front[:, 2])
            extent = np.ptp(np.percentile(front[:, :2], [5, 95], axis=0), axis=0).min()
            clamped = np.clip(front[:, 2], z - .6 * extent, z + .6 * extent)
            front = front * (clamped / front[:, 2])[:, None]
        front, location, thickness = volume_points(front, scale)
        sampled = evidence.rgb[y, x]
        name = re.sub(r"[^a-z0-9]+", "_", names[key].lower()).strip("_")[:30]
        objects.append({"id": key, "name": f"{name}_{key}", "kind": "convex_scene_volume",
                        "location": blender_axes((location - center) / scale).tolist(),
                        "vertices": blender_axes(front / scale).tolist(),
                        "rgb": np.median(sampled, axis=0).astype(int).tolist(),
                        "inferred_thickness_over_scale": float(thickness / scale)})
    if not objects:
        raise ValueError("No scene parts had usable surfaces")
    return {"schema_version": 1, "whole_scene_volumes": True, "evidence": evidence.provenance,
            "camera": camera, "fit": {"scale_cv": float(scale), "center_cv": center.tolist()},
            "objects": objects, "requested_ids": list(masks), "skipped": skipped}
