"""Visible relief and closed crown geometry from aligned depth and masks."""

from itertools import pairwise

import numpy as np


def terrain_relief(mask, valid, points, center, radius, lift, x, y, spacing=10):
    """Interpolate robust local radial heights over a coarse triangular grid."""
    rows, cols = np.where(mask & valid)
    gx, gy = x // spacing, y // spacing
    ny, nx = int(gy.max()) + 2, int(gx.max()) + 2
    grid = np.full((ny, nx), lift, dtype=float)
    if len(rows):
        heights = np.linalg.norm((points[rows, cols] - center) / radius, axis=1) - 1
        heights = np.clip(heights, max(.006, lift - .045), min(.18, lift + .075))
        cells = np.rint(rows / spacing).astype(int) * nx + np.rint(cols / spacing).astype(int)
        order = np.argsort(cells, kind="stable")
        ends = np.r_[0, np.flatnonzero(np.diff(cells[order])) + 1, len(order)]
        for start, end in pairwise(ends):
            if end - start >= 4:
                indices = order[start:end]
                grid.flat[cells[indices[0]]] = np.median(heights[indices])
    a, b = grid[gy, gx], grid[gy, gx + 1]
    c, d = grid[gy + 1, gx], grid[gy + 1, gx + 1]
    u, v = x / spacing - gx, y / spacing - gy
    return np.where(u + v <= 1, a + (b - a) * u + (c - a) * v,
                    d + (c - d) * (1 - u) + (b - d) * (1 - v))


def closed_patch(top, bottom, faces):
    """Close the relief under the base sphere, with walls only around exposed edges."""
    count = len(top)
    edges = {}
    for face in faces:
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            if (b, a) in edges:
                del edges[b, a]
            else:
                edges[a, b] = None
    inner = [[index + count for index in reversed(face)] for face in faces]
    sides = [[b, a, a + count, b + count] for a, b in edges]
    return np.concatenate((top, bottom)), [*faces, *inner, *sides]


def crown_volume(mask, camera, depth, valid, location):
    """Loft a rounded volume through mask cross sections, using visible front depth."""
    height, width = mask.shape
    k, origin = camera["intrinsics"], camera["origin_cv"]
    rows, cols = np.where(mask)
    pixels = np.column_stack((cols + .5, rows + .5))
    mid = pixels.mean(axis=0)
    centered = pixels - mid
    _, axes = np.linalg.eigh(centered.T @ centered)
    along = axes[:, -1]
    base = np.asarray(location) - origin
    base_pixel = (k @ (base / base[2]))[:2] * [width, height]
    if along @ (mid - base_pixel) < 0:
        along = -along
    across = np.array([along[1], -along[0]])
    axial, lateral = centered @ along, centered @ across
    low, high = axial.min() - .5, axial.max() + .5
    levels = np.linspace(low, high, int(np.clip(np.ceil((high - low) / 2), 6, 24)) + 1)
    count = len(levels) - 1
    if not valid[rows, cols].any():
        raise ValueError("Crown has no usable depth samples")
    z = depth[rows, cols]
    reference_depth = np.median(z[valid[rows, cols]])
    profiles = np.full((count, 4), np.nan)
    for i, level in enumerate((levels[:-1] + levels[1:]) / 2):
        band = abs(axial - level) <= (high - low) / count
        if band.any():
            left, right = np.percentile(lateral[band], [2, 98])
            front = z[band & valid[rows, cols]]
            near, far = np.percentile(front, [10, 90]) if len(front) else [reference_depth] * 2
            profiles[i] = [(left + right) / 2, (right - left + 1) / 2, near, far]
    keep = np.isfinite(profiles[:, 0])
    for column in profiles.T:
        column[:] = np.interp(np.arange(count), np.flatnonzero(keep), column[keep])
    # Damp depth noise and preserve the observed width across the view.
    profiles[:, 2:] = np.clip(profiles[:, 2:], reference_depth - .18, reference_depth + .18)
    for _ in range(2):
        z = np.pad(profiles[:, 2:], ((1, 1), (0, 0)), mode="edge")
        profiles[:, 2:] = .25 * z[:-2] + .5 * z[1:-1] + .25 * z[2:]
    vertices, faces = [], []
    segments = 16

    def lift(pixel, z):
        rays = (pixel / [width, height] - k[:2, 2]) / k[[0, 1], [0, 1]]
        return np.r_[rays * z, z] + origin

    for ring, (offset, span, front, rear) in enumerate(profiles):
        axis_center = mid + .5 * (levels[ring] + levels[ring + 1]) * along + offset * across
        pixel_depth = front / (k[0, 0] * width)
        depth_radius = np.clip((rear - front) / 2, pixel_depth, span * pixel_depth + pixel_depth)
        for segment in range(segments):
            angle = (segment + .35 * (ring % 2)) * 2 * np.pi / segments
            # Close between observed depth percentiles with a rounded section.
            x = np.cos(angle) * span
            z = front + depth_radius * (1 + np.sin(angle))
            vertices.append(lift(axis_center + x * across, z))
    for ring in range(count - 1):
        for i in range(segments):
            a = ring * segments + i
            b = ring * segments + (i + 1) % segments
            faces.extend(([a, b + segments, b], [a, a + segments, b + segments]))
    for level, (offset, _, front, rear), start, reverse in (
            (low, profiles[0], 0, True), (high, profiles[-1], (count - 1) * segments, False)):
        pixel = mid + level * along + offset * across
        end = len(vertices)
        vertices.append(lift(pixel, (front + rear) / 2))
        for i in range(segments):
            a, b = start + i, start + (i + 1) % segments
            faces.append([a, b, end] if reverse else [b, a, end])
    return np.asarray(vertices), faces
