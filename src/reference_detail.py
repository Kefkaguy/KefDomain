"""Detail fits for connected branches, observed facets, and curved terrain."""

from itertools import pairwise

import numpy as np


def _neighbors(mask):
    h, w = mask.shape
    padded = np.pad(mask, 1)
    return [padded[y:y + h, x:x + w] for y, x in
            ((0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0))]


def thin_mask(mask):
    """Two-step topology-preserving thinning of a binary component."""
    current = mask.copy()
    while True:
        changed = False
        for phase in (0, 1):
            p = _neighbors(current)
            neighbors = sum(n.astype(np.uint8) for n in p)
            transitions = sum((~a & b).astype(np.uint8) for a, b in zip(p, p[1:] + p[:1], strict=True))
            a, b = (((0, 2, 4), (2, 4, 6)) if phase == 0 else ((0, 2, 6), (0, 4, 6)))
            removable = current & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
            for x, y, z in (a, b):
                removable &= ~(p[x] & p[y] & p[z])
            changed |= bool(removable.any())
            current[removable] = False
        if not changed:
            return current


def mask_radius(mask):
    radius = np.zeros(mask.shape, np.uint16)
    current = mask.copy()
    while current.any():
        radius[current] += 1
        p = _neighbors(current)
        current &= p[0] & p[2] & p[4] & p[6]
    return radius


def _edge_paths(skeleton):
    pixels = set(zip(*np.where(skeleton), strict=True))
    graph = {}
    for y, x in sorted(pixels):
        links = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dy or dx) or (y + dy, x + dx) not in pixels:
                    continue
                if dx and dy and ((y + dy, x) in pixels or (y, x + dx) in pixels):
                    continue
                links.append((y + dy, x + dx))
        graph[(y, x)] = links
    edges = {tuple(sorted((p, q))) for p, links in graph.items() for q in links}
    starts = [p for p, links in graph.items() if len(links) != 2]
    for p in [*starts, *graph]:
        for q in graph[p]:
            edge = tuple(sorted((p, q)))
            if edge not in edges:
                continue
            edges.remove(edge)
            path = [p, q]
            while len(graph[path[-1]]) == 2:
                tail = path[-1]
                nxt = next(n for n in graph[tail] if n != path[-2])
                edge = tuple(sorted((tail, nxt)))
                if edge not in edges:
                    break
                edges.remove(edge)
                path.append(nxt)
            yield path


def network_segments(evidence, mask, world, scale, bounds):
    """Trace mask centerlines and lift radii and junctions into measured 3D."""
    y, x = np.where(mask)
    if len(y) < 24:
        raise ValueError("Branch network needs a visible mask")
    offset = np.array((y.min(), x.min()))
    crop = mask[y.min():y.max() + 1, x.min():x.max() + 1]
    skeleton = thin_mask(crop)
    radii = mask_radius(crop)
    observed = world[mask]
    source_low, source_high = np.percentile(observed, [.8, 99.2], axis=0)
    target_low, target_high = bounds
    # Preserve the skeleton orientation; placement moves the resolved object's center.
    shift = (target_high + target_low - source_high - source_low) / 2
    focal = np.sqrt(evidence.intrinsics[0, 0] * evidence.intrinsics[1, 1] * np.prod(mask.shape))
    mapped = {}

    def node(pixel):
        if pixel not in mapped:
            gy, gx = pixel + offset
            patch = mask[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2]
            pp = world[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2][patch]
            center = np.median(pp, axis=0) + shift if len(pp) else world[gy, gx] + shift
            radius = radii[pixel] * evidence.points[gy, gx, 2] / (focal * scale)
            mapped[pixel] = (center, float(np.clip(radius, .002, .095)))
        return mapped[pixel]

    segments = []
    for path in _edge_paths(skeleton):
        nodes = [*path[:-1:5], path[-1]]
        for a, b in pairwise(nodes):
            start, ra = node(a)
            end, rb = node(b)
            if np.linalg.norm(end - start) > .0005:
                segments.append([start.tolist(), end.tolist(), ra, rb])
    if not segments:
        raise ValueError("Visible mask has no usable centerline")
    return join_centerlines(segments)


def join_centerlines(segments):
    """Link occluded centerline fragments with shortest inferred connectors."""
    adjacency, radius = {}, {}
    for start, end, ra, rb in segments:
        a, b = tuple(start), tuple(end)
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
        radius[a], radius[b] = ra, rb
    unseen = set(adjacency)
    components = []
    while unseen:
        first = min(unseen)
        unseen.remove(first)
        stack, group = [first], [first]
        while stack:
            for node in sorted(adjacency[stack.pop()] & unseen):
                unseen.remove(node)
                stack.append(node)
                group.append(node)
        components.append(group)
    if len(components) <= 1:
        return segments
    built = max(components, key=len)
    remaining = [group for group in components if group is not built]
    while remaining:
        all_points = np.asarray(built)
        best = None
        for i, component in enumerate(remaining):
            other = np.asarray(component)
            distance = ((all_points[:, None] - other) ** 2).sum(axis=2)
            a, b = np.unravel_index(distance.argmin(), distance.shape)
            candidate = (float(distance[a, b]), i, built[a], component[b])
            if best is None or candidate < best:
                best = candidate
        _, index, a, b = best
        segments.append([list(a), list(b), radius[a], radius[b]])
        built.extend(remaining.pop(index))
    return segments


def facet_points(samples, low, high):
    """Fit a sparse polyhedron using supporting points from visible depth."""
    source_low, source_high = np.percentile(samples, [.8, 99.2], axis=0)
    relative = np.clip((samples - source_low) / np.maximum(source_high - source_low, 1e-8), 0, 1)
    points = relative * (high - low) + low
    median = np.median(points, axis=0)
    # Measure support in every axis and diagonal. The eight inner points give the
    # hidden side volume when the observed points lie on one facing surface.
    directions = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                           if x or y or z])
    support = points[np.argmax((points - median) @ directions.T, axis=0)]
    interior = np.array([(x, y, z) for x in (.22, .78) for y in (.22, .78) for z in (.22, .78)])
    return np.unique(np.concatenate((support, low + interior * (high - low))), axis=0)


def relief_mesh(samples, low, high):
    """Fit a curved top to scattered depth in the common upright frame."""
    source_low, source_high = np.percentile(samples, [.8, 99.2], axis=0)
    points = (samples - source_low) / np.maximum(source_high - source_low, 1e-8)
    points = low + np.clip(points, 0, 1) * (high - low)
    points = points[::max(1, len(points) // 8500)]
    center = (low + high) / 2
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    rings = np.array([.21, .45, .70, .90, 1.])
    radius = (high[:2] - low[:2]) / 2
    xy = np.concatenate((center[None, :2],
                         np.vstack([center[:2] + np.column_stack((np.cos(angles), np.sin(angles))) * radius * r
                                    for r in rings])))
    z = []
    for p in xy:
        squared = np.sum((points[:, :2] - p) ** 2, axis=1)
        k = min(12, len(points))
        close = np.argpartition(squared, k - 1)[:k]
        weight = 1 / np.maximum(squared[close], 1e-6)
        z.append(np.average(points[close, 2], weights=weight))
    top = np.column_stack((xy, z))
    floor = min(low[2] - .012, min(z) - .015 * max(radius))
    bottom = np.column_stack((center[:2] + .87 * (xy - center[:2]), np.full(len(xy), floor)))
    n = len(angles)
    faces = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
    for ring in range(len(rings) - 1):
        for i in range(n):
            a, b = 1 + ring * n + i, 1 + ring * n + (i + 1) % n
            faces.extend(([a, a + n, b + n], [a, b + n, b]))
    total = len(top)
    caps = [[i + total for i in reversed(face)] for face in faces]
    rim = 1 + (len(rings) - 1) * n
    walls = [[rim + i, rim + i + total, rim + (i + 1) % n + total, rim + (i + 1) % n] for i in range(n)]
    return np.concatenate((top, bottom)), [*faces, *caps, *walls]


def top_height(vertices, faces, xy):
    """Find the upper intersection of a vertical line with a triangular terrain top."""
    found = []
    for face in faces:
        if len(face) != 3:
            continue
        a, b, c = vertices[face]
        matrix = np.column_stack((b[:2] - a[:2], c[:2] - a[:2]))
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        u, v = np.linalg.solve(matrix, xy - a[:2])
        if min(u, v) >= -1e-8 and u + v <= 1 + 1e-8:
            found.append(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))
    return max(found) if found else None
