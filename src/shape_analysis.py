"""Measured topology, primitive fits, reflection tests and section-graph hypotheses."""
from collections import defaultdict, Counter
from math import cos, dist, isfinite, pi, sqrt
from heapq import heappop, heappush

from src.scene_mesh import add, bounds, closest, cross, dot, length, mul, sub, xyz


def _components(graph):
    seen = set()
    for start in graph:
        if start in seen:
            continue
        seen.add(start)
        stack, rows = [start], []
        while stack:
            i = stack.pop()
            rows.append(i)
            for j in graph[i]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        yield rows


def topology(mesh, crease=30., limit=32):
    if not isfinite(crease) or not 0 <= crease <= 180 or type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("Invalid topology analysis limits")
    edges, vertices = defaultdict(list), defaultdict(set)
    for i, t in enumerate(mesh.triangles):
        for a, b in zip(t, (t[1], t[2], t[0])):
            edges[min(a, b), max(a, b)].append(i)
            vertices[a].add(i)
    graph = {i: set() for i in range(len(mesh.triangles))}
    patches = {i: set() for i in graph}
    for faces in edges.values():
        if len(faces) >= 2:
            first = faces[0]
            for j in faces[1:]:
                graph[first].add(j)
                graph[j].add(first)
        if len(faces) == 2:
            i, j = faces
            if dot(mesh.normals[i], mesh.normals[j]) >= cos(crease*pi/180)-1e-12:
                patches[i].add(j)
                patches[j].add(i)
    # For a closed 2-manifold the link of each used vertex is one cycle.
    links = defaultdict(lambda: defaultdict(set))
    for a, b, c in mesh.triangles:
        for v, x, y in ((a, b, c), (b, c, a), (c, a, b)):
            links[v][x].add(y)
            links[v][y].add(x)
    singular = sum(any(len(n) != 2 for n in g.values()) or sum(1 for _ in _components(g)) != 1
                   for g in links.values())

    def summarize(groups):
        groups = sorted(groups, key=lambda g: (-len(g), min(g)))
        result = []
        for group in groups[:limit]:
            ids = sorted({j for i in group for j in mesh.triangles[i]})
            area, weighted_center, weighted_normal = 0., (0.,)*3, (0.,)*3
            for i in group:
                a, b, c = (mesh.vertices[j] for j in mesh.triangles[i])
                w = length(cross(sub(b, a), sub(c, a)))/2
                area += w
                weighted_center = add(weighted_center, mul(add(add(a, b), c), w/3))
                weighted_normal = add(weighted_normal, mul(mesh.normals[i], w))
            result.append({"triangles": len(group), "vertices": len(ids),
                           "bounds": bounds(mesh.vertices[i] for i in ids), "area": area,
                           "centroid": mul(weighted_center, 1/area),
                           "mean_normal": mul(weighted_normal, 1/area),
                           "seed_triangle": min(group)})
        return {"count": len(groups), "items": result, "truncated": len(groups) > limit}

    return {"edge_connected_components": summarize(list(_components(graph))),
            "crease_patches": summarize(list(_components(patches))),
            "boundary_edges": sum(len(f) == 1 for f in edges.values()),
            "nonmanifold_edges": sum(len(f) > 2 for f in edges.values()),
            "noncycle_vertex_links": singular,
            "unused_vertices": len(mesh.vertices)-len(vertices),
            "euler_characteristic_used_mesh": len(vertices)-len(edges)+len(mesh.triangles),
            "closed_oriented_edges": mesh.closed_oriented,
            "self_intersection_certified_absent": False,
            "patches_are_semantic_parts": False}


def shape_fit(mesh, samples=256):
    """Area-weighted surface PCA and measured fit residuals (not semantic labels)."""
    import numpy as np

    if type(samples) is not int or not 32 <= samples <= 1024:
        raise ValueError("Expected 32..1024 surface samples")
    v = np.asarray(mesh.vertices, dtype=float)
    triangles = v[np.asarray(mesh.triangles)]
    area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)/2
    center = np.average(triangles.mean(axis=1), axis=0, weights=area)
    # Exact second moment of uniform triangle surfaces.
    q = triangles-center
    sums = q.sum(axis=1)
    cov = (np.einsum('n,ni,nj->ij', area, sums, sums)
           +np.einsum('n,nki,nkj->ij', area, q, q))/(12*area.sum())
    eigen, axes = np.linalg.eigh(cov)
    axes, eigen = axes[:, ::-1], eigen[::-1]
    scale = max(dist(*mesh.bounds), mesh.epsilon)
    rng = np.random.default_rng(31)
    ids = rng.choice(len(triangles), size=samples, p=area/area.sum())
    uv = rng.random((samples, 2))
    uv[uv.sum(axis=1) > 1] = 1-uv[uv.sum(axis=1) > 1]
    t = triangles[ids]
    points = t[:, 0]+uv[:, :1]*(t[:, 1]-t[:, 0])+uv[:, 1:]*(t[:, 2]-t[:, 0])
    vp, sp = (v-center)@axes, (points-center)@axes
    fits = []

    def fit(kind, error, **params):
        fits.append(dict(kind=kind, relative_rms=float(np.sqrt(np.mean(error**2))/scale),
                         relative_max=float(np.max(np.abs(error))/scale), **params))

    fit("plane", sp[:, 2], normal=axes[:, 2].tolist(), center=center.tolist())
    # PCA degeneracies can rotate a cube's frame arbitrarily. Also test frames
    # constructed from the largest planar triangle normals/edges.
    frames = [axes, np.eye(3)]
    for idx in np.argsort(area)[-8:]:
        tri = triangles[idx]
        n = np.asarray(mesh.normals[idx])
        for a, b in ((0, 1), (1, 2), (2, 0)):
            u = tri[b]-tri[a]
            u /= np.linalg.norm(u)
            frames.append(np.column_stack((u, np.cross(n, u), n)))
    best_box = None
    for frame in frames:
        x, y = (v-center)@frame, (points-center)@frame
        lo, hi = x.min(axis=0), x.max(axis=0)
        if min(hi-lo) <= mesh.epsilon:
            continue
        error = np.min(np.minimum(y-lo, hi-y), axis=1)
        score = float(np.mean(error**2))
        if best_box is None or score < best_box[0]:
            best_box = (score, error, frame, lo, hi)
    if best_box:
        _, error, frame, lo, hi = best_box
        fit("box", error, center=(center+frame@((hi+lo)/2)).tolist(),
            axes=frame.T.tolist(), dimensions=(hi-lo).tolist())
    # Fit sphere to vertices; score sampled faces, not just the fitting vertices.
    # Coordinates normalized around centroid to improve conditioning.
    x = (v-center)/scale
    solution, _, rank, _ = np.linalg.lstsq(np.column_stack((2*x, np.ones(len(x)))),
                                           np.sum(x*x, axis=1), rcond=None)
    r2 = solution[3]+np.sum(solution[:3]**2)
    if rank == 4 and r2 > 0:
        c, r = center+solution[:3]*scale, float(sqrt(r2)*scale)
        fit("sphere", np.linalg.norm(points-c, axis=1)-r, center=c.tolist(), radius=r)
    for j in range(3):
        other = [i for i in range(3) if i != j]
        lo, hi = vp[:, j].min(), vp[:, j].max()
        r = float(np.max(np.linalg.norm(vp[:, other], axis=1)))
        if r <= mesh.epsilon or hi-lo <= mesh.epsilon:
            continue
        radial = np.linalg.norm(sp[:, other], axis=1)-r
        axial = np.abs(sp[:, j]-(lo+hi)/2)-(hi-lo)/2
        err = np.hypot(np.maximum(radial, 0), np.maximum(axial, 0))+np.minimum(np.maximum(radial, axial), 0)
        fit("cylinder", err, axis=axes[:, j].tolist(), radius=r, height=float(hi-lo),
            center=(center+axes[:, j]*(lo+hi)/2).tolist())
    symmetry = []
    for axis in [axes[:, j] for j in range(3)]+[np.eye(3)[j] for j in range(3)]:
        mirrored = points-2*((points-center)@axis)[:, None]*axis
        error = [mesh.nearest(p)["distance"] for p in mirrored]
        symmetry.append({"plane_normal": axis.tolist(), "plane_point": center.tolist(),
                         "relative_rms": sqrt(sum(x*x for x in error)/len(error))/scale,
                         "relative_max": max(error)/scale})
    return {"surface_centroid": center.tolist(), "principal_axes": axes.T.tolist(),
            "principal_variances": [max(0., float(e)) for e in eigen],
            "primitive_candidates": sorted(fits, key=lambda r: r["relative_rms"]),
            "reflection_candidates": sorted(symmetry, key=lambda r: r["relative_rms"]),
            "sample_count": samples, "residual_normalization": "mesh bounding-box diagonal",
            "classification_certified": False, "symmetry_certified": False}


def section_graph(mesh, axis=(0, 0, 1), slices=16):
    """Triangle-plane intersection components and approximate branch links.

    This is a section graph, not an exact medial axis or semantic skeleton.
    """
    axis = xyz(axis)
    if length(axis) <= 1e-12 or type(slices) is not int or not 2 <= slices <= 64:
        raise ValueError("Invalid section axis or slice count")
    if len(mesh.triangles)*slices > 2_000_000:
        raise ValueError("Section analysis budget exceeded")
    axis = mul(axis, 1/length(axis))
    heights = [dot(v, axis) for v in mesh.vertices]
    lo, hi = min(heights), max(heights)
    if hi-lo <= mesh.epsilon:
        return {"nodes": [], "links": [], "branch_candidates": [], "method": "section_graph"}
    step = (hi-lo)/slices
    nodes, links, prior = [], [], []
    for layer in range(slices):
        h = lo+(layer+.50137)*step
        graph, points = defaultdict(set), {}
        for t in mesh.triangles:
            hits = []
            for a, b in zip(t, (t[1], t[2], t[0])):
                da, db = heights[a]-h, heights[b]-h
                if (da < 0) == (db < 0):
                    continue
                key = (a, a) if da == 0 else (b, b) if db == 0 else tuple(sorted((a, b)))
                points[key] = add(mesh.vertices[a], mul(sub(mesh.vertices[b], mesh.vertices[a]), da/(da-db)))
                hits.append(key)
            if len(hits) == 2 and hits[0] != hits[1]:
                a, b = hits
                graph[a].add(b)
                graph[b].add(a)
        current = []
        for comp in _components(graph):
            center = tuple(sum(points[k][i] for k in comp)/len(comp) for i in range(3))
            radius = max(dist(center, points[k]) for k in comp)
            node = {"id": len(nodes), "layer": layer, "center": center, "radius_proxy": radius,
                    "closed_loop": all(len(graph[k]) == 2 for k in comp)}
            nodes.append(node)
            current.append(node)
            if len(nodes) > 2048:
                raise ValueError("Section graph node budget exceeded")
        for a in prior:
            for b in current:
                d = sub(a["center"], b["center"])
                lateral = length(sub(d, mul(axis, dot(d, axis))))
                if lateral <= a["radius_proxy"]+b["radius_proxy"]+step:
                    links.append((a["id"], b["id"]))
                    if len(links) > 8192:
                        raise ValueError("Section graph link budget exceeded")
        prior = current
    incoming, outgoing = Counter(b for a, b in links), Counter(a for a, b in links)
    return {"nodes": nodes, "links": links, "axis": axis,
            "branch_candidates": [n["id"] for n in nodes if incoming[n["id"]] > 1 or outgoing[n["id"]] > 1],
            "method": "section_graph", "links_certified": False}


def _segment_gap(a, b, c, d):
    """Minimum distance between segments; endpoints + interior stationary pair."""
    u, v, w = sub(b, a), sub(d, c), sub(a, c)
    uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
    def point_seg(p, x, z):
        e = sub(z, x)
        t = max(0., min(1., dot(sub(p, x), e)/dot(e, e)))
        return dist(p, add(x, mul(e, t)))
    best = min(point_seg(a, c, d), point_seg(b, c, d), point_seg(c, a, b), point_seg(d, a, b))
    den = uu*vv-uv*uv
    if den > 1e-14*uu*vv:
        s, t = (uv*dot(v, w)-vv*dot(u, w))/den, (uu*dot(v, w)-uv*dot(u, w))/den
        if 0 <= s <= 1 and 0 <= t <= 1:
            best = min(best, dist(add(a, mul(u, s)), add(c, mul(v, t))))
    return best


def _crosses(a, b, tri):
    x, y, z = tri
    n = cross(sub(y, x), sub(z, x))
    d0, d1 = dot(sub(a, x), n), dot(sub(b, x), n)
    if (d0 > 0 and d1 > 0) or (d0 < 0 and d1 < 0) or d0 == d1:
        return False
    p = add(a, mul(sub(b, a), d0/(d0-d1)))
    return dist(p, closest(p, x, y, z)) <= 1e-10*max(length(sub(y, x)), length(sub(z, x)), 1e-12)


def _triangle_gap(a, b):
    ea, eb = list(zip(a, (a[1], a[2], a[0]))), list(zip(b, (b[1], b[2], b[0])))
    if any(_crosses(x, y, b) for x, y in ea) or any(_crosses(x, y, a) for x, y in eb):
        return 0.
    return min(*(dist(p, closest(p, *b)) for p in a), *(dist(p, closest(p, *a)) for p in b),
               *(_segment_gap(x, y, z, w) for x, y in ea for z, w in eb))


def _gap_bounds(a, b):
    return sqrt(sum(max(x-v, u-y, 0.)**2 for x, y, u, v in zip(*a, *b)))


def _contact_tree(mesh):
    if mesh.root is not None:
        return mesh.nodes, mesh.root
    # Native nearest queries do not expose Python BVH nodes. Build a temporary tree.
    nodes = []
    def build(ids):
        bb = bounds(p for i in ids for p in mesh.boxes[i])
        index = len(nodes)
        nodes.append(None)
        if len(ids) <= 8:
            nodes[index] = (bb,None,None,ids)
        else:
            axis = max(range(3),key=lambda k:bb[1][k]-bb[0][k])
            order = sorted(ids,key=lambda i:sum(p[axis] for p in mesh.boxes[i]))
            mid = len(order)//2
            nodes[index] = (bb,build(order[:mid]),build(order[mid:]),())
        return index
    root = build(tuple(range(len(mesh.triangles))))
    return nodes,root


def contact(first, second, pair_budget=100000, tolerance=1e-6):
    """Best-first dual BVH traversal; symmetric, bounded surface distance."""
    if type(pair_budget) is not int or not 1 <= pair_budget <= 250000 or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid contact budget")
    # Canonical geometry order makes the bounded search independent of argument order.
    def key(m):
        return (m.bounds,len(m.triangles),m.vertices,m.triangles)
    swapped = key(second) < key(first)
    if swapped:
        first,second = second,first
    left,root_a = _contact_tree(first)
    right,root_b = _contact_tree(second)
    best = min(second.nearest(first.vertices[first.triangles[0][0]])["distance"],
               first.nearest(second.vertices[second.triangles[0][0]])["distance"])
    queue = [(_gap_bounds(first.bounds,second.bounds),0,root_a,root_b)]
    visited = node_visits = 0
    node_budget = min(1000000,1024+16*pair_budget)
    while queue and best > 0:
        gap,kind,i,j = heappop(queue)
        if gap >= best:
            queue.clear()
            break
        if kind:
            if visited >= pair_budget:
                heappush(queue,(gap,kind,i,j))
                break
            visited += 1
            a = tuple(first.vertices[k] for k in first.triangles[i])
            b = tuple(second.vertices[k] for k in second.triangles[j])
            best = min(best,_triangle_gap(a,b))
            continue
        if node_visits >= node_budget or len(queue) >= 1000000:
            heappush(queue,(gap,kind,i,j))
            break
        node_visits += 1
        ab,al,ar,ai = left[i]
        bb,bl,br,bi = right[j]
        if al is None and bl is None:
            for a in ai:
                for b in bi:
                    lower = _gap_bounds(first.boxes[a],second.boxes[b])
                    if lower < best:
                        heappush(queue,(lower,1,a,b))
        else:
            split_a = bl is None or (al is not None and
                max(y-x for x,y in zip(*ab)) >= max(y-x for x,y in zip(*bb)))
            pairs = ((al,j),(ar,j)) if split_a else ((i,bl),(i,br))
            for a,b in pairs:
                lower = _gap_bounds(left[a][0],right[b][0])
                if lower < best:
                    heappush(queue,(lower,0,a,b))
    complete = best == 0 or not queue or queue[0][0] >= best
    lower = best if complete else min(best,queue[0][0])
    status = "surface_contact" if best <= tolerance else "separated_surfaces" if lower > tolerance else "unknown"
    containment = []
    if status == "separated_surfaces":
        for a,b in ((first,second),(second,first)):
            p = a.vertices[a.triangles[0][0]]
            containment.append(b.occupancy(p,b.nearest(p)["distance"]))
    if swapped:
        containment.reverse()
    return {"surface_gap":best if complete else None,"lower_bound":lower,"upper_bound":best,
            "status":status,"pairs_visited":visited,"nodes_visited":node_visits,"complete":complete,
            "containment_sample_estimates":containment,"solid_collision_certified":False}
