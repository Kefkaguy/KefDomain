"""Bounded voxel curve-skeleton candidates for closed triangle surfaces."""
from collections import defaultdict, deque
from itertools import product
from math import isfinite

from src.shape_analysis import topology


def _skeleton(mesh, resolution, ray_budget, max_nodes, phase):
    """Parity rasterization + Lee thinning; neither semantic nor exact medial axis.

    Voxel resolution is isotropic in world coordinates. Reject open or singular
    inputs and ambiguous scanlines. Self-intersections are not certified absent.
    """
    import numpy as np
    from scipy.ndimage import distance_transform_edt, label, maximum_position
    from skimage.morphology import skeletonize

    if (type(resolution) is not int or not 12 <= resolution <= 80
            or type(ray_budget) is not int or not 1 <= ray_budget <= 8_000_000
            or type(max_nodes) is not int or not 1 <= max_nodes <= 8192):
        raise ValueError("Invalid skeleton budget")
    if len(mesh.triangles) > 150_000:
        raise ValueError("Skeleton triangle budget exceeded")
    topo = topology(mesh, limit=1)
    if not mesh.closed_oriented or topo['noncycle_vertex_links']:
        raise ValueError("Skeleton requires a closed oriented manifold candidate")
    lo, hi = np.asarray(mesh.bounds, dtype=float)
    spacing = float(max(hi-lo)/resolution)
    if not isfinite(spacing) or spacing <= mesh.epsilon:
        raise ValueError("Invalid skeleton extent")
    # Work in local voxel units for numerical stability; leave exterior padding.
    origin = lo-spacing*np.array(phase)
    shape = tuple(int(x) for x in np.ceil((hi-origin)/spacing)+2)
    v = (np.asarray(mesh.vertices)-origin)/spacing
    rows = defaultdict(list)
    visits = 0
    for t in mesh.triangles:
        a, b, c = v[list(t)]
        u, w = b-a, c-a
        det = u[1]*w[2]-u[2]*w[1]
        if abs(det) < 1e-12:
            continue  # rays parallel to the triangle plane
        low = np.maximum(np.ceil(np.minimum.reduce([a,b,c])[1:]).astype(int), 0)
        high = np.minimum(np.floor(np.maximum.reduce([a,b,c])[1:]).astype(int), np.array(shape[1:])-1)
        visits += max(0, int(high[0]-low[0]+1))*max(0, int(high[1]-low[1]+1))
        if visits > ray_budget:
            raise ValueError("Skeleton scanline budget exceeded")
        for y in range(low[0], high[0]+1):
            for z in range(low[1], high[1]+1):
                dy, dz = y-a[1], z-a[2]
                s = (dy*w[2]-dz*w[1])/det
                q = (u[1]*dz-u[2]*dy)/det
                if s >= -1e-10 and q >= -1e-10 and s+q <= 1+1e-10:
                    rows[y,z].append(float(a[0]+s*u[0]+q*w[0]))
    mask = np.zeros(shape, dtype=bool)
    ambiguous = 0
    for (y,z), hits in rows.items():
        unique = []
        for x in sorted(hits):
            if not unique or abs(x-unique[-1]) > 1e-8:
                unique.append(x)
        if len(unique)%2:
            ambiguous += 1
            continue
        for a,b in zip(unique[::2],unique[1::2]):
            start, stop = max(0,int(np.floor(a))+1), min(shape[0],int(np.ceil(b)))
            mask[start:stop,y,z] = True
    if ambiguous:
        raise ValueError(f"Ambiguous parity on {ambiguous} scanlines; skeleton not asserted")
    if not mask.any():
        raise ValueError("No sampled interior; increase resolution or inspect mesh")
    clearance = distance_transform_edt(mask, sampling=spacing)
    # Lee thinning can erase small symmetric components. Retain one maximum
    # clearance voxel for any such component, explicitly flagging the fallback.
    structure = np.ones((3,3,3), dtype=bool)
    components, count = label(mask, structure=structure)
    thin = skeletonize(mask, method='lee').astype(bool)
    fallback = 0
    present = set(int(x) for x in components[thin])
    missing = [i for i in range(1,count+1) if i not in present]
    if len(missing)>max_nodes:
        raise ValueError("Skeleton component budget exceeded")
    if missing:
        for idx in maximum_position(clearance, labels=components, index=missing):
            thin[idx] = True
            fallback += 1
    coords = {tuple(map(int,p)) for p in np.argwhere(thin)}
    if len(coords)>max_nodes:
        raise ValueError("Skeleton node budget exceeded; lower resolution")
    offsets = [d for d in product((-1,0,1),repeat=3) if any(d)]
    graph = {p:set() for p in coords}
    # Remove redundant diagonal shortcuts if a shorter two-step route exists.
    for p in sorted(coords):
        for d in offsets:
            q = tuple(x+y for x,y in zip(p,d))
            if q not in coords or q<=p:
                continue
            if sum(abs(x) for x in d)>1 and any(
                (r:=tuple(x+y for x,y in zip(p,e))) in coords and r!=q
                and sum(abs(x) for x in e)<sum(abs(x) for x in d)
                and max(abs(x-y) for x,y in zip(q,r))<=1
                and sum(abs(x-y) for x,y in zip(q,r))<sum(abs(x) for x in d)
                for e in offsets):
                continue
            graph[p].add(q)
            graph[q].add(p)
    ordered = sorted(coords)
    ids = {p:i for i,p in enumerate(ordered)}
    nodes = [{'id':ids[p], 'point':(origin+spacing*np.array(p)).tolist(),
              'radius_proxy':float(clearance[p]), 'degree':len(graph[p])} for p in ordered]
    edges = [(ids[p],ids[q]) for p in ordered for q in sorted(graph[p]) if p<q]
    # Connected graph count and cycles are useful diagnostics, not topology proof.
    unseen = set(coords)
    n_components = 0
    while unseen:
        stack = deque([unseen.pop()]); n_components += 1
        while stack:
            for q in graph[stack.popleft()]:
                if q in unseen:
                    unseen.remove(q); stack.append(q)
    return {'method':'voxel_parity_lee_thinning','spacing':spacing,'grid_shape':shape,
            'interior_voxels':int(mask.sum()),'interior_components':int(count),
            'fallback_components':fallback,'graph_components':n_components,
            'cycle_rank':len(edges)-len(nodes)+n_components,'nodes':nodes,'edges':edges,
            'endpoints':[n['id'] for n in nodes if n['degree']==1],
            'branch_candidates':[n['id'] for n in nodes if n['degree']>2],
            'scanline_tests':visits,'phase':phase,'solid_validity_certified':False,
            'skeleton_certified':False,'semantic_parts_certified':False}


def skeleton(mesh, resolution=40, ray_budget=4_000_000, max_nodes=2048):
    """Compare two deterministic subvoxel alignments within one total budget.

    Select by component retention, connectedness and geometric extent. Report
    disagreement rather than implying the voxel graph is a certified skeleton.
    """
    if type(ray_budget) is not int or not 2 <= ray_budget <= 8_000_000:
        raise ValueError("Invalid skeleton ray budget")
    candidates, errors = [], []
    phases = ((1.11,1.13,1.17),(1.71,1.27,1.31))
    for phase in phases:
        try:
            candidates.append(_skeleton(mesh,resolution,ray_budget//len(phases),max_nodes,phase))
        except ValueError as exc:
            errors.append(str(exc))
    if not candidates:
        raise ValueError("Skeleton unavailable: "+"; ".join(errors))
    def score(r):
        points = [n['point'] for n in r['nodes']]
        extent = sum((max(a)-min(a))**2 for a in zip(*points))
        return (-r['fallback_components'], -abs(r['graph_components']-r['interior_components']), extent)
    best = max(candidates,key=score)
    summaries = [{k:r[k] for k in ('phase','fallback_components','graph_components','interior_components','cycle_rank')}
                 | {'endpoints':len(r['endpoints']),'branch_candidates':len(r['branch_candidates'])} for r in candidates]
    signatures = {tuple(r[k] for k in ('fallback_components','graph_components','cycle_rank','endpoints','branch_candidates'))
                  for r in summaries}
    return dict(best, alignment_trials=summaries, alignment_errors=errors,
                topology_disagrees=len(signatures)>1 or bool(errors),
                total_scanline_budget=ray_budget)
