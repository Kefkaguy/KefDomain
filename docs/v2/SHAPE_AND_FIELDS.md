# V2 mathematical shape intelligence and adaptive signed fields

## Implemented

The platform-neutral engine now exposes these measured spatial tools through SceneWorld, SpatialTools, the V2 modeling agent and the local inspection HTTP API:

- topology: edge-connected components, crease-based surface patches with area/centroid/normal/bounds, boundary and nonmanifold edges, vertex-link cycles, unused vertices, Euler characteristic. Patches are not automatically semantic parts.
- shape_fit: area-weighted surface covariance/PCA, plane, box, sphere and cylinder fit candidates, normalized sampled residuals, reflection symmetry candidates. Fits are hypotheses; sampling is deterministic but not proof. NumPy is required.
- section_graph: plane-mesh intersection components and approximate links between successive sections, branch candidates, center and radius proxies. This is not a certified medial-axis skeleton.
- contact: actual triangle-to-triangle surface distance, including crossing edges and coplanar proximity; explicit pair budget and lower/upper bounds if interrupted; containment sample estimates separate from boundary contact. This does not certify solid collision or self-intersection.
- signed_probe: continuous multilevel trilinear interpolation of a signed field; dyadic sample reuse and LRU caching; blending between levels avoids discontinuities in valid continuous fields. The signed cache shares the existing estimated cell-count and byte budgets, is keyed by object revision and discarded when the object sleeps or the mesh is evicted.

For a true analytic 1-Lipschitz SDF, the interpolated value's conservative absolute error bound is the weighted distance from the query point to the sampled corners (up to floating-point rounding). Refine and blend until the requested tolerance is achieved; use direct evaluation at the depth limit or outside the root. Mesh-derived signs depend on closed consistently oriented edges, manifold vertex links and winding. Open/nonmanifold or sampled ambiguous signs return unknown. This does not certify that an arbitrary closed mesh is an embedded solid: self-intersections, intersecting shells, orientations and near-surface numerical precision remain limitations. For mesh-derived fields, error bounds are conditional on valid solid input, not certified.

## Constructive geometry

The typed operation `implicit_mesh` takes a bounded list of 1–32 nodes; each operand refers to a zero-based earlier node, and the final node is the result. All nodes must contribute. Supported primitives: sphere, box, capsule, cylinder, torus. Operators: union (min), intersection (max), difference (max(a,-b)), offset, and an evaluated existing mesh source (conditional sign). Composed fields preserve the zero set and sign convention, but are not generally exact Euclidean signed distances.

Example operation (world coordinates):

```json
{
  "op": "implicit_mesh",
  "params": {
    "id": "Branch",
    "depth": 4,
    "nodes": [
      {"kind": "capsule", "a": [0,0,0], "b": [0,0,2], "radius": 0.25},
      {"kind": "capsule", "a": [0,0,1], "b": [1,0,2], "radius": 0.2},
      {"kind": "union", "left": 0, "right": 1}
    ]
  }
}
```

Extraction culls octree cells using the 1-Lipschitz bound; intersected regions are meshed at a common finest depth (2–7, default 4) with shared edge intersections and consistent tetrahedral subdivisions. It rejects exhausted budgets, empty surfaces and open/inconsistent edge topology. Output is resolution-dependent: thin subcell features can be missed; closed-edge checks are not proof against every self-intersection or singularity. It is not an adaptive-LOD triangulator. The existing polygonal/primitive operations are better for many crisp low-poly shapes. CSG evaluation is deterministic and does not depend on the reference image or a language model.

The Blender worker creates an editable mesh within the existing typed transaction, respecting identity retirement, protection, numeric and vertex/face limits, and rollback on rejection. Sources are preserved. There is no arbitrary model-generated code or unreviewed change to accepted geometry.

## Regression correction

The previous Python BVH consumed a generator twice in bounds(), leaving the maximum bound empty on internal tree nodes. It failed for more than eight triangles. Bounds now materializes axes once; tested against extracted multi-thousand-triangle meshes.

## Validation

Standalone tests in tests/test_shape_fields.py (13 passed locally) cover interpolation error bounds on 200 random coordinates, continuity across cell/root boundaries, all five analytic primitives, three Boolean operations, closed-edge topology, manifold links on the fixtures, sphere volume, BVH, shape fitting, reflection, section graph, contact and budgets. A connected three-capsule branch fixture was also run locally and produced one branching candidate; tests/test_shape_branching.py records that check. Core source blob hashes match the local tested source files. The new integration tests exercise registry schema and SceneWorld cache/revision behavior; run them on the checked-out branch.

```powershell
python -m pytest -q tests/test_shape_fields.py tests/test_shape_branching.py tests/test_shape_world_integration.py
python -m pytest -q
```

The original Python BVH backend was used for these local tests. New native parity, Blender worker execution, full V1 regression, OpenVDB build/runtime, real AI-generated geometry and semantic/artist validation remain acceptance gates. The local execution environment cannot resolve GitHub for cloning the complete branch. This change implements the missing core capabilities, but does not prove general semantic object understanding, robust certification of arbitrary solids, or production readiness.
