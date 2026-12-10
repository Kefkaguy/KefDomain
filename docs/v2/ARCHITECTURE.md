# V2 architecture — proposed contracts

## Authority and representations
User intent defines the goal. Optional reference evidence informs it. The accepted native geometry is authoritative for measured scene facts. A platform-neutral object registry tracks stable ID, type, transform, units, revision, provenance and relationships; future adapters synchronize it with native scene changes. A derived spatial field is a cache/index, not a second authoritative mesh.

Use world XYZ in a documented canonical right-handed coordinate system, with units explicitly stated. Adapters convert native units and axes. Reference camera coordinates require calibrated transforms and explicit scale assumptions before comparison. Open surfaces have no reliable global inside/outside sign; return unsigned distance or unknown rather than fabricate occupancy.

## Interfaces
- Geometry provider: object ID, revision, bounds, nearest point, normal, distance, optional certified signed distance. Mesh provider and native adapter are future work; the spike uses analytic signed-distance providers.
- Scene Space: query a point with requested absolute error, return estimate, bound, sampled cell/depth and occupancy; refine on demand, report if target cannot be met; sleep a region by releasing regenerable cache entries. Sparse samples are keyed by object and octree path. No per-point process.
- Object registry: stable ID independent of display name, versioned geometry, material/semantic attributes and relationships. Replacing geometry invalidates dependent derived evidence. Durable storage and multi-object scene queries are future work.
- Complexity: numerical curvature/normal variation, feature scale, approximation error, semantic importance and uncertainty are separate fields. Reference uncertainty is not cured by sampling more densely. Test whether complexity-aware allocation improves results over tolerance-only refinement before committing.
- Reasoning provider: structured tool calls with bounded payloads and capability discovery; no model-specific dependencies in spatial core.
- Execution adapter: typed operations, inspect, snapshot, candidate execution, validate, commit/rollback, render. Reuse V1 registry and transaction mechanisms. Blender first; future adapters can reject unsupported operations.
- Perception provider: normalized evidence reports with source, frame, validity and uncertainty. Reference points are optional geometric guidance; no automatic mesh generation from every pixel.
- Resource scheduler: separate spatial cache budget from inference residency; future byte/RSS and VRAM limits, eviction, worker handoff and cancellation. Count limits in the spike are not byte limits.
- Verification: independent geometry constraints and render-based critique; use localized repair with dependency invalidation and bounded retries.

## Spike behavior
The root is a finite cube. Each query samples the center of successive implicit octree cells; a certified 1-Lipschitz signed-distance oracle implies an absolute error bound equal to the maximum point-to-center distance (half-diagonal). The cell is refined until the bound meets the requested tolerance or the maximum depth is reached. Only visited cells are cached; LRU eviction bounds their count. Exact direct queries remain the reference baseline. Occupancy is unknown when the interval straddles zero. Cache eviction is the initial sleeping mechanism; disk paging, native mesh support, complexity-driven preallocation, adaptive SDF interpolation and persistence are explicitly deferred.

This approach may be slower than a direct BVH query for isolated measurements. It must demonstrate value for coherent repeated queries, memory-bounded sampling or agent performance before scaling.
