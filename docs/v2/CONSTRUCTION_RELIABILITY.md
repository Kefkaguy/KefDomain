# Construction reliability and performance fixes

This patch incorporates the geometry-contract branch and fixes several problems
identified in the text-only floating-island run. It does not assert that
unfamiliar text-to-3D scenes are solved.

## Changes
- Solid/surface contracts reject invalid planned geometry before publication.
- Certification counts only overlapping AABB candidates against the exact
  predicate budget; the sweep preserves touching boxes and exact intersection checks.
- Certificates are cached by mesh revision, contract kind and pair budget.
- Raw face indices and duplicate face sets are checked on the host before launching Blender.
- Mesh and replace_mesh accept generic profile/sections lofts. Supply a simple XY
  perimeter and increasing Z sections with centers and positive XY scales; the engine
  creates the caps and side topology. No object-specific templates are used.
- Low-poly cylinders and cones permit 3..64 segments; UV spheres require 6..64.
- The worker exports evaluated geometry in the same process. The host verifies
  its digest and synchronizes SQLite directly, avoiding a second Blender startup.
- Completed plans automatically transition to final review, including the last
  allowed construction turn. Rejected review remains a repair or unresolved result.
- Plans can specify world-axis extent dominance and vertical support/contact.
  These are measured layout checks, not physical stability certification.
- The browser's shaded viewport uses a WebGL depth buffer, with an explicitly
  approximate Canvas fallback.
- Reports include per-model-call, worker, synchronization and review timings.

## Remaining limitations
- The model still has to propose good spatial contracts; alignment is extent
  dominance, not arbitrary principal-axis or angular alignment. Support is an
  AABB/actual-contact check, not physics. No complete semantic scene solver exists.
- The profile loft is a bounded horizontal-section operator. Arbitrary curves,
  sweeps, height fields and shape optimization remain future work.
- Exact certification remains bounded by 4096 triangles and 50000 overlapping
  candidates by default. Dense overlapping boxes can still exhaust the budget.
  No native certification BVH is claimed here.
- One disposable Blender worker still runs for each geometry batch. Preview
  rendering, repeated model inference and final multiview review are still costs.
- The viewport still uses a dominant color per object, not full face materials.
  Workbench previews are not production lighting. Camera/lighting authoring
  and persistent-worker architecture are not implemented by this patch.
- Blender, local model quality, GPU runtime, browser and cross-platform behavior
  must be tested on the target machine. The presence of tests is not proof that
  those tests have been executed.

## Regression tests
Run from the repository root:
```powershell
python -m pytest tests/test_geometry_contracts.py tests/test_certification_scaling.py tests/test_procedural_mesh.py tests/test_spatial_layout.py tests/test_scene_sync.py tests/test_spatial_registry.py -q
python -m pytest -q
```
Set KEFDOMAIN_BLENDER to the full Blender executable path to include the Blender
integration tests. Start a new empty workspace run and inspect v2-report.json
for status, timings, repair results and final review.
