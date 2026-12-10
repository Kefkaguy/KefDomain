# V1 audit — foundation review

Baseline main commit: 6e209f9e10670c2c54118d2fd30412392a96d35f. This is a targeted source and documentation audit, not a completed execution audit. No runtime results are claimed.

| Existing component | Observed capability | V2 action |
| --- | --- | --- |
| src/spatial_kernel.py | Mesh snapshots, adjacency, deformation, deltas, math helpers | Preserve; use as deterministic baseline |
| src/spatial_registry.py | Typed validated operation and decision schemas | Preserve and extend after interface design |
| src/spatial_blender.py | bpy/BMesh execution, transforms, evaluated meshes, BVH surface queries, booleans | Keep as Blender-specific adapter candidate |
| src/spatial_transaction.py | Candidate workers, hashes, accepted revision pointer, rollback mechanism | Preserve |
| src/spatial_constraints*.py | Constraint checks and candidate scoring | Reuse; document limits |
| src/model_runtime.py | Owned llama.cpp server startup/shutdown | Preserve; extend scheduling later |
| src/live_geometry.py / spatial_inspection.py | Existing measured scene evidence | Use as baseline |
| scripts/run_blender_agent.py | Typed kernel, Python and live MCP execution modes | Do not replace; compare against V2 |
| scripts/moge_geometry.py | MoGe-3 point/depth/normal maps, validity and compressed evidence | Optional reference provider |
| scripts/sam_geometry.py / grounded_sam2.py | SAM 2.1 / optional SAM 3 and Grounding DINO | Optional perception |
| src/molmo_inventory.py | Semantic inventory | Optional perception |
| src/reference_assembly.py / reference_detail.py | Reference assembly and feature construction | Retain as experimental baseline, not core |
| src/art_director.py / visual_audit.py | Revision planning and visual evaluation utilities | Reuse where generalizable |

## Gaps and risks
- V1 has native Blender BVH queries already. Adaptive sampling must be compared against this strong baseline rather than assume speed gains.
- Spatial kernel and typed operation semantics are not yet a unified platform-neutral scene representation.
- Reference estimates are visible-surface evidence, not complete solid geometry. Prior visual failures despite topology/assembly checks motivate separate artistic evaluation.
- The current repository describes sequential inference worker exits; no claim of general memory scheduling or 8 GB VRAM compatibility.
- No established native C++/Rust spatial core, OpenVDB integration, adaptive chunk cache or web UI in the inspected baseline.
- README and newer experimental scripts may describe different maturity levels. Verify runtime and hardware before claiming integration success.

Next: run existing tests and representative Blender experiments locally, record baseline versions and peak resources; use the benchmark specification to decide whether further work is warranted.
