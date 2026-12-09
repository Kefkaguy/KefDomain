# Master-plan alignment and release gates

This is the working roadmap reconciled against the contributor's Universal Spatial AI Engine master development plan (sections 11–25, 37 and 49–51). The repository is KefDomain. The long-term vision is unchanged: model-independent spatial intelligence, deterministic geometry, persistent memory, bounded autonomous correction, consumer-hardware access and controlled research.

## Scope lock: v0.1 first

The release target is an editable low-poly forest planet generated from a user reference image and instruction, with geometry inspection, visual feedback, bounded correction, JSON scene memory, BLEND/GLB exports and a five-scene preliminary benchmark. The maximum is five refinement iterations. No public release or research improvement claim is justified yet.

Generic bench and crate experiments validated reusable mechanisms earlier than the original sequence: spatial grounding, authorized edits, topology changes, managed model switching, tool routing, correction recovery and revision integrity. The multi-step color workflow is implemented and unit-tested but not runtime-verified. These experiments remain useful, but additional generic asset tools, UI, SDK, neural adapters and other integrations are not on the v0.1 critical path.

## Phase 0: feasibility

- Verified: repository, isolated Python, CUDA BF16 inference on RTX 5060 Ti 16 GB, pinned Molmo pointing/segmentation, headless Blender 4.5 LTS, smoke export/reimport, local multimodal llama.cpp structured responses.
- Partial: Molmo numerical depth/normals were not valid on one synthetic fixture; real-image control yielded numbers, not accuracy validation. 4-bit and 8 GB support unverified. Record exact reasoning checkpoint/projector hashes, dependency lock and reproducibility metadata.
- Pending: configurable reasoning provider endpoint/capabilities; The upstream Blender MCP adapter passed read-only tool discovery, scene inspection and image capture. Live Qwen-generated modeling remains pending runtime verification. Restoring this original Phase 0 gate is the immediate priority. Headless Blender remains the verified deterministic backend.

## Phase 1: mathematical foundation

- Verified in narrow fixtures: deterministic terrain, alpine preset, seeded tree variation, raycast surface placement, orientation and spacing, triangle count, basic terrain edge incidence, BLEND/GLB export.
- Missing: ocean geometry, terrain-water classification, coastline-aware scatter, exact unintended intersection detection, degenerate-face/material checks, enforceable geometry budget before release, full planet GLB reimport verification. Distinguish intended trunk/terrain and trunk/crown contact from unintended intersections. Do not assume basic anchor checks establish collision freedom.
- Existing geometry lives in src/planet_spec.py and scripts/generate_forest_planet.py. Extend those modules; do not create duplicate generators solely to match proposed directory names.

## Phase 2: complete reference-driven loop (preset baseline and live MCP agent)

scripts/run_reference_planet.py now reuses the existing planet spec, generator, Molmo review, Blender ray grounding, managed Qwen server and counterbalanced review policy. It takes an image and goal, copies a bounded normalized PNG, hashes both original and copy, gathers uncertain Molmo observations, asks Qwen to produce a validated initial plan, builds a scene, reviews and grounds its render, and attempts one to five reference-directed corrections. A candidate must pass the existing geometry checks and triangle budget; only a consistent preference in both comparison orders can replace the incumbent. All attempted candidates and reports stay isolated.

The first runtime experiment should use a clear forest planet with visible vegetation, no required oceans, no complex buildings and a roughly matching isometric framing. A render from the existing generator can test plumbing but cannot establish generalization. Prefer an independently authored image that the contributor has permission to use. The current implementation uses a single reference view and sparse Molmo points, not calibrated external camera reconstruction, segmentation-based similarity, or an independent human evaluator. A successful run may retain the initial scene if no candidate wins; that is a valid outcome but not proof of improvement.

The initial preset-driven pilot completed with poor resemblance and zero of two accepted revisions. Procedural ocean geometry was added but has not been runtime-tested. These are optional baselines; the primary agent must generate new Blender operations at runtime through the upstream MCP interface. See [Blender MCP integration](blender-mcp-integration.md).

**Immediate gates:** live MCP inspection and screenshots passed; Qwen-generated modeling executed but reference fidelity failed; standalone generic mathematical inspection passed smoke-005. Run the combined Molmo/Qwen/MCP/measurement experiment next, then verify calibrated grounding, safe checkpoints and rollback. The original v0.1 planet remains the acceptance fixture, not a hardcoded asset recipe.

Remaining release gates after MCP integration:
1. Run the reference workflow locally; confirm source integrity, full reports and exports; record failures or no improvement.
2. Finish the missing Phase 1 geometry checks and ocean/coastline features required by the full planet scope. Test against deliberately defective fixtures and intended contact cases.
3. Consolidate the provider and spatial observation interfaces, scene memory, configuration and resource logs. Complete export/reimport verification and bounded recovery. Add standardized reference metrics and evaluate visual correspondence across views where available.
4. Freeze five development reference scenes and independent ground truth; execute the preliminary 25-run benchmark only once the five configurations are defined and comparable. Keep failed runs. Report paired scene outcomes, runtime, peak RAM/VRAM, manual interventions and geometry defects. Do not treat this pilot as a statistically conclusive study.

## Subsequent release roadmap

| Version | Release gate |
| --- | --- |
| v0.0.1 | Repository and feasibility baseline; current repository package version |
| v0.1 | Complete bounded reference-to-planet workflow, geometry validation, JSON history, exports, five-scene pilot |
| v0.2 | Reliable spatial feedback, targeted corrections and persistent scene memory across accepted revisions |
| v0.3 | Research-ready evaluation infrastructure, reproducible configurations, data provenance, independent ground truth |
| v0.4 | Full controlled benchmark and statistical analysis; report positive or negative results |
| v0.5 | Profile and optimize hardware use; validate lower-VRAM and alternative provider configurations |
| v1.0 | Public Blender-focused product, installability, documentation, licensing, usability, bounded security model |
| v1.5 | General 3D modeling expansion: robust extrusion/inset/booleans/subdivision, UVs, materials, constraint solving |
| v2.0 | Spatial developer SDK after interfaces stabilize |
| v3.0 | Independently validated application adapters (Roblox, Unreal, Unity, CAD, etc.) |
| Research branch | Native neural adapters only after evidence justifies the experiment; no universal model-merging claim |

The proposed 30-scene, five-configuration, three-trial benchmark totals 450 runs. Start with the 25-run pilot: A single pass, B iterative general VLM, C general VLM plus procedural tools, D Molmo without procedural tools, E Molmo plus procedural tools. Hold constant reasoning model, references, Blender/render settings, budgets and independent evaluation. Control geometry feedback separately; use held-out independently sourced or generated references to avoid circular evaluation. Quantify failures, uncertainty and effect sizes; no claimed superiority without comparisons.

## Current command

See README for the reference workflow CLI. Local unit tests and Ruff checks must pass after each change; GPU integration requires the contributor's Windows environment. The reported 142 tests passed before the reference integration; new tests are not yet reported as passing.
