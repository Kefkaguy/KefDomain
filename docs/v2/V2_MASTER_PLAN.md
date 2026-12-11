# KefDomain V2 — master plan

Status: the spatial foundation is merged. Construction and platform work is tracked
below. See [the implementation guide](IMPLEMENTATION.md) for commands and current
interfaces.

| Area | Current implementation | Open verification and development |
| --- | --- | --- |
| Spatial geometry | Revisioned scene registry, adaptive unsigned and signed fields, geometry analysis, native C++, OpenVDB and compressed unsigned pages | Large scenes, thin features, arbitrary-solid validity and release resource limits |
| Construction | Persistent task plans, scoped transactions, measured checks, identity resolution and in-place mesh repair | Reliable completion across held-out prompts with a controlled direct-loop baseline |
| Correction and art | Geometry gates, four independent viewpoints, reviewer endpoint, and targeted review-driven task reopening | Independent model/human benchmarks, broader automatic fault localization and robust multi-part repair |
| Reference and providers | Optional multi-image vision, primary-image perception hooks, local and OpenAI-compatible reasoning, separate reviewer | Multi-reference geometric alignment, hidden-structure inference, MoGe/Molmo/SAM end-to-end quality and more provider protocols |
| Resource management | Native/cache accounting, disk page budgets, consumer model profile, sampled VRAM/RAM and a between-turn RAM reserve | Hard process limits, automatic residency, scheduling and measured behavior on large scenes |
| Workspace | Local shaded inspector, overlays, goals, reference uploads, progress and checkpoint-based continuation | Interactive direct geometry tools and broader authoring and accessibility validation |
| Platforms | Blender execution, canonical mesh snapshots, Unity snapshot importer and GLB exchange | Live bidirectional engine adapters, import tests in supported editors, platform-specific editing and synchronization |

## Objective
Build model-independent, platform-independent spatial intelligence infrastructure: AI agents understand, construct, manipulate and verify editable 3D environments through mathematical tools. The user's instruction is authoritative. Reference images are optional evidence/inspiration, never a mandatory reconstruction target. Blender is the first adapter; Roblox Studio, Unity, Unreal, Godot and CAD are future targets. Qwen is the first reasoning provider, not a core dependency.

## Scope and ordered gates
0. Audit V1 and establish reproducible baselines. Preserve existing behavior.
1. Validate a standalone Scene Space: sparse, lazy spatial sampling; bounded cache; sleeping/waking regions; explicit error bounds. The analytic fixture and direct-query control remain available as a baseline.
2. Add actual mesh-backed queries and a Blender adapter. Compare against existing Blender BVH, uniform samples and adaptive samples. Establish persistent object IDs, transform conventions, geometry revisions, invalidation, explicit unknown state for open/ambiguous surfaces, and memory accounting.
3. Integrate typed geometry operations, constraints, transactional candidate validation and rollback. Test an AI agent with and without adaptive access on the same tasks, model and budgets. If the field adds no measurable value, revise or remove it.
4. Add optional Reference Space: Molmo semantic inventory, SAM 2.1 masks (Grounding DINO fallback; SAM 3 optional), MoGe-3 Giant estimated depth/points/normals. Keep observations, estimates and hypotheses distinct. Use reference evidence to guide construction; infer hidden structure explicitly, not by extruding masks. Support prompt-only and existing-scene workflows.
5. Add selective correction and artistic review. Render multiple viewpoints; identify root cause; preserve accepted geometry; use visual-capable reasoning or a vision provider. Limit retries and report unmet goals.
6. Profile actual RAM, VRAM, latency and quality; compare C++/OpenVDB, existing compiled BVHs, and Python implementations. Use Rust/CUDA only when justified. Extend existing sequential model handoff to budget-aware warm/offloaded/unloaded workers. Pausing does not free allocations.
7. Web UI: local API, interactive 3D viewport (e.g. Three.js/glTF), optional reference upload, object inspection, spatial sampling overlays, approval and correction history. Do not expose arbitrary execution to the network.
8. Cross-platform adapters and model providers: canonical units/axes, stable object identities, capabilities negotiation, revisions, explicit unsupported operations; preserve native semantics rather than promise lossless conversion. Evaluate OpenUSD and glTF as interchange, not as a replacement for the internal scene model.

## Guardrails
- No reference-specific templates required by the core; no unbounded grids or all-model residency.
- Sampling density, measurement accuracy, reference uncertainty, and polygon density are independent.
- Mathematical validity is not artistic fidelity. No claim of understanding hidden surfaces from one image.
- Native acceleration and OpenVDB are candidates gated by benchmarks, not preselected requirements.
- No broad refactor or dependencies until the experiments justify them.
- Record failures, resource costs, versions, seeds and baseline comparisons.

See ARCHITECTURE.md, V1_AUDIT.md and BENCHMARK_SPEC.md. The spike in src/scene_space.py is deliberately not an agent or production geometry engine.
