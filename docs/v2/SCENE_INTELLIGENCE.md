# V2 Scene and Object Intelligence

## Contracts

The SceneWorld database is the identity authority for accepted geometry. SceneIntelligence appends semantic events to the same SQLite database; independent user, model and import sources never overwrite one another. Supported facts: label, role, material_intent, design_intent, description. Supported directed relations: part_of (child to assembly), depends_on, attached_to, supports (supporter to supported object), aligned_with, adjacent_to, same_assembly. Dependencies are interpreted as dependent to prerequisite; support is reversed for dependency traversal. Cycles in declared dependency relations are rejected. Symmetric proximity relations do not create dependencies.

An observation is scoped to both endpoint revisions. After geometry or metadata changes it becomes stale, not silently accepted. Intent persists across revisions, but never across deleted identities. Unchanged imports do not bump revision. Each assertion records source, scope, revisions, optional subjective confidence and note. Retirement is source-scoped; history is append-only. Conflicting claims remain distinct, not averaged or automatically resolved. Model intent is proposed intent, not user-approved intent. The event count is bounded at 50,000; storage is local per database, not universal cross-project knowledge.

## Tools

- knowledge: paginated active or stale semantic assertions.
- dependencies: transitive prerequisite and affected object IDs, based on current declarations, not verified physics.
- scene_graph: bounded nearest-pair examination (AABB lower bounds and triangle contact), geometric Z relation and possible support heuristic, separate from semantic declarations. World Z up is assumed; arbitrary collision/support is not certified. Up to 32 objects and 128 evaluated pairs.
- object_structure: combines measured dimensions, topology/crease patches, candidate primitive fits, semantic memory and dependencies.
- skeleton: bounded volumetric parity rasterization followed by Lee 3-D thinning, clearance estimates and graph extraction. Two deterministic subvoxel alignments are compared; topology disagreement, fallback components and failures are exposed. Returns endpoints, candidate branches, cycle rank, graph nodes and edges; tool pages nodes and incident edges. This is a resolution-dependent curve-skeleton candidate, not a mathematically exact medial axis or semantic segmentation. Closed consistently oriented edges and vertex links are checked, but arbitrary self-intersections are not certified absent. Open or ambiguous inputs are rejected. Thin geometry may be missed. Requires optional NumPy, SciPy and scikit-image in the host process, not Blender.
- remember: separate agent action with accepted scene revision and both object revisions, source fixed to model. No geometry mutation; HTTP inspector exposes read-only knowledge queries. Trusted host code can record user/import provenance through SceneIntelligence.remember directly.

The inspector has buttons for knowledge, dependencies, skeleton and scene graph reports. They show JSON; no graphical skeleton overlay or semantic editing UI yet. The agent gets a bounded knowledge summary and can request detail before proposing operations. It can inspect dependencies before repair, but this subsystem does not perform automatic repair or move dependent objects. Semantic text is data, not system instructions. The existing typed geometry transaction continues to gate geometry mutations.

## Installation and tests

Use the project's Python 3.11 environment:

```powershell
python -m pip install "numpy>=1.26,<3" "scipy>=1.11,<2" "scikit-image>=0.24,<0.27"
python -m pytest -q tests/test_scene_intelligence.py tests/test_scene_intelligence_integration.py
python -m pytest -q
```

Six new standalone tests passed locally using Python 3.13 with NumPy 2.3.5, SciPy 1.17.0 and scikit-image 0.26.0 (outside the target Python 3.11 environment). Tests cover semantic persistence, independent sources, stale revisions, cycles, retirement and deletion, measured graph separation, capsule endpoints, branching and torus loops, open mesh rejection and bounded work. The local test harness uses a minimal SQLite registry fixture for the semantic tests and the actual shape-analysis/implicit-geometry source for skeleton tests. The full SceneWorld/SpatialTools integration tests are added separately and require the full branch. Full GPU, Blender, target dependency installation and end-to-end semantic reasoning remain unverified.

## Limits

Semantic part naming is supplied by user, importer or reasoning model; geometry does not determine a unique semantic interpretation. The engine is capable of storing and querying inferred parts and relations but does not prove that a model understands them. Graph evidence does not imply support under physical loads. Skeleton topology depends on resolution and sampling; the optional libraries implement thinning, not a universal exact skeleton solver. Cross-platform units/axes and imported semantic data require adapter contracts in future work.
