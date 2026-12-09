# Forest planet baseline (pre-alpha)

First reusable deterministic generator, independent of Molmo and Qwen. Run from repository root using Blender 4.5 LTS:

    blender --background --factory-startup --python-exit-code 1 --python scripts/generate_forest_planet.py

Optionally pass -- --spec path/to/spec.json with keys seed, radius, subdivisions, relief, tree_count, min_chord. Missing keys use defaults. Default seed 42, radius 3, subdivisions 5, relief 0.055, 70 trees, minimum unit-direction chord 0.20.

The generator creates an editable terrain mesh and individual tree trunks/crowns, raycasts each anchor against actual terrain, aligns trees with local outward face normals, and records geometry provenance in scene_memory.json. It rejects infeasible scatter requests rather than silently changing tree count. Geometry checks cover edge incidence, terrain radius limits, anchor center error, tree orientation and direction spacing. They do not guarantee full tree collision clearance, manifold vertex topology, or GLB round-trip fidelity.

A run is complete only when report.json has both passed=true and completed=true. Unique output directories preserve prior runs. CPU rendering keeps GPU available for perception. The report and scene memory are generated artifacts, not source files. This is not yet reference-image reconstruction: no AI-driven planning, MCP bridge or correction loop is wired in. The bounding-box and multi-view diagnostic remains separate and pending. Target Blender execution and local tests are required before accepting this implementation.
