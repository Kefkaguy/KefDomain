# Blender headless baseline — 2026-12-08

Contributor-provided terminal results; not independently rerun. Blender 4.5.16 LTS, build 3f6797307da5, Windows, Cycles CPU, 512 × 512, 16 samples. Smoke test passed in 4.965 s. Icosphere subdivisions=3: 162 vertices, 320 triangles. Front/side/top/isometric PNG renders completed in 1.22/0.49/0.48/0.48 s respectively. BLEND: 439341 bytes; GLB: 33844 bytes. GLB header validated; reimport not yet tested.

Next: scripts/blender_spatial_fixture.py checks triangle count and world-space bounds after GLB reimport, then generates a separate perspective scene with two cubes and ray-cast ground truth. Fixture records optical-axis depth and Euclidean ray distance separately and camera-frame normals using x right, y down, z forward. Absolute scale cannot be uniquely recovered from RGB alone. This is a diagnostic fixture, not a comprehensive benchmark. The script is not yet executed on target Blender.
