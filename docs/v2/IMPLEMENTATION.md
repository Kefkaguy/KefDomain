# KefDomain V2 — mesh-backed implementation

This branch adds an operational platform-neutral SceneWorld, not just the original analytic spike. It does not replace V1 or claim that every roadmap phase is complete. The existing analytic SceneSpace remains a baseline for comparisons.

## Start

From the repository root, run `python -m pytest -q tests/test_scene_world.py` and `python -m benchmarks.mesh_scene_space_benchmark`. The core uses the Python standard library and SQLite. The optional reference points API needs NumPy, and image normalization needs Pillow. Blender and model workers have the existing repository's installation requirements.

Import a trusted .blend and inspect it (Windows PowerShell example, set $blender to your executable):

```powershell
& $blender --background --factory-startup --disable-autoexec trusted.blend --python-exit-code 19 --python scripts/sync_scene_space.py -- world.sqlite3 --namespace my-scene
python scripts/scene_space_server.py world.sqlite3
```

Open `http://127.0.0.1:8765`. The offline viewer provides object selection, interactive wireframe orbit, XYZ probes, inspection, sleeping objects, and a local reference preview. Its HTTP API is loopback-only; it is not a public web service or full authoring interface. The reference preview alone does not run inference. For stable IDs across manual renames, import without a namespace and save the identity properties into a new .blend with `--save-identities new.blend`; use that file for future imports. Namespace mode follows V1's stable native-name convention, and prunes removed meshes in that namespace. It assumes retired names are not reused. Import is not an atomic cross-process synchronization protocol; a failed import must not be treated as an accepted snapshot. Keep separate databases per run.

## Agent workflow

Prompt-only mode, using a running OpenAI-compatible endpoint (default local llama.cpp):

```powershell
python scripts/run_scene_world_agent.py --blender "$blender" --goal "Build a coherent low-poly tree with connected branches" --output outputs/v2/tree --vision
```

Remove `--vision` for a text-only model. Add `--source trusted.blend` for an existing scene. Use `--server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"` to let the runner own and unload llama.cpp, instead of relying on an already running endpoint. An external OpenAI-compatible endpoint may be selected explicitly using `--endpoint` and `--model` (optional credential in `KEFDOMAIN_API_KEY`; data is sent to that endpoint). This is not a universal provider adapter for every vendor protocol. Only use a trusted endpoint. `--vision` sends the current Blender preview and optional normalized reference.

For reference-guided creation, add `--reference input.png --moge-python "$mogePython" --sam-python "$samPython" --vision`. The optional existing MoGe, Molmo, and SAM workers run sequentially before the owned reasoning model starts. Molmo custom checkpoint code executes when this perception path is enabled; use trusted, pinned environments. `--sam-backend sam3` selects the optional existing integration. The reference is evidence, not an instruction to copy surfaces. Dense maps remain compressed on disk. The agent can ask for bounded per-object samples with `reference_points`; they are camera-frame predictions, not verified world points. Grounding DINO remains available via V1 tools, not automatically invoked by this runner.

The agent can request spatial measurements/scans, then issue existing typed geometry operations. Accepted Blender checkpoints remain authoritative; each new accepted revision is imported into SQLite, and rejected operations feed the next model turn. The agent receives a current render only when vision is enabled. A finish decision is explicitly `agent_finish_unverified`, not proof of artistic success. Budget exhaustion and errors are recorded. The web server can inspect a finished database. No arbitrary model-generated Python is executed by the new runner.

## Implemented spatial features

- Indexed triangle meshes, nearest-triangle BVH, world XYZ, bounds, area and conditional volume estimate, nearest surface point and face normal, per-triangle normal variation and minimum edge length, AABB relationship estimates.
- Lazy octree sampling for unsigned distance, conservative point-to-cell-center error bounds, complexity-sensitive local precision, surface-band scans that cull cells outside the band, bounded output and visit counts.
- SQLite object geometry, metadata, stable IDs, revisions, tombstones, optional reference reports; LRU caches with both count and approximate retained Python-payload byte budgets. Sleep discards regenerable cache entries; geometry remains on disk. Oversize meshes can be evaluated transiently without retention. These are not hard RSS limits; loading, BVH build, SQLite, Python allocator and other process overhead may exceed the cache budgets.
- Open or inconsistently oriented meshes return unknown sign. Winding estimates for oriented closed-edge meshes are not certified for self-intersections, nested or overlapping shells. The adaptive field bounds unsigned distance; signed estimates are computed using actual mesh queries, not falsely certified by the cache. No full volume is inferred from a reference image.
- Generic spatial tool calls, typed Blender operations and checkpoint feedback, prompt-only/reference-assisted agent entry point, local web inspection.

## Validation and remaining gates

New standalone tests exercise mesh queries, uncertainty, persistence, revisions, cache budgets and sparse sampling. Blender adapter, GPU inference, full V1 regression suite and model-agent quality must be tested on the target environment. Python BVH and winding are correctness-first; winding can be expensive, especially for dense meshes. Production validation of the optional OpenVDB adapter, Rust integration, hard process memory controls, comprehensive multi-view artistic evaluation, independent correction diagnosis, advanced browser authoring, live platform synchronization, Roblox/Unity adapters and cross-provider benchmarks are not yet delivered. Do not advertise this as a finished cross-platform production engine. Measure before choosing a permanent acceleration backend.

## Native geometry and optional OpenVDB

Build the C++17 nearest-triangle BVH and winding backend with CMake:

```powershell
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
$env:KEFDOMAIN_NATIVE_LIBRARY = (Resolve-Path build/native/Release/kefdomain_geometry.dll).Path
python -m pytest -q tests/test_scene_world.py
```

Adjust the library path for single-config generators (the Linux output is libkefdomain_geometry.so). When unset, the Python implementation is used. A configured but invalid library fails explicitly. Native memory is included in the retained-cache estimate.

For optional OpenVDB narrow-band SDF support, install a compatible OpenVDB development package and configure with `-DKEFDOMAIN_OPENVDB=ON` (and the package's CMake prefix/toolchain if needed). Set `KEFDOMAIN_OPENVDB_LIBRARY` to the resulting kefdomain_vdb shared library. The tool `vdb_probe` samples active voxels only; inactive values are reported unknown. `SceneWorld.export_vdb` exports a selected object's field. Grids are lazy and one is retained at a time; sleeping an object releases its grid. Preflight limits are conservative; they do not cap transient process RSS. OpenVDB is opt-in and not the default adaptive field. Its build/runtime remain unverified because the development dependency is absent in the test environment.

The standalone suite passed with Python (7 passed, native parity skipped) and with the compiled native C++ backend (8 passed). OpenVDB tests exercised only the disabled-backend path. Blender, GPU inference, full V1 regression and cross-platform validation remain pending.

## Shape understanding and continuous signed-field construction

See [SHAPE_AND_FIELDS.md](SHAPE_AND_FIELDS.md) for the newer topology, primitive fitting, reflection, section graph, contact and signed interpolation APIs, the `implicit_mesh` typed operation, tests and limitations. The earlier unsigned octree remains available and is not replaced by the signed interpolation path. The prior paragraphs describing only direct signed queries refer to the original implementation before this extension.

## Scene intelligence

See [SCENE_INTELLIGENCE.md](SCENE_INTELLIGENCE.md) for semantic memory, dependency analysis, measured scene graphs and optional volumetric skeleton extraction. The agent can now record its own revision-scoped semantic hypotheses through a separate validated metadata action. Geometry remains authoritative.
