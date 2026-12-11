# KefDomain V2 — mesh-backed implementation

This branch adds an operational platform-neutral SceneWorld, not just the original analytic spike. It does not replace V1 or claim that every roadmap phase is complete. The existing analytic SceneSpace remains a baseline for comparisons.

## Start

From the repository root, run `python -m pytest -q tests/test_scene_world.py` and `python -m benchmarks.mesh_scene_space_benchmark`. The core uses the Python standard library and SQLite. The optional reference points API needs NumPy, and image normalization needs Pillow. Blender and model workers have the existing repository's installation requirements.

Import a trusted .blend and inspect it (Windows PowerShell example, set $blender to your executable):

```powershell
& $blender --background --factory-startup --disable-autoexec trusted.blend --python-exit-code 19 --python scripts/sync_scene_space.py -- world.sqlite3 --namespace my-scene
python scripts/scene_space_server.py world.sqlite3
```

Open `http://127.0.0.1:8765`. The loopback workspace provides selection, shaded and wireframe orbit, XYZ probes, and object inspection. Start it with a jobs directory to enable prompt submission and reference upload. For stable IDs across manual renames, import without a namespace and save the identity properties into a new .blend with `--save-identities new.blend`; use that file for future imports. Namespace mode follows V1's stable native-name convention, and prunes removed meshes in that namespace. It assumes retired names are not reused. Each snapshot imports in one SQLite transaction. Keep separate databases per run.

## Agent workflow

See [Geometry contracts](GEOMETRY_CONTRACTS.md) for the solid/surface policy,
pre-publication validation, certification scope, checkpoint states and repair tools.

The runner decomposes the goal into ordered construction tasks, records the plan in
`construction-plan.json`, and checks each task after accepted geometry changes. Tasks
can require visible meshes, closed outward winding, assigned materials, and measured
surface contact. Tool calls can use displayed names or persistent scene IDs. Use
`--direct` for the unplanned baseline or `--plan` to supply a saved task proposal.

With `--vision`, the runner renders front, rear, side, and top views and sends them to a
separate review request. Configure a different model with `--review-endpoint` and
`--review-model`. Without these flags the reviewer uses the construction endpoint
and model with its own prompt. The review can reopen affected tasks. Geometry scopes
preserve other objects during those repairs. A turn limit or unresolved review is
reported in `v2-report.json`.

The owned local server defaults to `--server-profile consumer` to load the 35B Qwen
checkpoint on the verified 16 GB GPU. Set `--server-profile compatible` for older
llama.cpp builds without the tuning flags. The runner supports up to three optional
images via `--reference` and `--extra-reference`. MoGe, Molmo and SAM use the primary
reference. Install the `telemetry` extra to enable `--telemetry` or
`--min-free-ram-mib`. The RAM reserve is checked between model turns.

Prompt-only mode, using a running OpenAI-compatible endpoint (default local llama.cpp):

```powershell
python scripts/run_scene_world_agent.py --blender "$blender" --goal "Build a coherent low-poly tree with connected branches" --output outputs/v2/tree --vision
```

Remove `--vision` for a text-only model. Add `--source trusted.blend` for an existing scene. Use `--server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"` to let the runner own and unload llama.cpp, instead of relying on an already running endpoint. An external OpenAI-compatible endpoint may be selected explicitly using `--endpoint` and `--model` (optional credential in `KEFDOMAIN_API_KEY`; data is sent to that endpoint). This is not a universal provider adapter for every vendor protocol. Only use a trusted endpoint. `--vision` sends the current Blender preview and optional normalized reference.

For reference-guided creation, add `--reference input.png --moge-python "$mogePython" --sam-python "$samPython" --vision`. The optional existing MoGe, Molmo, and SAM workers run sequentially before the owned reasoning model starts. Molmo custom checkpoint code executes when this perception path is enabled; use trusted, pinned environments. `--sam-backend sam3` selects the optional existing integration. The reference is evidence, not an instruction to copy surfaces. Dense maps remain compressed on disk. The agent can ask for bounded per-object samples with `reference_points`; they are camera-frame predictions, not verified world points. Grounding DINO remains available via V1 tools, not automatically invoked by this runner.

The agent requests spatial measurements and issues typed geometry operations. Accepted Blender checkpoints remain authoritative. SQLite imports each accepted revision atomically, and rejected operations feed the next model turn. Vision passes the current render to the agent. Without visual review, a finish decision is recorded as `agent_finish_unverified`. Budget exhaustion and errors are recorded. The workspace can inspect the live or finished database.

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

## Workspace, compressed pages and interchange

The local browser workspace shows shaded geometry, per-object color, wireframe, XYZ
probes, the skeleton and spatial-sample overlays, relationship measurements, and
construction progress. Run the following against a construction database:

```powershell
python scripts/scene_space_server.py outputs/island/scene-space.sqlite3 --runs outputs/workspace-jobs --blender "$blender"
```

The workspace can submit a goal and optional PNG/JPEG to the local model, or use a
selected accepted revision as the source of a new run. The server verifies checkpoint
ancestry and hashes before using an earlier revision. Add `--server-exe` and
`--server-model` to have it start and stop the local model per job.

The workspace defaults to 40 model turns and 40 Blender calls per job. Set
`--turns` and `--worker-calls` separately on the workspace server to change
them. Initialization consumes a Blender call. Queries, rejected proposals and
repairs can consume model turns without creating a revision. The standalone
runner still defaults to 24 of each. Both paths retain the one-hour time limit
unless the standalone runner receives a different `--seconds` value.

When a run stops, open its `v2-report.json`. The `unfinished` field identifies
the active task, remaining task count and most recent rejection when available.
The numbered feedback files contain the measurements. An offline workspace
means the browser could not reach the local server. A completed run can still
be inspected by starting the workspace with that run's `scene-space.sqlite3`.

### Joint and opening regression

Use a `span` on a task to fit a straight member between two parent meshes.
The planner can also provide a one-element `span` array inside `create.params`
for a new box or cylinder. The following rule attaches the lower end near the
positive X side of the body and the upper end to the deck underside.

```json
{
  "object": "Brace",
  "start": "Body",
  "end": "Deck",
  "start_at": [1, 0.5, 0.77],
  "end_at": [0.945, 0.5, 0],
  "tolerance": 0.001
}
```

Seeds are normalized coordinates in each parent's world bounding box. The
worker projects them onto the respective surfaces and fits the member's local
Z axis between those points while preserving its explicit cross section.
For a new box or cylinder without a scale, the default width and depth are
10% of the measured span length. Specify scale to override this. Tolerance
defaults to 0.001 scene units. The worker checks the centerline against both
parents and checks both surface contacts before publishing. These checks do
not guarantee clearance of the full member, load capacity or stability.
Other declared contacts are also checked as soon as both objects exist in a
batch involving either object. An ordering dependency alone never implies a joint.

For an opening, use an edit task on the existing wall with `cut_loft`. Supply
`target`, a simple local XY `profile`, increasing Z `sections` and an optional
world transform. Set `surface_snap` to true to translate the cutter along its
local Z axis until its world bounding-box center lies on the nearest wall.
When the field is omitted, the worker only snaps a missed opening whose center
is within one cutter depth of the wall. Use false to require the exact position.
Feedback records cutter translation and removed volume for each accepted cut.
The worker removes the temporary operand and rejects a cut that misses the
surface or leaves the target volume unchanged. The general `boolean` operation
continues to keep its source.

To reproduce the 43-object example without a model, choose a fresh output
directory and set `$blender` to the Blender executable.

```powershell
New-Item -ItemType Directory -Force outputs
python benchmarks/watchtower_plan.py outputs/watchtower-plan.json
python scripts/run_scene_world_agent.py --goal "Connected watchtower" --plan outputs/watchtower-plan.json --output outputs/tower-example --blender "$blender" --skip-review
python scripts/scene_space_server.py outputs/tower-example/scene-space.sqlite3 --port 8767
```

Expect 14 accepted revisions and `geometry_state=milestones_verified`. The
`agent_finish_unverified` status records that the visual model review was skipped.

The runner and workspace use compressed SQLite pages for sleeping unsigned samples.
`--page-mib` sets the compressed payload budget. Queries load matching revisions back
into the existing bounded cache. Preload a page with the `prefetch` spatial tool.
Signed-field and OpenVDB caches remain separate.

```powershell
python scripts/export_scene_snapshot.py outputs/island/scene-space.sqlite3 outputs/island.glb
python scripts/export_scene_snapshot.py outputs/island/scene-space.sqlite3 outputs/island.kefscene
```

GLB exports static geometry with object IDs and revisions in node metadata. Roblox
Studio imports GLB through its model importer. For Unity's own snapshot format, copy
`adapters/unity/KefDomainSnapshotImporter.cs` into the project's `Assets/Editor`
folder, then copy the generated `.kefscene` into `Assets`. Unity imports one child
object and mesh asset per exported object. Both paths currently carry one display
color per object. The JSON exporter also supports explicit axis and unit conventions
for integration with other adapters.
