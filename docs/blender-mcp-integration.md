# Blender MCP integration — restored Phase 0 gate

The original plan required integrating Blender MCP after headless Blender feasibility. We deferred that step and over-specialized the procedural planet path. The reference pilot completed, but retained the initial dry planet and accepted zero of two corrections. The coastal generator is retained as an optional deterministic baseline, not the architecture for arbitrary objects.

## Current integration

KefDomain launches the upstream third-party MCP for Blender server (https://github.com/ahujasid/mcp-for-blender), pinned to PyPI release 2.5.2, using uvx and a separate Python 3.11 environment. The local client uses MCP SDK 1.29.1. We do not vendor or rewrite the server; the server release is GPL-3.0-or-later and its licensing must be reviewed for distribution. The existing headless workers remain useful for deterministic validation, synthetic data, and benchmarks.

scripts/blender_mcp_smoke.py connects through MCP stdio, discovers actual tool schemas, obtains scene information and captures a view. It makes no model-generated writes. scripts/run_blender_agent.py uses the existing managed llama.cpp runtime and Qwen multimodal structured response helper to generate Blender Python at runtime. Each step receives the reference, live image, scene summary and previous execution result. The code is sent to the upstream execute_blender_code tool rather than a planet-specific generator. The caller chooses a step bound; responses, code, tool results and images are saved. A finish decision is the model's judgment, not a verified reconstruction.

The first live test requires a new unsaved empty scene. Save unrelated work first and close other Blender MCP sessions. The agent defaults to explicit per-code-call approval; use the normal mode on a personal computer. The optional unattended mode is only for an externally OS-isolated disposable environment with no sensitive files, credentials, network access or shared host directories, except carefully scoped test inputs and outputs. The flag does not create that isolation. Upstream safe mode is enabled but is not a security sandbox. Do not expose the addon socket to the network. The client disables MCP telemetry and does not call external asset or paid generation tools. Keep optional external integrations and telemetry consent disabled in Blender.

## Windows setup

From the repository:
```powershell
git pull --ff-only origin main
uv pip install --python .\.venv\Scripts\python.exe "mcp==1.29.1"
$uvx = (Get-Command uvx -ErrorAction Stop).Source
$env:DISABLE_TELEMETRY = "true"
$env:BLENDER_MCP_SAFE_MODE = "1"
& $uvx --python 3.11 "mcp-for-blender==2.5.2" install-addon
```

Open Blender. Enable Interface: MCP for Blender in Edit > Preferences > Add-ons. Press N in the 3D viewport, open MCP for Blender, and start its server if needed. Use localhost and port 9876, not remote access. Open a fresh General scene, save any previous work, select all objects in Object Mode and delete them for the agent test. Keep the viewport visible. No separate MCP client or manual uvx server needs to run; KefDomain launches its own stdio process.

```powershell
.\.venv\Scripts\python.exe scripts/blender_mcp_smoke.py --uvx "$uvx" --output outputs/mcp/smoke-001
```

After the smoke test passes, stop any existing llama-server and use the local image:
```powershell
.\.venv\Scripts\python.exe scripts/run_blender_agent.py --reference "$reference" --goal "Recreate the visible low-poly miniature Earth with blue oceans, raised tan and green continents and varied trees, as editable geometry. Work incrementally." --uvx "$uvx" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --steps 5 --output outputs/mcp/planet-001
```

Inspect every proposed script before typing YES. Reject anything that does not match the goal or accesses files/network/preferences. The agent does not export or save the live scene automatically yet; save under a new filename after inspection. The Windows smoke-002 test passed: 11 tools were discovered, get_scene_info returned the default cube, camera and light, and look returned a viewport image. Ruff passed and 162 tests passed in 0.52 s. The subsequent live planet-001 run verified Qwen-generated code execution and error feedback, but failed the asset reconstruction objective. See the detailed experiment below.

## Next gates

1. Actual MCP connection and image return — verified on the contributor's local installation.
2. Qwen-generated modeling steps and visual feedback without asset-specific code changes.
3. Integrate pinned Molmo reference and render observations, measured/calibrated Blender spatial evidence, and existing sequential resource scheduler.
4. Add controlled checkpoints, independent mesh/triangle/contact checks, GLB reimport, rollback, and isolated unattended execution.
5. Compare the MCP agent against the existing preset baseline on the same reference; then proceed with the original five-scene pilot and controlled benchmark.

No claim of autonomous reference fidelity, collision clearance, full Molmo integration on the MCP path, or proven general-purpose modeling is made yet.


## First live Qwen-only reference experiment (planet-001)

Five decisions were approved by the contributor. Four Python calls completed without an exception; one failed because BMFace.calc_normal does not exist. The model created one ocean sphere, displaced its vertices, and twice tried to place vegetation. Both tree attempts produced zero trees; the final attempt reported zero land faces. Material-slot clearing after setting polygon indices is a likely cause of the lost assignments; the original run did not measure the face histogram, so the exact cause is not independently proven. Repeated displacement of shared vertices and modification of the partially changed sphere are also visible in the generated code. The final viewport showed a tiny, dark, spiky sphere, not the intended reference. The server shut down. No final reconstruction, topology validity, collision clearance or autonomous improvement was demonstrated.

## Spatial feedback experiment (next gate)

The same live agent now optionally enables a general measurement and Molmo feedback path with --spatial-feedback --trust-remote-code. The earlier Qwen-only path remains the default. The fixed measurement tool inspects arbitrary base meshes, face material counts, material colors, edge incidence, zero-area faces, world bounds, mesh fingerprints, and triangle counts. Before/after snapshots and deltas are recorded in each step, including partially modified states after execution errors. A no-change mesh result is flagged rather than assumed to be an improvement. Camera or light changes may legitimately leave base meshes unchanged.

The viewport is centered on visible mesh bounds with solid studio lighting and diffuse material color for more useful inspection. It is not a render or calibrated camera. The pinned Molmo worker receives the reference and later viewport images, returns a caption and sparse estimated image points, and releases GPU memory before Qwen starts. The model sees compact observations from both images, measured scene data and previous execution results. Final measurements and a final Molmo observation are saved; the final observation is not a new correction turn. The runner records actual viewport-feedback turns. The enhanced mode uses an 8192-token llama.cpp context (baseline 4096) and repeatedly starts/stops the owned server; local performance and compatibility are unverified.

First test the measurement code against the failed scene before resetting it:

```powershell
.\.venv\Scripts\python.exe scripts/blender_mcp_smoke.py --uvx "$uvx" --measure --frame --output outputs/mcp/smoke-003
```

Inspect geometry.json and view.png. Then save or discard the failed scene, create a new unsaved empty scene, and run the same reference and goal with the same five-step limit and the additional flags:

```powershell
.\.venv\Scripts\python.exe scripts/run_blender_agent.py --reference "$reference" --goal "Recreate the reference image as an editable low-poly miniature Earth, including blue oceans, raised sandy and green continents, varied trees, and attractive studio lighting. Work incrementally and inspect your results." --uvx "$uvx" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --steps 5 --spatial-feedback --trust-remote-code --output outputs/mcp/planet-002
```

This is an integration/engineering comparison, not an isolated Molmo ablation: the enhanced condition also changes the prompt, context size, viewport and measurement feedback. A later controlled study must hold those constant and vary one component at a time. The fixed measurement path passed smoke-005 with safe mode enabled; it measures base meshes, not evaluated modifiers, and does not establish collision clearance, semantic correctness, point-to-mesh grounding, automatic rollback, rendered fidelity or export integrity. Manual approval remains required on the host.

### Mathematical inspection smoke-005

The contributor reported a successful geometry.json after moving hashing and sorting to the host. Earth_Base has 482 vertices, 992 edges, 512 faces and 960 triangles. All 512 faces use Ocean; Sand and Grass have zero assigned faces. Boundary edges, edges with more than two incident faces, loose edges, zero-area faces, nonfinite vertices and invalid material indices all count zero. Euler characteristic is 2. These measurements confirm the material assignment failure, not its exact causal mechanism, and do not prove shape fidelity or freedom from self-intersections. The host returned SHA-256 6b97ed8793b00ed7be6c107c889a2f482c95ac4fb448456d8c00acac9c795a94. Viewport image quality has not been independently inspected for this smoke run. Next: run planet-002 with spatial feedback in a fresh empty scene. Post-fix lint/test and exact-package static preflight output were not supplied.
