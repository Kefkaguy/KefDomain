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

Inspect every proposed script before typing YES. Reject anything that does not match the goal or accesses files/network/preferences. The agent does not export or save the live scene automatically yet; save under a new filename after inspection. The Windows smoke-002 test passed: 11 tools were discovered, get_scene_info returned the default cube, camera and light, and look returned a viewport image. Ruff passed and 162 tests passed in 0.52 s. The live agent's generated-code execution and feedback loop remain unverified.

## Next gates

1. Actual MCP connection and image return — verified on the contributor's local installation.
2. Qwen-generated modeling steps and visual feedback without asset-specific code changes.
3. Integrate pinned Molmo reference and render observations, measured/calibrated Blender spatial evidence, and existing sequential resource scheduler.
4. Add controlled checkpoints, independent mesh/triangle/contact checks, GLB reimport, rollback, and isolated unattended execution.
5. Compare the MCP agent against the existing preset baseline on the same reference; then proceed with the original five-scene pilot and controlled benchmark.

No claim of autonomous reference fidelity, collision clearance, full Molmo integration on the MCP path, or proven general-purpose modeling is made yet.
