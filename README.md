# KefDomain

**An experimental local spatial intelligence framework for AI-directed 3D modeling, perception, and geometric verification.**

KefDomain investigates whether a reasoning model, specialized visual perception, and a deterministic 3D engine can cooperate to construct editable scenes, inspect their geometry, and correct their own mistakes. The long-term objective is a general-purpose, model-independent spatial agent, rather than a collection of asset-specific generators.

**Status:** Research prototype / pre-alpha (v0.0.1; v0.1 not released). **Current priority: complete the originally planned Blender MCP integration and reference-driven autonomous modeling loop.** See the [master-plan roadmap](docs/master-plan-roadmap.md) for scope and release gates. The Qwen–Blender modeling loop is working locally. A staged Molmo → Blender → Qwen inspection has now completed end to end, with two of three targets grounded and the third explicitly unresolved. The first perception-grounded object resize, unresolved-target rejection, automatically managed single-command model handoff, and grounded mesh bevel also passed.

## Architecture

```mermaid
flowchart TD
    U[User goal or reference image] --> K[KefDomain orchestration and scene memory]
    K --> Q[Qwen: visual reasoning and planning]
    Q --> V[Validate structured scene plan or edit]
    V --> T[Blender MCP: live modeling and inspection]
    T --> B[Blender: geometry, rendering and export]
    V --> D[Optional deterministic geometry tools]
    D --> B
    B --> R[Rendered views and measured geometry]
    R --> Q
    R --> M[Molmo 3: image-space localization]
    M --> G[Blender raycasting: object IDs and world coordinates]
    G --> K
    R --> K
```

The diagram shows the intended combined architecture. The Qwen–Blender modeling loop and the staged Molmo → Blender → Qwen inspection path have both completed local experiments. A staged single-object grounded edit has also succeeded. Sequential model lifecycle management and a grounded bevel have been demonstrated. Bounded dynamic tool selection and manually resumed validation-feedback recovery have succeeded on the crate fixture; iterative cross-model correction and external reference reconstruction remain research goals.

| Component | Responsibility |
| --- | --- |
| Qwen (local llama.cpp server, reported Qwen4) | Interpret rendered images, propose creative decisions, design object assemblies, and reason about measured geometry |
| Molmo 3 4B | Localize visible features and produce specialized visual observations |
| Blender 4.5 LTS | Execute geometry operations, render calibrated views, measure scene geometry, resolve image pixels to mesh intersections, and export editable assets |
| KefDomain | Validate structured plans, dispatch allowlisted operations, maintain scene IDs and experiment records, and manage candidate revisions |

Blender is authoritative for geometry it can measure. AI-generated captions, point selections, semantic labels and aesthetic judgments remain hypotheses until checked. Headless Blender remains the verified deterministic backend and research baseline. The live Blender MCP bridge passed the read-only integration smoke test; it is the primary route for general autonomous modeling.

## Current development gate: Blender MCP

The original plan requires an AI that operates Blender, not a preset-only asset generator. The preset-based planet experiments remain optional baselines. We now reuse the upstream [MCP for Blender](https://github.com/ahujasid/mcp-for-blender) package (pinned release 2.5.2) instead of manually implementing each asset feature. KefDomain owns the local MCP client, bounded model decisions, validation, resource scheduling and evidence history.

**Setup and first smoke test (Windows):**

```powershell
uv pip install --python .\.venv\Scripts\python.exe "mcp==1.29.1"
$uvx = (Get-Command uvx -ErrorAction Stop).Source
$env:DISABLE_TELEMETRY = "true"
$env:BLENDER_MCP_SAFE_MODE = "1"
& $uvx --python 3.11 "mcp-for-blender==2.5.2" install-addon
```

Enable the addon in Blender, start its loopback server on port 9876, and keep a visible test viewport open.

```powershell
.\.venv\Scripts\python.exe scripts/blender_mcp_smoke.py --uvx "$uvx" --output outputs/mcp/smoke-001
```

See [Blender MCP integration and live agent instructions](docs/blender-mcp-integration.md) for the next reference-driven modeling command, safety boundaries and acceptance gates. The new agent uses approval by default; unattended generated code requires external OS isolation. The smoke-002 runtime test discovered 11 tools, inspected the default cube scene, and captured a viewport image using look. Model-generated writes subsequently ran in planet-001, but the reference reconstruction failed. The enhanced --spatial-feedback path now integrates generic measured geometry and pinned Molmo reference/viewport observations; test it locally before further expansion. Controlled checkpoints, calibrated grounding, collision checks and export/reimport remain pending—not more object-specific generators.

## What we have accomplished

| Milestone | Status | Evidence |
| --- | --- | --- |
| Local GPU environment | Verified | CUDA FP32 and BF16 smoke tests passed |
| Molmo inference | Verified | Pinned model loaded locally; pointing and segmentation exercised |
| Headless Blender | Verified | Mesh creation, rendering, geometric checks and GLB export |
| Upstream Blender MCP bridge | Read-only smoke test verified | 11 tools discovered; default cube scene inspected; viewport image returned by look |
| Qwen-driven live MCP modeling loop | Execution verified; reconstruction failed | 4/5 calls without exceptions, one final mesh, no trees; five-step limit reached |
| Live Molmo and mathematical feedback | Implemented, runtime test pending | Generic topology/material measurement, before/after mesh deltas, sequential model swapping and improved viewport framing; initial measurement rejected by safe mode, host-side SHA-256 fix pending runtime verification |
| Procedural forest planet | Verified | Editable multi-view scene with 70 trees and saved spatial memory |
| Molmo-to-Blender grounding | Verified on a fixture | Five distinct visible trees resolved to actual mesh IDs |
| Multimodal Qwen planning | Verified | Local model analyzed actual renders and returned validated plans |
| Autonomous artistic revision | Verified | Qwen selected changes, Blender executed, Qwen reviewed the result |
| Iterative refinement | Verified | Two consecutive candidate revisions generated and reviewed |
| Neutral visual evaluation | Verified | Audit exposed inconsistent artistic selection; conservative acceptance gate implemented, runtime verification pending |
| Generic object construction | Verified | Qwen designed a six-object bench without an asset-specific template |
| Saved-scene editing | Verified | Existing bench objects resized and repositioned; source artifacts preserved |
| Multi-view spatial inspection | Verified | Qwen correctly identified seating-facing view and backrest tilt from measured axes |
| Three-component inspection | Verified on one fixture | Two correct target IDs, one unresolved target, source preserved |
| Grounded single-object editing | Verified on one fixture | Seat width 6 → 7.2; five protected geometry summaries unchanged; unresolved leg edit blocked |
| Managed sequential model handoff | Verified on one fixture | Backrest thickness 0.25 → 0.30; automated startup and shutdown; 116.255 s recorded stages |
| Grounded topology operation | Verified on one fixture | Seat 8 → 96 vertices, 12 → 188 triangles; five protected mesh fingerprints identical |
| Managed scene preparation | Verified on crate fixture | Ten generated objects; calibrated views and managed shutdown |
| Automatic tool selection | Verified for one bevel choice | Qwen selected the lid and bevel; parameter validation initially blocked execution |
| Validation-feedback recovery | Verified on crate fixture | Reused triad; corrected width to 0.139; all nine protected mesh fingerprints unchanged |
| Sequential revision integrity | Verified on crate fixture | Body bevel preserves previously beveled lid at 188 triangles and all nine protected fingerprints |
| Multi-step color task planning | Implemented, runtime test pending | One goal decomposed into up to three grounded color edits with end-to-end geometry lock |
| Unified tool agent | Pending | General-purpose dynamic tool selection and iterative re-perception |
| Reference-driven planet workflow | Integrated run verified; visual fidelity failed | Three valid scenes, 15 grounded tree points, zero of two revisions accepted; initial dry planet retained |
| Coastal planet geometry (optional baseline) | Implemented, runtime test pending | Seeded oceans and raised continents, shared coastline vertices, measured angular coverage, land-only tree anchors |
| General topology editing and scientific benchmarking | Pending | Current generic engine is primitive-based |

### Experimental results

These are individual local experiments, not population-level benchmarks.

| Experiment | Observed result |
| --- | --- |
| Molmo pointing fixture | Approximately 1.56-pixel localization error for one synthetic circle |
| Molmo segmentation fixture | IoU approximately 0.984 on one synthetic mask |
| Molmo numerical depth/normal probe | 0/8 valid numerical outputs on one synthetic scene versus 8/8 on one real-image control; accuracy of the real-image estimates was not established |
| Initial forest planet | 70 trees, 141 meshes, 7,920 triangles; basic geometry checks passed |
| First autonomous artistic revision | 70 trees, three crown variants, 9,484 triangles; Blender execution 7.404 s; zero reported validation issues |
| Two-step refinement | 2/2 iterations completed; original reviewer accepted both candidates |
| Neutral counterbalanced audit | 0/2 original selections supported; one comparison inconclusive, the other consistently preferred the previous scene |
| Generic construction | Six independently specified box primitives formed a recognizable bench |
| Generic editing | Leg height reduced from 4.35 to 2.10 scene units; seat top lowered from 4.65 to 2.40; original files preserved |
| Multi-view review | Correctly selected positive-Y view and interpreted backrest axis [0, -0.1736, 0.9848] as backward tilt |
| First triad inspection | 2/3 targets localized to expected IDs, 2/2 returned pixels grounded, unresolved leg retained; Qwen interpretation completed |
| Grounded resize | Measured width 7.199999809265137, target postcondition passed, source unchanged; unresolved target correctly rejected |
| Managed grounded resize | 1/1 targets grounded; measured thickness 0.30000001192092896; five protected objects unchanged in measured geometry; owned server stopped |
| Managed grounded bevel | 0.05 width, 3 segments, 98 faces, preserved local extents, 115.498 s recorded stages |
| Crate preparation | Ten primitives, 217.609 s recorded stages; recognizable asset, basic aesthetics |
| Crate bevel recovery | First retry accepted; 0.139 width, three segments; nine protected meshes unchanged; 84.199 s recorded stages |
| Sequential crate body bevel | 0.08 width, 3 segments; 12 → 188 body triangles; lid retains 188 triangles; all nine protected meshes unchanged; 140.219 s recorded stages |
| Reference pilot 001 | 7,920 / 12,640 / 6,920 triangles; 0/2 revisions accepted; reference unchanged; major ocean/continent mismatch |
| Latest reported unit-test run | 166/166 passed in 0.67 s; Ruff all checks passed before the safe-mode compatibility fix; post-fix checks pending |

A key research finding is that successful execution does not imply successful reasoning. The model initially misread the bench's orientation from a rear-facing render. Supplying multiple calibrated views and measured object axes corrected the error on that example. Likewise, neutral comparison contradicted earlier artistic selections. These findings motivate independent verification rather than reliance on model self-assessment.

### Current modeling capabilities

- Create editable boxes, spheres, cylinders and cones with model-chosen dimensions, positions, Euler rotations and material colors (up to 32 objects per generic plan).
- Add, remove, resize, transform, recolor or replace primitive-based objects in an existing generated scene using persistent IDs.
- Measure local mesh dimensions, world-space bounding boxes, axes, endpoints, triangle counts and basic edge incidence.
- Render multiple calibrated camera views, preserve image hashes and camera matrices, and export BLEND/GLB files.
- Run bounded forest-planet revisions with retained candidate histories and visual feedback.
- Resolve model-selected image pixels to first visible Blender mesh intersections, including world position, surface normal and optical-axis depth.
- Apply a bounded baked all-edge bevel to a grounded original box, checking topology growth, volume, extents and protected mesh fingerprints.
- Reject invalid plans, unsupported operations, unknown IDs and out-of-range parameters before execution.

Full collision detection, structural stability, general manifold/topology validation, semantic correctness and external reference fidelity are **not** established by these checks. A raycast hit establishes geometry at a selected pixel, not that the model selected the correct semantic object.

## Remaining roadmap — original master plan

The project remains Python-first, Blender-first, model-independent and evidence-driven. Bench and crate experiments advanced some v0.2+ capabilities early. They are not substitutes for the initial planet release, and further generic modeling expansion is deferred until the v0.1 gate.

| Original phase / release | Status and next deliverable |
| --- | --- |
| Phase 0 / v0.0.1 — feasibility | Most baseline checks verified; 4-bit/8 GB, provider configuration, exact model hashes pending; read-only MCP smoke test passed |
| Phase 1 — mathematics | Terrain and scatter operational; oceans and coastline-aware scatter implemented pending runtime verification; collision/contact, degenerate geometry/material checks and planet export/reimport remain |
| Phase 2 / v0.1 — autonomous multi-model agent | Reference loop executed; visual quality did not meet objective. **Current gate:** verify Qwen-generated MCP modeling operations, integrate Molmo and generic verification, then rerun the reference and five-scene pilot |
| Phase 3 / v0.2 — spatial verification and memory | Multi-view grounding, bounded editing and persistent mesh revisions demonstrated on fixtures; reference-aware correction quality still unverified |
| v0.3 — research infrastructure | Independent ground truth, reproducible datasets/configurations, metrics and failure accounting |
| v0.4 — controlled benchmark | Five configurations, start with 25 pilot runs; scale to 450 only if justified; paired statistical comparisons and negative results |
| v0.5 — hardware optimization | Measure latency, peak RAM/VRAM, cost and lower-memory inference quality before optimizing |
| v1.0 — public Blender product | Stable CLI and product interface, installability, security review, dependency locking and license |
| v1.5 — general modeling | Advanced topology, UVs, materials, constraints, broader asset classes |
| v2.0 — spatial SDK | Stable provider, spatial and application interfaces |
| v3.0 — multi-application | Independently validated game-engine/CAD and other integrations |
| Research branch | Native neural spatial adapters after external integration is evaluated |

See the detailed [master-plan alignment and acceptance gates](docs/master-plan-roadmap.md). The multi-step color workflow is retained as a later experimental path; its integration run is not required to finish v0.1.

### Research hypothesis

Test whether specialized visual perception plus deterministic geometry feedback improves a general reasoning model's ability to create and correct editable 3D scenes. The proposed evaluation compares Qwen + Blender against configurations with Molmo grounding, measured geometry feedback, persistent scene memory and iterative correction. Compare on the same tasks and budgets, with independent criteria and multiple trials. No superiority, universal spatial intelligence, or world-first claim has been established.

## Local development (Windows PowerShell)

The typed geometry agent is the default in `scripts/run_blender_agent.py`. It proposes operations from a discoverable registry and publishes only accepted Blender checkpoints. See the [operation contract and manual verification runbook](docs/spatial-engine.md) for the typed agent and the four study configurations. The original live Blender MCP paths remain available through `--mode qwen` and `--mode inspection`.

### Verified development environment

Reported target: NVIDIA RTX 5060 Ti 16 GB, approximately 32 GB system RAM, Windows, Python 3.11.18, PyTorch 2.11.0 + CUDA 12.8, Blender 4.5.16 LTS, and a local llama.cpp server. Model inference speed and memory usage depend on configuration. The two models have not been demonstrated running concurrently on this GPU; the first triad uses sequential execution.

Install Git, uv, Blender and llama.cpp separately. A CUDA-capable PyTorch installation is required for the Molmo experiments. For a fresh Python environment:

```powershell
uv python install 3.11
uv venv --python 3.11
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "transformers==5.5.3" "accelerate==1.16.0" "huggingface-hub==1.33.0" "numpy==2.4.6" "pillow==13.0.0" "pytest>=8,<10" "ruff>=0.9,<1"
.\.venv\Scripts\python.exe scripts/check_cuda.py
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
```

This records the reported working package versions; it is not yet a fully locked or clean-install-tested environment. Use the pinned Molmo checkpoint `allenai/Molmo3-4B` at revision `652d8f8166420a34bab1cde0a841290eb1c43f4d` in the local Hugging Face cache. Its custom model code requires explicit review and trust. The inference scripts intentionally use local cached model files.

For the reasoning experiments, launch your compatible multimodal GGUF model with its vision projector using llama.cpp. The current scripts target `http://127.0.0.1:8080/v1/chat/completions`. The exact local Qwen checkpoint and projector hashes still need to be recorded for reproducibility. Do not expose the server publicly.

### Run examples

Set the Blender executable path (adjust for your installation):

```powershell
$blender = "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
```

**Generate the procedural baseline (no reasoning server required):**

```powershell
& $blender --background --factory-startup --python-exit-code 1 --python scripts/generate_forest_planet.py
```

**Verify the new deterministic coastal geometry before model inference:**

```powershell
& $blender --background --factory-startup --python-exit-code 1 --python scripts/generate_forest_planet.py -- --spec configs/coastal_planet.json --output-dir outputs/forest_planet/coastal-001
```

**Reference-driven forest planet (current integration test):**

Stop any existing llama-server. Use a local PNG/JPEG you have permission to use showing a low-poly forest planet, without complex buildings. The runner now exposes procedural ocean coverage as well as terrain/tree/style presets and accepts up to five refinement attempts. Coastal geometry integration is still awaiting local testing.

```powershell
$env:HF_HOME = "$HOME\AIModels\huggingface"
$env:LLAMA_CACHE = "$HOME\AIModels\llama"
$llama = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"
$reference = Read-Host "Full path to reference image"
.\.venv\Scripts\python.exe scripts/run_reference_planet.py --reference "$reference" --goal "Recreate the visible low-poly forest planet as editable geometry. Match visible forest density, terrain, silhouette and palette." --output outputs/reference_planets/pilot-001 --blender "$blender" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --iterations 2 --triangle-budget 15000 --trust-remote-code
```

The original reference integration completed on pilot-001, with poor resemblance and no accepted correction. The extended coastal geometry path is not yet runtime-verified. It saves the normalized reference, raw observations, initial scene, candidate scenes, comparison responses and selected scene path in reference_workflow_report.json. It does not prove reference fidelity or collision clearance. Retaining the initial scene is permitted when both-order review does not favor a candidate. An existing generator render is only a smoke-test reference, not independent benchmark evidence.

**Create a generic scene (local reasoning server required):**

```powershell
.\.venv\Scripts\python.exe scripts/create_generic_scene.py --blender "$blender" --goal "Create a stylized wooden park bench with a seat, backrest and four supporting legs."
```

**Edit and inspect an existing generic scene:**

```powershell
$scene = "outputs/generic_scenes/REPLACE_WITH_RUN_ID/scene"
.\.venv\Scripts\python.exe scripts/edit_generic_scene.py --run "$scene" --blender "$blender" --goal "Improve proportions and visual coherence."
.\.venv\Scripts\python.exe scripts/inspect_generic_scene.py --run "$scene" --blender "$blender" --goal "Inspect object orientation and select the best view."
```

**Run the staged triad integration experiment (verified on one bench fixture):**

Use the directory produced by the inspection script. Stop llama-server before perception to free VRAM. Set the model cache path to the existing cache. Choose target descriptions appropriate for the selected scene and view.

```powershell
$env:HF_HOME = "$HOME\AIModels\huggingface"
.\.venv\Scripts\python.exe scripts/triad_inspect.py perceive --inspection outputs/generic_inspections/REPLACE_WITH_RUN_ID --view positive_y --target "seat surface" --target "backrest panel" --target "one supporting leg" --output outputs/triad/bench-001 --blender "$blender" --trust-remote-code
```

Once perception and grounding succeed, restart llama-server and execute:

```powershell
.\.venv\Scripts\python.exe scripts/triad_inspect.py reason --run outputs/triad/bench-001
```

The output directory must not already exist when starting perception. The two stages share the same saved evidence. The separate commands still require manual switching. The managed runner has successfully automated the handoff on one known scene.

## Repository structure

```text
KefDomain/
  src/          Model-independent validation, scene specifications and policies
  scripts/      Local inference, Blender workers, experiments and orchestration
  tests/        Unit tests for contracts, geometry logic and review policies
  configs/      Project configuration
  docs/         Experimental protocols, results and limitations
  outputs/      Local generated scenes, renders and reports (not committed)
```

### Research notes

- [Initial feasibility protocol](docs/feasibility.md)
- [Molmo BF16 baseline](docs/molmo-bf16-baseline.md)
- [Molmo 3D control](docs/molmo-3d-control-baseline.md)
- [Forest planet baseline](docs/forest-planet-baseline.md)
- [Autonomous artistic revision](docs/artistic-revision.md)
- [First iterative refinement](docs/refinement-first-loop.md)
- [Visual evaluation audit](docs/visual-audit.md)
- [Generic modeling](docs/generic-scene-baseline.md)
- [Saved-scene editing](docs/generic-edit-baseline.md)
- [Multi-view spatial inspection](docs/generic-spatial-inspection.md)
- [First three-component inspection](docs/triad-inspection-baseline.md)
- [Grounded object editing experiment](docs/grounded-edit-experiment.md)
- [Managed model handoff](docs/managed-model-handoff.md)
- [Grounded topology experiment and managed run results](docs/grounded-topology-experiment.md)
- [Verified bevel and automatic tool routing](docs/automatic-tool-routing.md)
- [Sequential revision and color workflow](docs/sequential-color-workflow.md)
- [Master-plan roadmap and release gates](docs/master-plan-roadmap.md)
- [Reference pilot 001 and coastal geometry](docs/reference-pilot-coastal-geometry.md)

## Research principles

Model independence, deterministic measurement, bounded execution, explicit uncertainty, reproducibility and evidence-based evaluation. Preserve original scenes, record failed candidates and raw model outputs, and distinguish semantic estimates from geometry facts. Do not execute arbitrary model-generated code. Keep secrets, model weights and large generated outputs out of Git.

## Status and licensing

Pre-alpha research software. No public software license has been selected yet. Third-party models and dependencies retain their respective licenses.
