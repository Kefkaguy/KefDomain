# KefDomain

**Universal Spatial AI Engine — a local-first research framework for AI-directed 3D modeling, spatial perception and deterministic geometric verification.**

KefDomain investigates whether existing reasoning models can become better 3D modeling agents through specialized spatial perception, measured geometry, persistent scene evidence and iterative correction. Blender is the initial platform; the long-term goal is reusable, model-independent spatial intelligence infrastructure.

> **Research prototype · v0.0.1 · Not production-ready.** The first release target is v0.1. Live Blender MCP communication, Qwen-generated code execution and standalone mathematical inspection have been demonstrated. Molmo inference works independently. Their combined live feedback loop is implemented but has not yet completed a local integration run. External-reference reconstruction quality and improvements over a baseline remain unproven.

[Architecture](#architecture) · [Status](#current-status) · [Quick start](#quick-start-windows) · [Experiments](#experimental-evidence) · [Research](#research-methodology) · [Roadmap](#roadmap) · [Safety](#safety-and-limitations)

## Mission and engineering principles

The AI decides what to model and how to model it. KefDomain provides the tools and evidence required to make those decisions reliable.

- **Capabilities, not asset recipes:** reuse general Blender operations and MCP rather than writing a new generator for every requested asset.
- **Model independence:** Qwen and Molmo are the current experimental models, not permanent requirements. Standardized provider interfaces remain a future task.
- **Mathematical precision:** use deterministic calculations for measurable geometry; distinguish geometric facts from visual estimates.
- **Autonomous verification:** inspect the consequences of actions rather than trusting model claims or successful Python execution alone.
- **Non-destructive execution:** preserve existing work, record experiment artifacts, and develop validated checkpoints and rollback.
- **Evidence-driven, hardware-aware development:** report failures, configurations, memory and runtime; optimize only when justified by measurement.

## Architecture

### Primary path: live Blender MCP agent

```mermaid
flowchart TD
    U[Reference image and user goal] --> A[KefDomain orchestration]
    U --> M[Molmo: reference perception]
    M --> A
    A --> Q[Qwen: reasoning and modeling decisions]
    Q --> P[Decision validation and user approval]
    P --> T[Upstream Blender MCP]
    T --> B[Live Blender scene]
    B --> I[Scene information and viewport image]
    B --> G[Deterministic base-mesh inspection]
    G --> H[Host-side measurements and fingerprints]
    I --> M2[Molmo: viewport observations]
    I --> A
    H --> A
    M2 --> A
    A --> E[Recorded scene snapshots and execution evidence]
```

The diagram describes the implemented enhanced path, not an independently verified end-to-end result. Qwen generates Blender Python at runtime and sends approved code through the upstream MCP interface. KefDomain manages structured decisions, observations, local inference processes and experiment history.

| Component | Responsibility | Present status |
| --- | --- | --- |
| Qwen via llama.cpp | Multimodal reasoning, modeling code, error recovery | Live MCP execution demonstrated |
| Molmo 3 4B | Reference/viewport captions and image-space feature localization | Independent inference verified; live feedback implemented, run pending |
| Blender MCP | Tool discovery, scene inspection, Python execution and viewport images | Connection and modeling calls verified |
| Mathematical geometry | Base-mesh topology statistics, materials, transforms, bounds and change detection | Standalone live inspection verified |
| KefDomain | Decision contracts, host-side hashing, GPU process lifecycle and evidence logs | Core mechanisms tested; combined live run pending |
| Spatial world memory | Object identities, calibrated coordinates, protected revisions and persistent relationships | Earlier headless fixtures demonstrated; unified live memory pending |

### Agent modes

| Mode | Behavior |
| --- | --- |
| Qwen-only baseline | Live scene summary, viewport feedback and generated Python; one owned llama.cpp server, 4096 context |
| Enhanced spatial feedback | Enable --spatial-feedback --trust-remote-code to add Molmo reference/viewport observations, measured geometry snapshots/deltas and framing; 8192 context and sequential model lifetimes |

In enhanced mode, Molmo processes the reference before modeling, and later analyzes nonempty viewports before planning. The final Molmo observation is recorded but is not another correction turn. The runner records actual viewport-feedback turns. The Molmo worker exits before Qwen loads; Qwen's owned server is stopped before the next Molmo subprocess. Concurrent inference, enhanced context memory use and the complete handoff remain unverified in this live path.

### Optional deterministic and headless baselines

The existing procedural forest/coastal planet generator, generic primitive creation, calibrated render inspection and grounded-edit workflows are retained as research baselines, synthetic fixtures and reusable utilities. They are not the primary architecture for arbitrary modeling. Previous headless spatial grounding, protected-object editing and export experiments remain useful; these mechanisms have not all been integrated into the live MCP agent.

#### Design spec correction loop

Run from the repository in PowerShell with Blender, the reconstruction extras, and
`llama-server` available. Supply `--goal`, `--reference`, or both. With both inputs,
the text supplies the creative direction. Reference runs use MoGe for depth and normals,
Molmo for grounded part discovery, and SAM for masks. The fitted model supplies measured
geometry, color, and a reference camera. Qwen plans from this evidence and proposes edits
against the design spec.

```powershell
.\.venv\Scripts\python.exe .\scripts\run_design_loop.py `
  --goal "A low-poly island with a house and a tree grounded on the island" `
  --reference "C:\path\to\reference.jpg" `
  --moge-python "C:\path\to\MoGe3\.venv\Scripts\python.exe" `
  --perception-cache "C:\path\to\huggingface" `
  --blender "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" `
  --rounds 8 --candidates 2 `
  --output ("outputs\design-loop-" + (Get-Date -Format yyyyMMdd-HHmmss))
```

The runner freezes `design_spec.json`, builds editable meshes, and checks every revision
against the same contract. The checks use evaluated Blender geometry, material and shading
measurements, a ten-view turntable, and image comparison when the spec includes a reference
criterion. Repairs run on disposable checkpoints. The runner updates `accepted.json` only
when measured loss drops and each check holds or improves. Open the `scene` named in that
file. `loop_report.json` lists the checks, attempted edits, and any unresolved failures.
The model can plan solid primitives and custom polygon meshes. It can propose additional
meshes and geometry edits during correction. Reference runs also report calibrated mask
overlap for comparison. The model budgets allow 8,192 tokens for initial planning, 4,096
for the spec, 4,096 per correction proposal, 2,048 per visual inspection, and a 32,768-token
context. Use `--evidence` with a matching perception run to reuse completed observations.

For a deterministic replay, supply `--spec path\to\design_spec.json`,
`--initial-plan path\to\plan.json`, and `--math-only`. You can use
`--source path\to\scene.blend` in place of `--initial-plan`. Provide the reference
again if the saved spec contains a reference check. Visual checks stay unresolved
in math-only mode.

## Current status

| Capability | Status | Evidence |
| --- | --- | --- |
| CUDA inference | Verified | FP32/BF16 feasibility on RTX 5060 Ti 16 GB |
| Molmo perception | Verified on fixtures | Pinned checkpoint loaded; pointing and segmentation exercised |
| Headless Blender | Verified | Editable geometry, calibrated views, basic validation, BLEND/GLB export and basic smoke reimport |
| Live MCP communication | Verified | smoke-002: 11 tools, default scene and viewport image |
| Qwen-generated MCP modeling | Execution verified; visual objective failed | planet-001: 4/5 calls without exceptions, one mesh, zero trees |
| Live mathematical inspection | Verified on one fixture | smoke-005: 482 vertices, 992 edges, 512 faces, 960 triangles, material counts and host SHA-256 |
| Calibrated spatial grounding | Verified in headless fixtures | Image pixels mapped to actual mesh intersections |
| Grounded object resize and bevel | Verified in headless fixtures | Measured changes and preserved protected mesh fingerprints |
| Combined live spatial feedback | Implemented, runtime pending | Molmo, Qwen, Blender MCP and measured geometry |
| Coastal procedural baseline | Implemented, Blender runtime pending | Deterministic coastline and land-aware scatter |
| Multi-step color workflow | Implemented, runtime pending | Grounded color edits with geometry lock |
| Latest reported quality checks | Passed before subsequent fixes | 166 tests in 0.67 s; Ruff clean; post-fix tests not supplied |

### Current integration gate

The Qwen-only live experiment (planet-001) exhausted five modeling decisions with a malformed ocean-colored sphere and no vegetation. Mathematical inspection subsequently confirmed that all 512 faces used the Ocean material; Sand and Grass slots had zero assigned faces.

The next enhanced run (planet-002) stopped at the protective initial scene check because the scene was saved or nonempty. Neither model began inference. This is not a failed reconstruction experiment.

**Next:** complete the enhanced five-step run in a new, unsaved, entirely empty Blender scene using planet-003 or another unused output directory. Inspect actual Molmo feedback, measured changes and visual results before further expansion. Do not manually implement a better Earth generator to solve this test.

## Mathematical and spatial intelligence

Molmo estimates visible features from images. It does not provide exact mesh topology. Blender supplies measurable scene geometry; KefDomain derives reproducible comparisons.

| Measurement | Current coverage |
| --- | --- |
| Vertices, edges, polygon faces and triangles | Live base meshes |
| Material slots, diffuse/Principled colors and face usage | Live base meshes |
| Boundary edges, edges with more than two incident faces, loose edges | Live base meshes |
| Zero-area faces and nonfinite vertices | Basic live checks; nonfinite data may stop serialization |
| World-space bounds and transform matrices | Live |
| SHA-256 fingerprints | Host-side paged canonical records of vertices, edges, polygon connectivity, material indices and world transform |
| Before/after mesh changes | Implemented in live runner; reports added, removed and changed mesh names |
| Pixel-to-world position, normal and depth | Verified headless calibrated-camera fixtures; live viewport calibration pending |
| Surface alignment and spacing | Verified on narrow procedural fixtures |
| Evaluated modifier geometry, self-intersection and unintended collisions | Pending |

Hashing and sorting take place in the host Python process, outside the add-on's restricted execution environment. Fixed Blender scripts extract geometry through bounded pages. The previous safe-mode rejections for hashlib and lambda expressions were corrected, and smoke-005 returned geometry successfully with safe mode enabled.

Base-mesh fingerprints are not complete material node graph or evaluated modifier hashes. A measured mesh no-change result does not mean lights, cameras or other properties were unchanged. Boundary edges may be intentional. Zero counted defects and Euler characteristic 2 do not establish collision freedom, correct shape or reference fidelity.

## Quick start (Windows)

### 1. Environment and dependencies

Reported development environment: Windows, NVIDIA RTX 5060 Ti 16 GB, approximately 32 GB RAM, Python 3.11.18, PyTorch 2.11.0 + CUDA 12.8, Blender 4.5.16 LTS and local llama.cpp (reported build b13059 / dd3417bdc). This is an observed configuration, not a general minimum requirement.

Install Git, uv, Blender and llama.cpp separately. The current bridge uses the community [MCP for Blender](https://github.com/ahujasid/mcp-for-blender) package, pinned to 2.5.2, and MCP client 1.29.1. It is distinct from the separate official Blender MCP project; migration to that project has not been implemented or evaluated.

For a fresh environment, from the repository root:

```powershell
uv python install 3.11
uv venv --python 3.11
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "transformers==5.5.3" "accelerate==1.16.0" "huggingface-hub==1.33.0" "numpy==2.4.6" "pillow==13.0.0" "mcp==1.29.1" "pytest>=8,<10" "ruff>=0.9,<1"
.\.venv\Scripts\python.exe scripts/check_cuda.py
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
```

These versions record the reported working environment; complete dependency locking and clean-install verification remain pending. Do not recreate an existing working environment unnecessarily.

### 2. Model configuration

| Model | Current configuration |
| --- | --- |
| Reasoning | ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M via llama.cpp; reported model identity; exact checkpoint/projector hashes pending |
| Spatial | allenai/Molmo3-4B, revision 652d8f8166420a34bab1cde0a841290eb1c43f4d, BF16, local cached weights |

The Molmo worker intentionally uses local_files_only=True. Obtain the pinned model artifacts and review their custom code before enabling --trust-remote-code. The worker requires at least 11 GiB free CUDA memory; one earlier run reserved approximately 10.63 GiB. 4-bit and 8 GB operation are not verified.

```powershell
$env:HF_HOME = "$HOME\AIModels\huggingface"
$env:LLAMA_CACHE = "$HOME\AIModels\llama"
$uvx = (Get-Command uvx -ErrorAction Stop).Source
$blender = "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
$llama = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"
$reference = Read-Host "Full path to reference image (without surrounding quotes)"
Test-Path "$llama"
Test-Path "$reference"
```

Adjust these paths for your installation. The runner owns its llama.cpp process on 127.0.0.1:8080. Stop any existing server before a managed run; KefDomain does not intentionally terminate unrelated listeners.

### 3. Blender MCP setup

```powershell
$env:DISABLE_TELEMETRY = "true"
$env:BLENDER_MCP_SAFE_MODE = "1"
& $uvx --python 3.11 "mcp-for-blender==2.5.2" install-addon
```

Open Blender, enable MCP for Blender in Edit > Preferences > Add-ons, press N in the 3D viewport and start the add-on server if necessary. Use localhost and port 9876. Keep the viewport visible and leave optional external generation services disabled. KefDomain launches its own MCP stdio server; another external LLM client is unnecessary.

### 4. Validate tools and geometry

```powershell
uv run --no-project --python 3.11 --with "mcp-for-blender==2.5.2" python scripts/check_mcp_safe_mode.py

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
.\.venv\Scripts\python.exe scripts/blender_mcp_smoke.py --uvx "$uvx" --measure --frame --output "outputs/mcp/smoke-$stamp"
Get-Content "outputs/mcp/smoke-$stamp/geometry.json"
```

The first command checks the fixed scripts against the pinned upstream validator; its output has not yet been supplied. The smoke test reads a live scene, measures base geometry, frames the viewport and captures an image. Basic read-only communication can be tested without --measure or --frame. The framing option changes viewport settings, not mesh geometry. Do not edit the scene during inspection.

### 5. Run the enhanced live agent

Save existing work first. In Blender, select File > New > General. In Object Mode, select all objects in the viewport with A, then X and confirm deletion. The new scene must be unsaved and contain **zero objects**, including cameras and lights. Keep the MCP server running; do not manually start llama-server.

Use a reference image you have permission to use. The miniature Earth is the current acceptance fixture, not a hardcoded recipe.

```powershell
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$goal = "Recreate the reference image as an editable low-poly miniature Earth, including blue oceans, raised sandy and green continents, varied trees, and attractive studio lighting. Work incrementally and inspect your results."

.\.venv\Scripts\python.exe scripts/run_blender_agent.py --reference "$reference" --goal "$goal" --uvx "$uvx" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --steps 5 --spatial-feedback --trust-remote-code --output "outputs/mcp/planet-$stamp"
```

Use a fresh directory on every run. The live runner accepts 1–12 decision steps (default 5). Five decisions are not equivalent to five independently accepted refinement iterations in the original release criterion.

Expect Molmo reference analysis, measured scene inspection and Qwen planning. Review every proposed script and type YES only if it is appropriate and confined to the disposable test scene. The agent observes each execution and plans again. It does not yet save or export the live asset automatically.

For the Qwen-only baseline, omit --spatial-feedback and --trust-remote-code and use a different fresh directory. The current two modes also differ in prompts, context length, framing and geometry feedback, so this is not an isolated Molmo ablation.

### 6. Inspect evidence

```powershell
Get-Content "outputs/mcp/planet-$stamp/agent_report.json"
Get-Content "outputs/mcp/planet-$stamp/geometry_final.json"
ii "outputs/mcp/planet-$stamp/final.png"
```

Final geometry is specific to enhanced mode and exists only if final measurement completed. Incomplete runs may contain only some expected artifacts. Save the live scene manually under a new filename if you want an editable result.

### Troubleshooting

| Error or outcome | Action |
| --- | --- |
| FileExistsError / WinError 183 | Use a new output directory; do not overwrite old experiment evidence |
| Use a new, unsaved, completely empty Blender scene | Save existing work; create an unsaved scene and delete all default objects |
| MCP connection or image failure | Verify Blender is open, the add-on is listening on localhost:9876 and a viewport is visible |
| Rejected by safe mode | Review the restriction; adapt the script to the allowed interface. Keep safe mode enabled |
| Insufficient free VRAM | Stop other inference processes you own; verify at least 11 GiB free before Molmo |
| Port 8080 occupied or reserved | Diagnose the listener/reservation; do not kill unrelated processes |
| Successful execution but no measured mesh change | Review material assignments, tool results and geometry snapshots; legitimate non-mesh actions may also leave meshes unchanged |
| Step limit reached | Record the outcome as incomplete unless independent acceptance criteria are satisfied |

## Experimental evidence

### Experimental results

These are individual reported local experiments, not population-level benchmarks. The older headless workflows remain useful research evidence.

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
| Live MCP Qwen-only planet-001 | 4/5 Python calls without exceptions; final scene one mesh, zero trees; step limit reached, reconstruction failed |
| Live mathematical smoke-005 | 482 vertices, 992 edges, 512 faces, 960 triangles; Ocean 512, Sand 0, Grass 0; host SHA-256 returned under safe mode |
| Combined agent planet-002 | Rejected at initial scene safety check; no model inference or modeling started |
| Latest reported unit-test run | 166/166 passed in 0.67 s; Ruff clean before subsequent safe-mode fixes; post-fix lint/test output not supplied |

A key research finding is that successful execution does not imply successful reasoning. The model initially misread the bench's orientation from a rear-facing render. Supplying multiple calibrated views and measured object axes corrected the error on that example. Likewise, neutral comparison contradicted earlier artistic selections. These findings motivate independent verification rather than reliance on model self-assessment.


### Lessons from the first live failure

During planet-001, Qwen invoked the nonexistent BMFace.calc_normal method after modifying the scene. A Python error did not roll back earlier mutations. Later actions attempted vegetation placement twice, finding zero land faces. The final mathematical inspection confirmed that all faces used Ocean. Clearing material slots after face-index assignment is a plausible cause, not independently proven. Repeated shared-vertex displacement in the generated code is a plausible source of deformation.

The enhanced system is designed to expose these facts to the next reasoning turn. It is not yet proven to repair these problems. No benchmark quality gains or novelty claims are justified.

## Outputs and reproducibility

```text
outputs/mcp/<run>/
  reference.png
  tools.json
  agent_report.json
  molmo.json                # enhanced: reference observation
  molmo.log                 # enhanced: reference worker
  llama.log                 # baseline: owned server
  step-01/
    scene.txt
    before.png
    input.png
    geometry_before.json    # enhanced
    molmo.json              # enhanced: nonempty viewport
    molmo.log               # enhanced: nonempty viewport
    llama.log               # enhanced: per decision
    model_response.json
    decision.json
    tool_result.txt
    geometry_after.json     # enhanced: executed action
    after.png
  geometry_final.json       # enhanced: final measurement
  final.png
  final_observation/        # enhanced: nonempty final viewport
```

Files depend on which stages completed. Reports distinguish rejection, tool errors, model finish, step exhaustion and measured changes. A model-finished decision is not verified success. Normalized references and Molmo image hashes are recorded; original-image hash, complete configuration, elapsed-time and VRAM accounting still need consolidation across live runs.

## Optional headless experiments

Use these to isolate deterministic geometry or reproduce older fixtures, not as prerequisites to every live request. See the research notes for the protocols.

```powershell
# Optional coastal baseline; no reasoning server required
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
& $blender --background --factory-startup --python-exit-code 1 --python scripts/generate_forest_planet.py -- --spec configs/coastal_planet.json --output-dir "outputs/forest_planet/coastal-$stamp"

# Separate preset-driven reference baseline
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
.\.venv\Scripts\python.exe scripts/run_reference_planet.py --reference "$reference" --goal "$goal" --output "outputs/reference_planets/pilot-$stamp" --blender "$blender" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --iterations 2 --triangle-budget 15000 --trust-remote-code
```

The coastal variant remains pending Blender runtime testing. The earlier reference baseline uses bounded presets and a counterbalanced preference gate; the first pilot accepted zero of two corrections. It is not the arbitrary modeling agent. The other headless paths support generic primitives, calibrated views, triad inspection, grounded editing and protected revision experiments.

## Research methodology

**Hypothesis:** specialized perception and deterministic geometry feedback may improve a reasoning model's ability to create and correct editable 3D assets under equivalent budgets. This hypothesis is not yet confirmed.

The original master plan proposes five comparison conditions:

| Condition | Proposed configuration |
| --- | --- |
| A | General VLM, single pass, no additional procedural tools |
| B | General VLM, iterative, no additional procedural tools |
| C | General VLM + procedural geometry tools |
| D | Molmo-assisted perception without additional procedural tools |
| E | Molmo-assisted perception + procedural geometry tools |

No additional procedural tools does not mean a 3D execution environment is absent. Define the shared modeling interface and precise capabilities before collecting data. The existing Qwen-only and enhanced runs are engineering comparisons, not the controlled benchmark.

**Preliminary pilot:** 5 independent scenes × 5 configurations = 25 runs. **Proposed full study:** 30 scenes × 5 configurations × 3 trials = 450 runs, subject to pilot evidence and available resources.

Use held-out references with documented provenance, comparable views/render settings, equivalent reasoning budgets and independent evaluation. Record failed runs and human interventions. Separate Molmo, measured geometry, memory and iteration using controlled ablations where feasible.

Metrics to implement: visual/reference fidelity, semantic/material correctness, geometric defects, edit locality, accepted correction rate, human interventions, triangle budgets, runtime and peak RAM/VRAM. Report paired outcomes, uncertainty and effect sizes. Single-fixture pointing/mask results do not establish generalized accuracy; a successful pilot is not statistically conclusive.

<<<<<<< HEAD
The typed geometry agent is the default in `scripts/run_blender_agent.py`. It proposes operations from a discoverable registry and publishes only accepted Blender checkpoints. See the [operation contract and manual verification runbook](docs/spatial-engine.md) for the typed agent and the four study configurations. The original live Blender MCP paths remain available through `--mode qwen` and `--mode inspection`.

### Verified development environment
=======
## Roadmap
>>>>>>> 5ae2284c4c2de70c445f15930bafad3245997018

The original narrow first milestone and broader vision remain intact. Versions are targets rather than completion estimates.

| Phase / release | Deliverable |
| --- | --- |
| Phase 0 / v0.0.1 | **Current:** feasibility of local models, Blender, MCP and math inspection; combined run, provider config and reproducibility pending |
| Phase 1 | Reusable mathematical geometry tools, collision/contact, degenerate geometry/material checks, enforceable budgets and export validation; procedural planet tools remain optional baselines |
| Phase 2 / v0.1 | Editable low-poly forest planet from reference; up to five refinement iterations, geometry/visual verification, JSON history, BLEND/GLB export and preliminary five-scene pilot |
| Phase 3 / v0.2 | Calibrated spatial grounding, reliable targeted corrections, persistent world memory and controlled rollback |
| v0.3 | Independent datasets, ground truth, reproducible experiment configurations and evaluation infrastructure |
| v0.4 | Controlled benchmark and statistical reporting of positive or negative results |
| v0.5 | Hardware profiling, sequential inference optimization, lower-VRAM/quantized inference, consumer 8 GB validation where feasible |
| v1.0 | Public Blender-focused product: stable CLI/interface, installation, security review, licensing and usability |
| v1.5 | More robust general modeling, advanced topology, UVs, materials and constraint solving |
| v2.0 | Stable spatial SDK and model/provider interfaces |
| v3.0 | Independently validated game engine, CAD and other application adapters |
| Research branch | Synthetic training datasets and potential trainable spatial adapters, only when justified by evidence |

### Immediate work, in order

1. Complete the enhanced live integration run on the same reference. Verify Molmo observations enter Qwen decisions and actual before/after geometry is measured.
2. Evaluate saved evidence and failures; improve general modeling, perception and measurement rather than creating an Earth-specific recipe.
3. Integrate calibrated grounding, persistent object identity and structured scene memory; add safe checkpoints and rollback.
4. Complete evaluated geometry/contact checks, independent visual evaluation, triangle budgets and live BLEND/GLB export/reimport.
5. Consolidate provider configuration and reproducibility, define the five controlled conditions and run the five-scene preliminary study after prerequisites pass.

The five-scene pilot has not started. New application integrations, neural training, large UI projects and inference-engine rewrites are not on the immediate critical path.

## Repository structure

```text
KefDomain/
  src/
    blender_bridge.py         # upstream MCP connection and images
    live_geometry.py          # fixed measurement scripts, host hashes and deltas
    mcp_agent_policy.py       # model decision contract and approval
    model_runtime.py          # owned llama.cpp lifecycle
    planet_spec.py            # optional deterministic planet specification
    planet_ocean.py           # optional coastal baseline
    ...                      # prior geometry and grounded-edit policies
  scripts/
    run_blender_agent.py      # primary live agent; baseline/enhanced modes
    blender_mcp_smoke.py      # connection and optional geometry inspection
    check_mcp_safe_mode.py    # pinned upstream validator preflight
    review_forest_planet.py   # Molmo worker with generic prompt options
    run_reference_planet.py   # optional preset comparison
    generate_forest_planet.py # procedural baseline
    ...                      # prior headless workers and experiments
  tests/                     # contracts, validation and geometry logic
  configs/                   # deterministic fixture specifications
  docs/                      # architecture, protocols, results and roadmap
  outputs/                   # local generated artifacts (not committed)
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
- [Blender MCP integration and live spatial feedback](docs/blender-mcp-integration.md)


## Safety and limitations

KefDomain can execute generated Python inside Blender. **MCP safe mode is an AST-based guard, not an operating-system security sandbox.** Keep it enabled and manually review model code. A decision schema and syntax check cannot prevent all destructive operations. Never run unreviewed scripts against important work or expose the add-on socket or llama.cpp server publicly.

The opt-in --isolated-unattended flag does not create isolation. It is only intended for an externally isolated disposable OS environment without credentials, unrelated files or network access. Do not use it on a normal personal workstation. Failed Python may leave partial modifications; checkpointing and rollback are pending. Normal live operation is approval-gated, not fully unattended.

The local bridge requests telemetry disabling and restricts its dispatched tools to inspection and code execution. Other discovered upstream asset/generation tools are not used by this runner. Check local add-on settings and leave optional external services disabled. Review pinned model custom code before authorizing it. Keep credentials, model weights, private references and large generated artifacts out of Git.

Live inspection does not cover evaluated modifiers, comprehensive collision clearance or semantic validity. Viewport diffuse colors are not rendered appearance. Molmo image-space estimates are not calibrated world-space data. Reliable autonomous correction, generalization and independently verified asset quality remain research objectives.

## Status and licensing

Pre-alpha research software; package version 0.0.1. The long-term intent is an open-source framework, but no public KefDomain license has been selected yet. Third-party models and software retain their respective licenses; review upstream MCP redistribution obligations. No public release, commercial readiness, novelty or superiority claim is asserted.
