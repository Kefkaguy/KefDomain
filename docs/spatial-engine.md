# KefDomain typed spatial engine

`scripts/run_blender_agent.py` defaults to typed modeling. The model receives a reference image, a calibrated Blender preview, the current revision and mesh measurements, operation discovery, and rejection feedback. It proposes `execute`, `finish`, or `block`. Each execute decision may compose up to four operations. The same schema is validated on the host and again inside Blender. The worker reads JSON as data and dispatches trusted code from the registry. Names identify objects within a run and removed names are retired.

`src/spatial_kernel.py` implements immutable mesh snapshots, adjacency, components, world-space deformation from original positions, mesh quality metrics and stable-index deltas. Blender supplies BMesh topology operations, world transforms, tessellation, dependency graph evaluation, surface BVHs and the Exact Boolean solver. Numerical errors, growing collapsed edge and degenerate triangle counts, undeclared object changes, and size ceilings reject a candidate. Task constraints may add preservation, distance, orientation, topology, collision or triangle requirements. Intermediate states must meet system invariants. Task postconditions are checked across the entire batch against the accepted revision.

The worker opens a separate process against the accepted `.blend`, disables automatic script execution, and writes a new candidate file. The host checks file hashes and atomically replaces `accepted.json` only after a successful result. Load the `.blend` that pointer names. Rejected or timed-out workers may leave disposable artifacts in candidate directories. The original input and previously accepted files remain available with their hashes; undo actions in the interactive Blender session are irrelevant to typed transactions. The optional source `.blend` should be trusted and its external libraries/assets available. File hashes cover the checkpoint bytes, and the scene comparison measures each object in the active scene. External file contents, inactive scenes, and the full Blender datablock graph are outside the protection fingerprint. Existing linked objects and operations that would discard unsupported attributes are restricted.

## Registry and constraints

The run writes a full `operation_catalog.json` with per-operation parameter schemas, preconditions, effects and failures. Object transforms are absolute. Euler rotation uses XYZ radians. Regions select vertices within inclusive world XYZ bounds; face and edge operations require all their vertices inside the region. A mesh constructor takes local coordinates. Bevel and weld widths are in local units. Attachment takes a world-space query point and a target-local anchor/up vector. Surface queries return a world position and normal, distance and evaluated triangle index. A query-only batch returns evidence without advancing the scene revision.

| Operations | Purpose |
| --- | --- |
| `create`, `mesh`, `duplicate`, `remove` | Generic primitives, indexed polygon meshes, copies and removal |
| `transform`, `material` | Object placement and region face color |
| `deform` | Directional and normal displacement, seeded waves, radius falloff, smoothing, bend, twist and taper |
| `extrude`, `bevel`, `subdivide`, `bridge`, `weld` | BMesh edits scoped to world bounds |
| `join`, `boolean` | Append compatible mesh data or bake Exact union, intersection or difference |
| `attach`, `surface_query` | Surface placement, alignment, nearest point and ray tests |

Optional batch constraints are `protected`, `preserve_topology`, `max_displacement`, `max_edge_strain`, `max_triangles`, `no_self_intersection`, `no_collision`, `min_clearance` and `contact`. Displacement and edge strain require stable topology and evaluate both base and evaluated world geometry. Contact checks a supplied anchor and optional local up axis against the nearest evaluated surface within the configured gap. Minimum clearance uses conservative bounding-box separation. Optional collision checks use evaluated triangle overlap and bounded containment rays. Self-overlap checks skip triangle pairs sharing a vertex. Coplanar, near-tangent, folded adjacent faces and complex containment can yield ambiguous results. The bounds-based clearance check can reject valid clearance when bounding boxes overlap. Volume is a signed estimate for consistently wound closed triangle surfaces. Normal variation is a surface irregularity proxy. This is not a solid-model or physics validator.

`optimize` varies one declared numeric parameter over two to five evenly spaced candidates against selected weighted objectives. The best feasible sampled candidate can be committed, with sample results retained. Supported costs include evaluated triangle count, surface smoothness proxy, aspect ratio, deformation, bounding clearance, center separation, extent ratio and preview-to-reference pixel error. Pixel error is a view-dependent proxy; preview framing changes with scene bounds. The search has no global optimum guarantee. The worker and run budgets cap subprocess calls and time. Geometry and individual operations have size ceilings. These are not OS-enforced process memory quotas. The HTTP call uses a bounded socket timeout and owned model cleanup can extend total elapsed time.

Molmo receives the reference and subsequent previews in separate inference workers. Preview pixels can be raycast using the stored orthographic camera calibration and yield Blender object IDs and triangle indices. Reference-image points stay in image space. Ray hits identify geometry at the selected pixel and provide no semantic confirmation. The existing managed Qwen path still accepts a compatible multimodal GGUF model. Typed mode can also take `--reasoning-url` and `--server-model` for an OpenAI-compatible multimodal endpoint, with optional bearer credentials in `KEFDOMAIN_API_KEY`. That endpoint receives the comparison image and prompt. Molmo is the CLI spatial provider; the orchestration accepts an observation callback for another provider using the same observation contract.

The typed path uses a single orthographic workbench preview and `.blend` outputs. GLB round-trip validation, multi-view verifier feedback, full self-intersection proofs, arbitrary protected Blender datablock equivalence, and hard peak-RAM enforcement are outside this implementation. A model `finish` decision does not substitute for independent review. Joining currently requires undecorated base meshes. Bridging requires two selected equal-length boundary loops. The typed engine adds no required packages beyond the existing agent environment. `psutil` is optional for experiment process-tree RSS sampling.

## Manual verification (Windows PowerShell)

Run in order from the repository root. Commands assume Blender 4.5, Python 3.11 and a writable `outputs` directory. Keep the same PowerShell session for the variables. Stop at the first failed stage and retain the full output. Pick a fresh `$run` label when repeating the protocol.

### 1. Environment and dependencies

```powershell
$repo = (Get-Location).Path
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$blender = 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe'
$llama = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"
$model = 'ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M'
$run = 'outputs/spatial-manual-001'
New-Item -ItemType Directory -Path $run -ErrorAction Stop
git status --short --branch
& $py --version
uv pip check --python $py
& $blender --version
& $llama --version
nvidia-smi
```

If `.venv` or tooling is missing, install the versions in the README. For CPU-only checks and the typed Qwen agent, install `Pillow`, `pytest` and `ruff` in the virtual environment. A/B also need `mcp==1.29.1` and `uvx`. D needs the cached pinned Molmo checkpoint and the CUDA/BF16 setup in the README. Install `psutil` for optional process RSS reporting. Expect Python 3.11, Blender 4.5, a llama.cpp version, a consistent environment and an NVIDIA device for D. Commands print to the console; send versions, the GPU and any missing-command or dependency errors.

### 2. Static analysis and syntax

```powershell
& $py -m compileall -q src scripts tests 2>&1 | Tee-Object "$run/syntax.txt"
& $py -m ruff check . 2>&1 | Tee-Object "$run/ruff.txt"
```

Requires stage 1. Expect silent compilation and Ruff `All checks passed!`. Any syntax or lint diagnostic is actionable; send both text logs. Check `$LASTEXITCODE` after each check.

### 3. Original baseline and host unit tests

```powershell
$baseline = Join-Path (Split-Path $repo -Parent) 'KefDomain-baseline-manual-001'
git worktree add --detach $baseline HEAD
Push-Location $baseline
try { & $py -m pytest -q 2>&1 | Tee-Object (Join-Path $repo "$run/baseline.txt") } finally { Pop-Location }
Remove-Item Env:KEFDOMAIN_BLENDER -ErrorAction SilentlyContinue
& $py -m pytest -q 2>&1 | Tee-Object "$run/unit.txt"
```

Requires Git, pytest and an unused baseline path. The detached checkout tests the committed code before the local working-tree changes. Compare existing failures with the current checkout. The opt-in Blender tests skip without `KEFDOMAIN_BLENDER`. Send both summaries and any failed assertions.

### 4. Mathematical kernel and registry

```powershell
& $py -m pytest -q tests/test_spatial_kernel.py tests/test_spatial_registry.py tests/test_proposal_retry.py tests/test_model_runtime.py 2>&1 | Tee-Object "$run/kernel.txt"
```

Requires pytest. These checks cover math, unique vertex edits, determinism, schema rejection, composition, provider-independent retries and model lifecycle. Expect every test to pass; send `kernel.txt` if any case fails.

### 5. Blender operation integration

```powershell
$env:KEFDOMAIN_BLENDER = $blender
& $py -m pytest -q tests/test_spatial_blender_integration.py -k 'not rollback' --basetemp "$run/blender-tests" 2>&1 | Tee-Object "$run/blender-tests.txt"
```

Requires Blender background Workbench rendering. Expects attachment, world coordinates, containment, bounded search and topology constraint checks to pass. A skip means the executable variable was missing. Send the summary and `blender.log`, `result.json` and `host_result.json` from a failed candidate beneath `blender-tests`.

### 6. Transactional rollback

```powershell
& $py -m pytest -q tests/test_spatial_blender_integration.py -k rollback --basetemp "$run/rollback-tests" 2>&1 | Tee-Object "$run/rollback-tests.txt"
```

Requires stage 5's Blender setup. The test applies a partially successful batch then rejects its collision and checks both the checkpoint hash and pointer bytes. It verifies a protected object and a subsequent read against the accepted scene. Expect one passing test and the others deselected. Send the summary, `accepted.json` and any rejected candidate records if the check fails.

### 7. Qwen autonomous operations

```powershell
& $py scripts/spatial_experiments.py fixtures --blender $blender --output "$run/references"
$smokeRef = "$run/references/asymmetric/reference.png"
$smokeGoal = 'Recreate the irregular folded surface as editable low-poly geometry. Match the major folds and silhouette.'
$modelArgs = @('--blender', $blender, '--server-exe', $llama, '--server-model', $model)
& $py scripts/spatial_experiments.py run --condition C --reference $smokeRef --goal $smokeGoal --steps 4 --output "$run/C-smoke" @modelArgs
```

Requires Blender and a working multimodal llama.cpp model; stop any other server using port 8080. Fixture generation should print a seven-reference summary. In the autonomous report, expect a revision above zero, at least one accepted modeling operation, a checkpoint referenced in `accepted.json`, and a preview that you can inspect. A zero-operation finish, exhausted retries with no mesh, or server failure fails the smoke objective. Send `C-smoke/agent_report.json`, `accepted.json`, the selected preview and any failing Blender or llama logs.

### 8. Molmo integration

```powershell
$env:HF_HOME = "$HOME\AIModels\huggingface"
$env:LLAMA_CACHE = "$HOME\AIModels\llama"
& $py scripts/spatial_experiments.py run --condition D --reference $smokeRef --goal $smokeGoal --steps 4 --output "$run/D-smoke" @modelArgs --trust-remote-code
```

Set these cache paths to your local layout. Requires review of the pinned Molmo remote code, the cached checkpoint, and at least 11 GiB free VRAM for the existing BF16 worker. Expect `molmo.json` for the reference and viewport, a viewport feedback turn after geometry exists, `spatial_observation.json` with calibrated hit records, and an accepted checkpoint. A worker crash, missing viewport turn, or no mesh fails the integration smoke. Some points may legitimately miss. Send the agent report, the first viewport observation and Molmo or llama failure logs.

### 9. Generalization experiments

```powershell
$cases = @('spherical','planar','cylindrical','asymmetric','furniture','architectural','mechanical')
foreach ($case in $cases) {
    & $py scripts/spatial_experiments.py run --condition C --reference "$run/references/$case/reference.png" --goal "Recreate the visible $case scene as editable low-poly geometry. Match visible shapes, composition, proportions and colors." --steps 5 --output "$run/general-$case" @modelArgs
}
$unseen = Read-Host 'Full path to an unseen reference PNG or JPEG'
& $py scripts/spatial_experiments.py run --condition C --reference $unseen --goal 'Recreate the reference as editable geometry, matching the visible forms and spatial relationships.' --steps 5 --output "$run/general-unseen" @modelArgs
```

Requires stage 7's fixtures plus an independently sourced reference. Compare editable meshes and previews with references and inspect generated fixture ground truth. Retain refusals, malformed outputs, failed runs and completions that miss important visible requirements. Send the agent reports and selected previews for representative successes and all failures. The dataset is a small engineering pilot; hold additional references out of prompt tuning before drawing conclusions.

### 10. Original forest planet reconstruction

```powershell
$planet = Read-Host 'Full path to the original forest planet reference image'
$planetGoal = 'Recreate this forest planet as editable low-poly geometry. Match the visible silhouette, terrain, vegetation distribution and palette.'
& $py scripts/spatial_experiments.py run --condition C --reference $planet --goal $planetGoal --steps 8 --output "$run/planet-C" @modelArgs
& $py scripts/spatial_experiments.py run --condition D --reference $planet --goal $planetGoal --steps 8 --output "$run/planet-D" @modelArgs --trust-remote-code
```

Requires the original image and the successful smoke setups. Review silhouette, landscape placement, vegetation, mesh validity and editability against the same reference. Missing features, invalid assets or poor resemblance should be recorded as failure even when the model finishes. Send both reports, both selected previews and any relevant failed batch records.

### 11. Experimental comparison

Set up the local MCP add-on using [the existing Blender MCP instructions](blender-mcp-integration.md). Start it on port 9876 using a new unsaved empty scene for A. Reset to a new unsaved empty scene before B. Inspect each proposed Python action when the baseline asks for approval. C and D use files and may run with the UI closed. These commands use the same reference, goal, model and nominal step budget.

```powershell
& $py scripts/spatial_experiments.py run --condition A --reference $planet --goal $planetGoal --steps 5 --output "$run/compare-A" @modelArgs
# Reset the interactive Blender scene before running B.
& $py scripts/spatial_experiments.py run --condition B --reference $planet --goal $planetGoal --steps 5 --output "$run/compare-B" @modelArgs
& $py scripts/spatial_experiments.py run --condition C --reference $planet --goal $planetGoal --steps 5 --output "$run/compare-C" @modelArgs
& $py scripts/spatial_experiments.py run --condition D --reference $planet --goal $planetGoal --steps 5 --output "$run/compare-D" @modelArgs --trust-remote-code
& $py scripts/spatial_experiments.py compare --runs "$run/compare-A" "$run/compare-B" "$run/compare-C" "$run/compare-D" --output "$run/comparison.csv"
```

Expect four CSV rows with the same image hash where runs reached reporting, mode, timing, process peak samples where supported, geometry metrics, counts, and model usage where provided. Missing or failed reports are represented in the output. The optional `--ratings` input is a JSON object keyed by run directory name, such as `{"compare-A":{"task_passed":false,"fidelity_1_to_5":2}}`. Gather blinded ratings using the saved images and a common rubric, then run `compare` again with `--ratings` and a fresh CSV filename. Model-declared completion, a retry recovery and independent task success are separate outcomes. A/B use interactive viewport previews and base mesh measurements; C/D use Workbench previews and evaluated meshes. Sampled NVIDIA values are whole-device peaks and RSS sums sampled process-tree working sets. The four conditions offer an engineering comparison. Differences in rendering, budget semantics, manual approvals and available tools prevent attributing A/B versus C/D improvement to one component. Send the CSV, reports, ratings and recorded failures.
