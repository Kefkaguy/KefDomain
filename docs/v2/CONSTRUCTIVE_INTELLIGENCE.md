# Constructive spatial intelligence

The planner must include an executable **build** blueprint for every new object.
A blueprint is validated against the operation registry and task scope before
it is accepted. The host executes it once, without another inference call,
and runs the existing geometry and milestone checks. If it fails, the active
task remains available for model repair. Plans that only edit existing objects
can omit build. New-object plans without it are rejected before execution.
Use `action: blueprint`, `revision`, `task`, and `build` to correct a failed
blueprint. Final visual review still runs when all tasks are complete.

Use primitive dimensions and color (rgba), generic profile lofts, path/radii
sweeps, and existing implicit field graphs. No object-specific generators.
A path/radii sweep computes its own ring frames and topology; certification
still rejects self-intersections at sharp bends or excessive radii.

A support declaration can supply normalized XY (uv) relative to the lower
object's bounds. The worker translates the upper object's footprint to that
relative location, then measures actual vertical surface intersections and
solves its height before publishing the candidate. Without uv it uses the
existing XY position. The same local-height rule is checked at milestones
alongside measured contact. The solver is bounded, Z-up, and does not infer
support relationships that the planner has omitted. It is not a physics
solver or a proof against all inter-object collisions. It intentionally
rejects empty footprint hits, conflicting simultaneous supports and cycles
rather than inventing coordinates.

Full certificate reports remain available on disk; compact feedback makes
failure reasons visible to the model. Reports distinguish host actions from
model actions and include model_turns and automatic_blueprint_tasks.

## Tests

```powershell
python -m pytest tests/test_spatial_synthesis.py tests/test_blueprint_construction.py -q
python -m pytest -q -rs
```

The live model's ability to propose a good blueprint, semantic relationship
coverage, arbitrary field optimization, scene aesthetics, complex support
geometry, camera/lighting creation and runtime improvement remain separate
acceptance gates. These are not claimed solved by the new implementation.

## Structural attachment and repair

Use resting `support` for a part standing on another surface. Use `attachment`
for a part connected along a parent's structure:

```json
{"object":"Part","to":"Parent","path":[[0,0,-1],[0,0,1]],"at":0.35,
 "anchor":[0,0,-0.5],"up":[0,0,1],"direction":[1,0,0.3],"tolerance":0.001}
```

`path` is parent-local; `at` is normalized arc length; `anchor` and `up` are
target-local; `direction` is world-space. The worker rotates and translates
the part before publication and the milestone checks the resulting anchor
and direction. Rules need one acyclic parent per part. Combining attachment
and support for the same part is rejected. An anchor match is a structural
constraint, not a proof of watertight union or physical connectivity: declare
surface contact separately when required.

Explicit extent-ratio alignment constraints are solved by bounded world-axis
scaling before attachment/support placement. These deterministic repairs only
move objects in the active mutation scope. This is a limited constraint solver,
not a general nonlinear optimizer. Repairing a parent reopens transitively
dependent milestones. Exact accepted build and repair operations are saved in
`construction-plan.json` under `procedural_history`; rejected operations never
enter this history. Original loft sections, sweep paths/radii, implicit volume
graphs and material parameters remain inspectable and independent of templates.

Contact now uses a symmetric best-first dual BVH with certified distance bounds
and a bounded revision-keyed result cache. Milestone checks automatically retry
unknown measurements at 4k, 16k, 64k and 250k triangle-pair budgets before returning
an unresolved check. This cannot turn unknown geometry into a proven contact.

Visual passes now require explicit scores of at least 7/10 for silhouette,
structure, proportions, materials and goal fidelity. Missing/low scores cannot
produce a passing status. Scores remain model judgments, so a fresh real-model
benchmark and human inspection are still needed to assess artistic improvement.

## Workspace

The local UI displays whole-system RAM and first-GPU NVIDIA VRAM readings.
Install `.[telemetry]` for RAM sampling; GPU sampling requires `nvidia-smi`.
Missing or stale readings are shown as unavailable/stale rather than zero usage.
Sampling happens outside HTTP requests every two seconds. ETA uses observed
milestone pace after at least two completions, shows a low-confidence range,
and switches to recalculating if its range expires. It is not a promised finish
time. Legacy reports without timing data cannot provide an estimate.

Atmospheric motion respects reduced-motion preferences. Sound cues require
the Sound button and can be muted at any time. No existing server or generation
needs to be restarted to run a separate preview of the new assets.

### Local verification of these fixes

- Full suite: 327 passed with Blender 4.5, native geometry and OpenVDB enabled.
- Blender integration: three structural anchors remain at distinct parent-path
  heights; declared extent scaling is applied before attachment placement.
- Scripted model/Blender integration: one plan builds two supported objects with
  two automatic blueprints and one model request. This is deterministic test
  evidence, not a real-model inference benchmark.
- Synthetic Python contact benchmark: two intersecting extracted spheres with
  4,464 triangles each confirm contact in both orders after three triangle-pair
  checks at a 200-pair budget (about 0.16 seconds per direction locally).
  The smaller 100-pair budget reaches its separate node-work limit and honestly
  returns unknown in both directions.
- Browser: desktop and 375px layouts, actual whole-system memory readings,
  rendered WebGL geometry, ETA range/overdue states, and opt-in audio resume/mute
  checked; no console errors or horizontal overflow observed.
- Ruff passes for changed Python files; git diff whitespace checks pass.

No new real-model tree quality or inference-speed improvement is claimed by
these tests. The user's running workspace was not restarted or modified.

## Planning regression correction

The scheduler resolves uniquely identifiable object aliases, defers valid forward
contacts to an executable milestone, and orders support prerequisites before the
upper object. Ratios may be any positive value in the allowed range, including
shallow objects. Unknown or ambiguous endpoints and cycles are explicitly
rejected; no declared constraint is silently discarded. The report records
relationship moves and planning failures. After three rejected initial plans,
the runner reports planning_failed rather than consuming the full turn budget.


## Unified cinematic workspace

The merged branch retains cinematic telemetry, path-relative `attachment` (local path, orientation), alignment, blueprint repair and quality scores. The alternative `surface_attachment` rule uses normalized world bounding-box anchors and measured surface snapping. Both use a single dependency-ordered placement pass with vertical support. New model plans require build lists; full feedback files and accepted blueprint IDs are retained. Contact uses the bounded dual BVH and revision cache from main with progressive retries.


## Incremental blueprints

Live plans may declare more objects than one four-operation worker batch. A validated partial build is accepted and missing names remain explicit obligations. The task cannot verify until all declared geometry exists, passes certification and satisfies its relationships. A later blueprint may only create missing declared objects, never duplicate an existing identity. Explicit strict plan validation remains available. The workspace displays terminal errors and pending blueprint names. No missing geometry is invented by the host.


## Typed mesh compilation and bounded repair

Use create_raw_mesh/replace_raw_mesh, create_loft/replace_loft, and create_sweep/replace_sweep. Their parameter contracts are disjoint and checked before Blender. Legacy mesh/replace_mesh plans compile into the same worker operations. Empty representation placeholders, scalar/one-element XY scales, XY scales with trailing unit Z, planar XYZ profiles with Z=0 and repeated closing profile points are normalized; genuinely conflicting nonempty representations and ambiguous nonunit Z scales are rejected. Live plans defer malformed mesh batches, keeping their declared objects and milestones pending. Direct execute and blueprint submissions share the same validated immediate execution path. Equivalent rejected batches are blocked, two geometry failures of one unambiguous object/geometry family require a different method, and six rejected attempts at the same milestone/revision terminate with an explicit reason. No fallback invents geometry or bypasses geometry contracts. The model must still choose a suitable alternative strategy. Reports retain recovery events and inline blueprint batches.

The structured initial planner advertises only the explicit mesh operation names. Repeated equivalent geometry failures also advance the bounded strategy-switch counter. The stored recovery report distinguishes model-submitted inline blueprints from host-executed initial batches.
