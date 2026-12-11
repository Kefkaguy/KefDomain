# Constructive spatial intelligence

The planner may now include an executable **build** blueprint in each task.
A blueprint is validated against the operation registry and task scope before
it is accepted. The host executes it once, without another inference call,
and runs the existing geometry and milestone checks. If it fails, the active
task remains available for model repair. Existing plans without build remain
supported. Final visual review still runs when all tasks are complete.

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

## Planning regression correction

The scheduler resolves uniquely identifiable object aliases, defers valid forward
contacts to an executable milestone, and orders support prerequisites before the
upper object. Ratios may be any positive value in the allowed range, including
shallow objects. Unknown or ambiguous endpoints and cycles are explicitly
rejected; no declared constraint is silently discarded. The report records
relationship moves and planning failures. After three rejected initial plans,
the runner reports planning_failed rather than consuming the full turn budget.

## Structural placement and mandatory construction blueprints

New model-generated plans must include a `build` list on every task. Every
new object must be created exactly once by its task's blueprint. Existing
objects may be edited and assembly-only tasks may have an empty list.
Pre-authored plans and the explicit direct baseline remain backward compatible.
The host executes each initial build once; unsuccessful or incomplete tasks
still need model repair. The runner records both attempted and accepted
automatic blueprint task IDs, and allocates at least 4096 response tokens
to initial planning (subject to the model's context and time budget).

A separate `attachment` rule translates a child's selected anchor to a
measured parent surface while preserving orientation. Both `anchor` (child)
and `at` (parent) are normalized world-space bounding-box coordinates
in [0,1]^3. The parent surface is found by nearest-point measurement;
optional inset is world units along the inward normal. Example:

```json
{"child":"Arm","parent":"Post","anchor":[0,0.5,0.5],
 "at":[1,0.5,0.4],"inset":0.01,"tolerance":0.02}
```

This is not an exact path parameterization or a rigid-joint solver; the
anchor must represent the intended connecting region and final contact is
measured. Vertical support still means resting on top. Mixed or duplicate
automatic placements for a child within one task are rejected rather than
silently choosing one. Attachment dependencies order construction.

Contact uses a best-first dual BVH, canonical query order and a bounded
revision-pair cache. Triangle budgets count exact candidate evaluations;
the node traversal and queue also have explicit limits. Contact is a
surface-distance measurement, not a certificate of solid collision or
physical stability. Unknown milestone contact is retried automatically
with a larger bounded budget; unknown is not treated as separation.
The visual reviewer now receives stricter goal/quality instructions, but
its judgment remains fallible.

Run:
```powershell
python -m pytest tests/test_contact_search.py tests/test_structural_attachment.py tests/test_blueprint_construction.py -q
python -m pytest -q -rs
```
