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
