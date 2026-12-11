# V2 benchmark specification

## Gate 1 — deterministic spatial spike
Run from repository root:
    python -m pytest -q tests/test_scene_space.py
    python -m benchmarks.scene_space_benchmark

Compare direct analytic oracle, uniform-depth cached samples, and adaptive cached samples on identical deterministic points. Log sample evaluations, retained cell count, hit/miss counts, elapsed time, max observed absolute error and whether bounds hold. Fixtures: sphere and axis-aligned box. Add torus, thin walls, irregular meshes and assemblies in the mesh-backed stage. Repeat with coherent and random queries, varied tolerances, cache budgets and geometry edits. Python cell-count ceiling is not a measured RAM limit.

Required correctness: no eager full grid; query error within reported bound (allow floating-point rounding); explicit unmet tolerance at depth cap; occupancy unknown where sign is ambiguous; no stale cache after geometry replacement; eviction respects configured cell count; sleep/wake regenerates the same result. No performance gain is required or presumed in this first spike.

## Gate 2 — mesh-backed comparison
Use identical mesh revisions, world transforms and sample sets for existing Blender evaluated-mesh BVH, uniform field and adaptive field. Use analytic fixtures where ground truth is known; for meshes use independent nearest-triangle distance and carefully validated solid occupancy. Record max/median/p95 errors, thin-feature misses, cold/warm latency, build cost, peak process RSS, cache bytes, invalidation cost, and reproducibility. Separate open/closed/nonmanifold fixtures. Report actual machine and software versions. Compare at matched error tolerance or memory budget, not unmatched grid resolutions.

Provisional decision gate: retain adaptive field only if it yields a repeatable advantage in a relevant workload (e.g. materially lower memory at matched field accuracy, or lower repeated-query cost), without unacceptable correctness regressions. Select numerical thresholds before running the mesh benchmark.

## Gate 3 — agent value
Use identical model checkpoint, tools except spatial representation, instructions, task seeds, token/time/worker budgets and hardware. Compare direct Blender tools, uniform field and adaptive field. Include text-only tasks, existing mesh edits and optional reference-guided tasks. Hold out unfamiliar objects and use independent evaluation of geometric correctness, shape completeness, constraint preservation and artistic quality. Record failed runs, tokens, wall time, peak RAM/VRAM, and repair attempts. Repeat multiple seeds and report uncertainty. Do not equate reference-view similarity with complete 3D fidelity.

Do not advance native migration or multi-platform work based solely on synthetic performance. A failed hypothesis is a valid research outcome.

## Paired construction trial runner

Create a fixture file containing a JSON list of objects with a `goal` and an optional
`reference` path relative to the fixture file. Use held-out tasks and repeat any
fixtures that need multiple runs. Track geometric and artistic criteria independently.

```powershell
python -m benchmarks.construction_benchmark fixtures.json outputs/construction-benchmark --blender "$blender" --server-exe "$llama" --server-model "$model" --telemetry
```

The runner alternates trial order and holds the task, model, tool access, runtime
configuration and budgets fixed. The comparison tests the planning loop against the
direct loop. It retains failures and records wall time, accepted revisions, reviewer
decisions, and resource samples when enabled. Compare the review outputs with an
independent human judgment before using them as a claim about artistic quality.
