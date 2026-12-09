# Grounded object editing: first action experiment

This milestone reuses the successful staged triad inspection rather than loading both GPU models concurrently. The user chooses a semantic target phrase from that run. A unique raycast identity must exist, match Qwen's prior interpretation, and exist in the saved scene. Missing, ambiguous or unresolved targets are blocked before inference or Blender execution.

Qwen receives the calibrated source render, authorized object specification, target-specific ray hits and measured dimensions/axes. It independently proposes a single revised object. Strict validation prohibits changing its ID or primitive, adding/removing objects, or modifying other objects. The existing saved-scene Blender backend executes the edit in a separate directory.

The first test requests a 20% increase in one local dimension of the seat. The optional numeric expectation is a deterministic oracle, not a planner: the model must propose the correct new dimensions. It checks the proposal before execution, then compares Blender's measured dimensions, target transform/topology count and the measured geometry summaries of protected objects afterward. Source artifacts and triad evidence are hashed to detect changes. Four candidate views are rendered, including the same named viewpoint as the source observation; framing is recomputed for the candidate.

```powershell
.\.venv\Scripts\python.exe scripts/edit_grounded_scene.py --run outputs/triad/bench-001 --blender "$blender" --target "seat surface" --goal "Increase the seat's local X dimension by exactly 20 percent. Preserve every other attribute and object." --expect-axis x --expect-factor 1.2
```

Expected result: seat width 6 → 7.2 scene units; all other seat attributes and the five other objects preserved. A second, negative-control command targeting the unresolved supporting leg should reject the operation before any model or Blender call:

```powershell
.\.venv\Scripts\python.exe scripts/edit_grounded_scene.py --run outputs/triad/bench-001 --blender "$blender" --target "one supporting leg" --goal "Increase the leg width."
```

The expected rejection is an intentional nonzero exit, not a regression. Both commands require an existing completed triad run. The positive command needs the local Qwen server running, but no Molmo reload. Generated outputs are isolated under outputs/grounded_edits.

This is a first bounded action integration, not a general autonomous tool agent. Semantic target accuracy is not independently certified, geometry summaries are not full mesh fingerprints, and no collision, structural safety, external-reference fidelity, or aesthetic improvement is proven. Local lint, tests and runtime verification are pending. Automatic model switching and iterative re-perception remain future work.
