# First grounded topology operation

## Verified managed handoff baseline

Contributor run `outputs/managed_tasks/bench-002` completed using the existing calibrated positive-Y bench view. Molmo returned one valid point, Blender resolved the backrest ID, Qwen proposed the requested resize, and Blender measured local dimensions [6, 0.30000001192092896, 3.5] from [6, 0.25, 3.5]. All five protected objects retained their measured geometry summaries; the source was unchanged. The managed server shutdown was reported successful.

Recorded stage seconds: perception/grounding 34.084; server startup 37.920; reasoning 16.222; editing/rendering/verification 28.029. Sum 116.255 seconds, excluding unrecorded overhead. The positive-Y candidate render was supplied by the contributor. This is one fixture and does not establish general reliability.

## Next experiment: bevel

A new operation mode explicitly authorizes Qwen to choose an all-edge bevel on a grounded original box mesh. The parameter contract bounds the width to 0.001 through 20% of the smallest local extent, and segments to integers 1–6. Blender applies a real baked bevel, preserving the target's primitive specification and local extents. Validation checks increased topology counts, manifold edge incidence, reduced positive enclosed volume, target transform, and protected mesh coordinate/connectivity/transform fingerprints. The source is kept immutable, and candidate files and views are saved separately.

The operation is selected by the caller for this first experiment; Qwen selects the parameters. It is not yet a general-purpose dynamic tool chooser. The target must be a six-face box, and the operation does not certify exact bevel width, material identity, collision clearance, structural safety, or artistic quality. General operation history and topology-aware repeated edits still need a durable design.

Run with the existing calibrated bench inspection and the installed server executable:

```powershell
.\.venv\Scripts\python.exe scripts/run_grounded_task.py --inspection outputs/generic_inspections/run-amjwxz1i --view positive_y --target "seat surface" --operation bevel --goal "Soften the sharp seat edges with a subtle rounded bevel using three segments. Preserve the overall dimensions and other objects." --output outputs/managed_tasks/bench-bevel-001 --blender "$blender" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --trust-remote-code
```

Local lint, unit tests and Blender runtime verification for the new topology path are pending.
