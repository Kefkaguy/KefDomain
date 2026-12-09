# Verified topology baseline and automatic tool selection

The managed bench bevel run `outputs/managed_tasks/bench-bevel-001` completed. Molmo selected one valid pixel, Blender resolved it to `seat`, and Qwen chose a width of 0.05 and 3 segments. The seat kept its local dimensions [6, 2, 0.30000001192092896]; vertices increased from 8 to 96, faces from 6 to 98, triangles from 12 to 188, and volume decreased from 3.6000001430511475 to 3.5794629088730923. All five protected mesh fingerprints remained identical, source artifacts were unchanged, and the owned server was stopped according to the report. Recorded stage durations were 31.834, 38.894, 18.999 and 25.771 seconds (sum 115.498). This is one successful topology experiment, not a general accuracy result.

## New capability: automatic routing

The grounded editor and managed runner accept `--operation auto`. Qwen sees the calibrated image and target-specific evidence, then selects from an explicit allowlist: primitive attribute changes, bevel if the target appears to be an original box, or unsupported. The existing strict planner and Blender worker still enforce authorization and geometric validation. The router cannot supply arbitrary code or target a different object. An optional independent `--expect-operation` test gate rejects an incorrect choice before execution; the expected operation is not included in the model prompt. Unsupported requests stop without a candidate. Multi-step tool chains and topology-aware operation histories remain future work.

## Next asset: new cargo crate

Use `scripts/prepare_scene.py` to manage one Qwen session for creation and calibrated multi-view inspection. It takes a natural-language design goal, creates an isolated scene, measures four views, asks Qwen to choose a preferred view, then shuts down its own server.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_scene.py --goal "Design a stylized science-fiction cargo crate with a dark gray box body, a distinct bright orange rectangular box lid on top, two front latches, side handles and corner feet. Use 8 to 10 editable primitives and coherent proportions. Keep the orange lid clearly visible." --output outputs/prepared_scenes/crate-001 --blender "$blender" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"
```

Inspect the contact sheet and confirm the orange lid exists and is visible in the chosen view. If it does not exist, treat this as a construction failure rather than editing a guessed target.

```powershell
$view = (Get-Content outputs/prepared_scenes/crate-001/preparation_report.json -Raw | ConvertFrom-Json).review.preferred_view
.\.venv\Scripts\python.exe scripts/run_grounded_task.py --inspection outputs/prepared_scenes/crate-001/inspection --view $view --target "bright orange lid on top of the crate" --operation auto --expect-operation bevel --goal "Round off the sharp edges of the orange lid while preserving its overall size, position, color and all other objects." --output outputs/managed_tasks/crate-auto-001 --blender "$blender" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --trust-remote-code
```

The chosen view may need manual adjustment if the lid is occluded. Verify the actual grounded ID against the creation plan and inspect the output render. Successful geometry checks do not prove semantic target accuracy, exact artistic quality, or collision clearance. New routing and preparation paths await local unit tests, lint and runtime verification.
