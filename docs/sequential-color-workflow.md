# Cumulative revisions and bounded color workflow

## Verified sequential topology experiment

The contributor's `outputs/managed_tasks/crate-v2` run used the previously beveled lid candidate as its parent. Molmo located the main body; Qwen chose bevel and proposed the requested 0.08-unit width and three segments. Blender measured unchanged body dimensions [5, 4, 5], vertices 8 to 96, triangles 12 to 188, and reduced volume from 99.99999999999997 to 99.91127214809067. The existing lid retained 188 triangles; all nine protected mesh fingerprints were identical. Parent report and blend hashes matched, source artifacts were unchanged, and managed shutdown was reported successful. Stage seconds 33.728 + 38.881 + 26.947 + 40.663 = 140.219. Latest contributor unit test report before this addition: 138 passed in 0.56 seconds.

## Next experiment: one high-level color goal, several grounded edits

`scripts/run_color_workflow.py` calibrates the input scene, starts an owned Qwen server, and asks Qwen to decompose a high-level color-only goal into at most three distinct visible existing-object edits. After stopping that server, it invokes the managed triad runner for each step, using fresh views of the preceding validated candidate. The planned ID must agree with Blender-grounded identity before any modeling. The optional expected ID set is an independent experimental oracle, not part of the planning prompt.

Each step uses automatic routing with the primitive tool as the independent expected route. It rejects changes to any noncolor attribute, compares all mesh coordinate/connectivity/transform fingerprints against pre-edit measurements, and checks actual Principled BSDF base RGB values. The final comparison checks all geometry fingerprints against the initial measured scene and verifies that only the planned color IDs changed. Failure stops the workflow; intermediate candidates and logs are retained, and the original scene is not overwritten.

Example:

```powershell
.\.venv\Scripts\python.exe scripts/run_color_workflow.py --run outputs/managed_tasks/crate-v2/edit/candidate --view negative_y --goal "Give the crate stronger industrial contrast: make the main body dark charcoal gray and the lid vivid saturated safety orange. Leave every other object's color and all geometry unchanged." --expect-ids body lid --output outputs/color_workflows/crate-v3 --blender "$blender" --server-exe "$llama" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --trust-remote-code
```

This is limited to color changes on one to three visible objects using simple constant shader colors. The caller supplies the view and color-only mode. It does not yet support arbitrary multi-operation planning, automatic view recovery, aesthetic acceptance criteria, or guaranteed reference fidelity. Both planned colors are checked as measured RGB values, but whether they satisfy the user's artistic intent requires visual review. Local tests, lint and runtime execution of the new workflow remain pending.
