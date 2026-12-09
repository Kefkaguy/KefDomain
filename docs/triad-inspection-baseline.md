# First end-to-end triad inspection

Contributor-reported run: `outputs/triad/bench-001`, from the generic bench candidate `run-w7yhm54b` and calibrated inspection `run-amjwxz1i`, positive-Y view.

## Results

| Requested feature | Molmo output | Blender first visible hit | Qwen interpretation |
| --- | --- | --- | --- |
| Seat surface | (199.3043, 220.1739) | seat; world Z = 2.40000057 | seat |
| Backrest panel | (182.6087, 136.6957) | backrest | backrest |
| One supporting leg | No valid point | No hit | unresolved |

Two of three requested targets localized to the expected object IDs. Both returned points intersected the correct named mesh. Qwen returned all three findings without inventing an ID; the source hashes remained unchanged. The backrest description called the panel vertical despite its measured 10-degree inclination. The report retains semantic_accuracy_verified=false: this is a small known-scene case, not an independent evaluation.

The two stages completed with a manual llama-server stop/restart to release GPU memory. The experiment verifies the data handoff from Molmo to Blender to Qwen, not concurrent inference or an autonomous three-model editing loop.

Image SHA-256: `7f175b728b744b278e8120a5f03b6aacfac88c28fb34cc4392a2676524b4164f`.

Molmo review SHA-256: `b532a511a376cd65a2c77004bdd6203f1f9810f65c9f3404b5b165e7c516d89a`.

## Next gate

Use the grounded object identity to constrain a real scene edit, preserve other objects, and explicitly refuse unresolved targets. Compare with a Qwen-only baseline on matched tasks later. Automatic model switching, repeated localization across views, segmentation-based grounding, full collision checks, external-image reconstruction and independent benchmarks remain pending.
