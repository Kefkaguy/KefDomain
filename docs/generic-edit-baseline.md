# Generic saved-scene editing

The contributor's run-fdc0yc3f created a six-box bench from a natural-language request. The plan contains a 6 x 2 x 0.3 seat centered at z=4.5, a tilted panel backrest at negative Y, and four 4.35-high legs. The supplied render confirms a recognizable but disproportionately tall seat and largely rear-facing view. Basic geometry validation passed according to the creation command. This is not a structurally validated or realistically proportioned bench.

New generic edit contract: upsert complete specs for existing or added IDs, remove existing IDs, preserve omitted objects. The Blender worker opens the saved generated scene with scripts disabled, checks IDs and basic source geometry, modifies existing meshes for same-primitive edits, replaces objects when their primitive type changes, adds/deletes requested objects, and rebuilds the studio lighting and camera. It writes a separate candidate. The original BLEND, report and render hashes are checked before and after. Not designed for arbitrary third-party blend files. Source geometry checks do not prove file integrity before the edit.

Test:

    python scripts/edit_generic_scene.py --run outputs/generic_scenes/run-fdc0yc3f/scene --blender "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" --goal "Correct the proportions of this park bench and make its seat, backrest and supporting legs coherent. Preserve the wooden style and make the front visible."

The planner receives the original render, current object specs and measured world-space AABBs. Qwen selects the patch and reviews the resulting render. No bench-specific rules, arbitrary code, independent artistic acceptance test, collision checks, load-bearing analysis or general topology editing. The source remains the selected baseline until a person or separate evaluation compares the candidate. The edit runtime and new tests require local verification.
