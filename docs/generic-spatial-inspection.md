# Generic spatial inspection baseline

The contributor's run-w7yhm54b edited the saved six-object bench successfully and confirmed source_unchanged. Leg height changed from 4.35 to 2.1; seat top from 4.65 to 2.4. The candidate remained a rear-facing view because the backrest is on negative Y, the camera is also on negative Y, and the scene editor previously equated camera-side with semantic front. A positive 10-degree X rotation of the backrest's local Z axis leans toward negative Y; visual review claimed forward tilt, which is unsupported relative to the seat center. The review also proposed IDs not found in the scene. No structural validation was performed.

New read-only inspector opens the saved generated scene with scripts disabled, measures local Z axis and bounding-box endpoints in world coordinates, records pairwise AABB separation lower bounds and renders four labeled viewpoints. Camera matrices and image hashes are saved for future grounding. Qwen receives a contact sheet and a compact set of measured object data; returned findings must use existing IDs. The model-review path is limited to 12 objects to manage context. AABB overlap does not prove mesh contact or collision; returned observations remain advisory. Original artifacts are hashed before and after. No modification to the existing model or source render is performed.

Run:

    python scripts/inspect_generic_scene.py --run outputs/generic_edits/run-w7yhm54b/candidate --blender "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" --goal "Identify the best view of the seating area, determine which direction the backrest leans using measured axes, and identify remaining design problems."

This standalone diagnostic is not yet integrated into the generic edit loop. Local tests and runtime checks pending. Next priority: reuse calibrated views to connect Molmo observations to generic object IDs and Blender measurements, then expose these observations through a shared tool interface.
