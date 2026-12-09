# Generic modeling baseline

The planet experiment verified local multimodal artistic planning and bounded procedural execution, but the model had only preset-level controls. This milestone gives the model a reusable declarative primitive assembly interface with unique IDs, local dimensions, world locations, Euler rotations and RGB materials. It accepts only four primitives (box, sphere, cylinder, cone) and at most 32 objects. No generated code is executed. The model is responsible for planning all individual objects and their spatial relationships, not choosing a predefined bench or other asset template.

First local test:

    python scripts/create_generic_scene.py --blender "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" --goal "Create a stylized wooden park bench with a seat, backrest and four supporting legs."

Requires the existing local llama.cpp server. Text-only first test isolates generic construction from visual assessment. The fixed Blender executor measures actual local mesh extents, world AABBs, transforms, triangle counts and edge incidence, then exports an editable blend, GLB and hero render. It does not establish semantic correctness, structural stability, collision clearance, or reference fidelity. No object-level in-place edits, MCP server, arbitrary topology operations or autonomous general scene visual refinement yet. Those are later milestones. The generic pipeline is additive and leaves the validated planet experiment unchanged. New code requires local lint, unit tests and Blender execution.
