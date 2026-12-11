# KefDomain website design prompt

Copy the following prompt into a design AI to develop the proposed interface.

```text
Design a polished web application for KefDomain, an AI-powered workspace that generates editable 3D scenes from a text prompt and optional reference images.

Create a high-fidelity desktop interface showing a real generation workflow. The example project is a low-poly floating island with a cottage and a tree.

Visual direction
Use a professional dark theme with charcoal backgrounds, subtle borders, readable typography, and restrained teal accents. Make the interface feel spacious and precise, with the 3D scene as the main focus. Avoid excessive cards, decorative gradients, glowing effects, and clutter.

Layout
• Left sidebar — project name, New Scene button, recent projects, and generation history.
• Large central viewport — the generated 3D scene with orbit, zoom, reset camera, shaded/wireframe toggle, and fullscreen controls.
• Right panel — selected object information, a simple scene hierarchy, materials, and useful geometry measurements.
• Bottom creation panel — a large prompt box, optional reference-image thumbnails, and a clear Generate button.

Creation workflow
The user types what they want to create, attaches optional references, and chooses between creating a new scene or modifying the current scene. Keep advanced settings collapsed.

During generation, show the current construction step, elapsed time, and a Stop button. Use understandable progress messages such as “Building the island,” “Adding the cottage,” and “Checking object placement.”

After generation, let the user inspect the result, enter a follow-up instruction, compare revisions, restore an earlier version, and export the scene. Include Blender and GLB export options.

Show these interface states
1. Empty workspace ready for a prompt.
2. Generation in progress with a partially built scene.
3. Completed scene with a selected object and a follow-up edit prompt.

Use realistic labels and concise text. Clearly distinguish completed, interrupted, and failed generations. Keep technical measurements and RAM/VRAM information inside an expandable diagnostics panel.

Deliver the overall layout, typography, color palette, reusable components, and responsive behavior for smaller screens. Prioritize an intuitive path from prompt to generated scene to refinement.
```
