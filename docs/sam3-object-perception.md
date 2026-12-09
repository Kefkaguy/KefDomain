# SAM 2.1 / SAM 3 object-aware reconstruction

Opt in using KEFDOMAIN_SAM_PYTHON (separate CUDA Python environment with
Transformers SAM2 or SAM3 support), KEFDOMAIN_MOGE_PYTHON and KEFDOMAIN_MOGE_SEED=0.
Use --mode python --spatial-feedback --trust-remote-code with a managed local
llama-server. Existing non-SAM runs are unchanged.

Sequence: MoGe -> Molmo3 semantic inventory and grounding -> SAM -> Qwen modeling.
Default backend: sam2, checkpoint facebook/sam2.1-hiera-large (public weights).
Set KEFDOMAIN_SAM_BACKEND=sam3 to select the optional gated SAM3 backend.
SAM2 uses one independently prompted mask per grounded Molmo point; missed
or incorrect Molmo points can cause missed or mislabeled instances.
Each perception worker exits before the next GPU model loads. Molmo provides
object concept names and visible shape descriptions; SAM locates instances.
Molmo uses the existing pinned, cached checkpoint in the project Python
by default (optional KEFDOMAIN_MOLMO_PYTHON overrides the executable).
It does not estimate depth or normals in this mode. Invalid inventories are
retried once then rejected, with raw responses under molmo/. No Qwen fallback. The SAM3 checkpoint defaults to facebook/sam3 and may require model
access approval and Hugging Face authentication. No token belongs in Git.
SAM uses the exact RGB image stored with the MoGe map. The graph and masks
are saved under sam/; scripts receive geometry, objects and scene_graph.
One common normalization is used for every instance. Measurements concern
visible samples, not verified full physical dimensions.

Each detected instance gets an obj_NNN identifier. Use named independent mesh
objects (or multiple pieces with the same prefix) and retain separate transforms
for repeated props. Coverage is a structural heuristic; a name match does not
prove semantic or visual accuracy. On finish, require at least two separately
named meshes if two high-score nonoverlapping masks exist. False positives,
missed objects, background and ambiguous part/whole masks remain possible.
The graph has at most 48 instances and 12 concepts. No asset-specific templates.
SAM integration is optional and fails explicitly if requested but unavailable.

Python proposals still require explicit review before running. Background
Blender is not an OS sandbox. Never approve code that accesses unrelated files,
network, processes, or modifies the host environment.
