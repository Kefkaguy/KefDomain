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

## Compare SAM 3 with a saved SAM2 run

Request access to the [official SAM 3 weights](https://huggingface.co/facebook/sam3)
and authenticate Hugging Face in the environment used for inference. Set
`$samPython` to a CUDA Python executable with Transformers SAM 3 support. The
comparison reuses the exact saved MoGe image and point map and SAM2 concepts.

```powershell
.\.venv\Scripts\python.exe scripts/compare_sam3.py `
  --source outputs/sam2-large-857a4e8d --python $samPython `
  --output outputs/sam3-comparison/control
```

For a second run focused on missed foliage and grass, use a new output directory
and append `--planet-prompts --crop 210 40 555 375`. Those coordinates are for
this 768 × 430 image. Masks return to the full image frame so the output can be
passed to the reconstruction command below. `mask_comparison.json` records the
prompts and detection counts. Inspect the overlays to assess actual coverage.

## Find trees with Grounding DINO and SAM2

`scripts/grounded_sam2.py` detects trees with the public Grounding DINO Tiny
checkpoint and uses the boxes to prompt SAM2. Other concepts retain their
original prompts. It writes a new evidence directory with the same MoGe data
and a fresh segmentation overlay and mask archive.

```powershell
.\.venv\Scripts\python.exe scripts/grounded_sam2.py `
  --source outputs/sam2-large-857a4e8d --crop 214 41 552 368 `
  --tiles --threshold 0.18 --output outputs/grounded-sam2/planet-tiled
```

Choose IDs from the new graph before replay. In the first tiled planet trial,
one tree mask covered multiple neighboring crowns and was omitted from the
reconstruction. `tree_boxes.json` records the original detector output.

## Reconstruct from saved evidence

Use `scripts/reconstruct_reference.py` to build an editable scene from an existing
run's `moge/` and `sam/` artifacts. The replay requires Blender and the
`reconstruction` Python extra. Use `--infer-roles --server-model $model` to have
the local vision model choose the spherical support, surface regions, and
attached objects from the reference and detected masks. The worker builds
geometry from the saved evidence. The role plan contains mask IDs only.
The fitter can reclassify a proposed attachment when its measured geometry is
wide, shallow, and follows the spherical support. When the region's color is
distinct, it can recover matching coherent patches in the support mask. The
report logs the correction and added pixel count. Use `--replay-role-plan` with
the same evidence to recheck an earlier model decision.

```powershell
.\.venv\Scripts\python.exe scripts/reconstruct_reference.py `
  --evidence outputs/grounded-sam2/planet-tiled --blender $blender `
  --infer-roles --server-model $model --output outputs/reconstruction/inferred-roles
```

For replay with fixed inputs, the explicit IDs below reproduce the earlier mask
selection. They are specific to that saved run.

```powershell
.\.venv\Scripts\python.exe scripts/reconstruct_reference.py `
  --evidence outputs/sam2-large-857a4e8d --blender $blender `
  --base obj_001 --region obj_002 --region obj_003 --region obj_007 `
  --region obj_012 --region obj_014 --tree obj_004 --tree obj_005 --tree obj_006 `
  --tree obj_008 --tree obj_009 --tree obj_010 --tree obj_011 --tree obj_013 `
  --compare-original --output outputs/reconstruction/planet-001
```

The output contains `scene_spec.json`, `reconstruction_report.json`, and an
`accepted.json` pointer to the Blender scene and preview. The fitted radius is
one Blender unit. Region meshes follow the visible masks, with relief estimated
from local MoGe depths. Attached objects use closed meshes with cross sections
sampled from the mask and depth ranges. Closing a volume fills in the unseen
surface as a modeling assumption. Areas missing from the selected masks remain
missing from the layout.

Fixed camera scores compare Blender ray hits with the selected SAM masks and
the matching MoGe depth samples. These scores measure agreement with estimates.
`--compare-original` also scores the earlier checkpoint from its legacy preview
camera. Both scenes get a separate mask comparison after centering and resizing
their foreground bounding boxes with a uniform scale. This comparison still
depends on viewpoint and the correctness of the source masks and instance IDs.

## Mesh the observed surface of a general reference

For an object without a supported geometric fit, `--visible-surface` builds a
textured triangle mesh from the MoGe point map. It keeps the reference camera
and packs the reference image in the Blender file. This is an open surface of
the observed side, with visible colors and lighting baked into the texture.
Depth discontinuities are left open. The valid depth mask can include background
in cluttered images.

Use `--evidence` with an existing MoGe run. To start from an image, use the
MoGe Python environment and point `KEFDOMAIN_MOGE_CHECKPOINT` to the cached
checkpoint if the model lives outside the standard cache.

```powershell
.\.venv\Scripts\python.exe scripts/reconstruct_reference.py --visible-surface `
  --reference $reference --moge-python $mogePython --blender $blender --output $out
```

## Build closed rectilinear parts

Use `--solids` for objects with mostly perpendicular planar faces. MoGe supplies
the visible geometry and surface directions. The vision model receives the
reference and measured orthogonal views and proposes separately editable solids.
The fitter refines the proposed bounds against the visible depth and silhouette.
Blender rejects open meshes and parts without positive volume. The model can
infer occluded parts, and those parts remain hypotheses from a single view.

```powershell
.\.venv\Scripts\python.exe scripts/reconstruct_reference.py --solids `
  --reference $reference --moge-python $mogePython --server-model $model `
  --blender $blender --output $out
```

The run saves measured views, the model's initial plan, its refined bounds, and
a Blender checkpoint. To rerun a plan, supply `--evidence` for the same MoGe run
and `--replay-solid-plan` pointing to the previous `solid_plan.json`.

## Build the whole visible scene

`--whole-scene` runs MoGe, the pinned Molmo inventory, and SAM 2, then asks the
vision model to assign observed masks to editable parts and groups. The fitter
uses the declared interfaces to align related parts. Blender checks each closed
part, its group, and the evaluated contact gap at every declared interface before
accepting a scene. The report gives part overlap and reference-view foreground
overlap separately from the assembly checks. Hidden geometry remains inferred.
When the model identifies a visible branching network, faceted clusters, or a
curved supporting surface, the fitter uses the mask centerline and depth,
separate lobe samples, or a measured height surface respectively. The report
records inferred connections between branches, foliage, and the support.

```powershell
.\.venv\Scripts\python.exe scripts/reconstruct_reference.py --whole-scene `
  --reference $reference --moge-python $mogePython --trust-remote-code `
  --perception-cache $hfCache --server-model $model --blender $blender --output $out
```

For a faster rebuild, replace `--reference`, `--moge-python`,
`--trust-remote-code`, and `--perception-cache` with `--evidence $earlierRun`.
Add `--assembly-plan $savedPlan` to replay the model's plan with matching
evidence and omit `--server-model`. `--scene-volumes` retains the independent
mask hulls as a diagnostic comparison.
