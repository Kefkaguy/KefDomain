# Reference pilot 001 and coastal geometry

## Observed reference workflow result

The contributor's pilot-001 completed from an external JPEG (source SHA256 0eeca23192053e7e2d678de6091a9db8e9f50a94a492588ff0847f4b24b4f2f8). The reference showed blue oceans, tan and green continents, varied trees and a studio ground shadow. The old toolset supported no water, so it could not reproduce the most salient features. Molmo's reference caption identified the blue sphere and brown landmasses; the initial Qwen plan was the default dry specification. The three scenes all passed existing anchor, orientation, spacing and terrain edge-incidence checks, and each yielded five distinct grounded tree IDs. They do not establish collision clearance or semantic accuracy on arbitrary images.

| Scene | Trees | Triangles | Decision |
| --- | ---: | ---: | --- |
| Initial | 70 | 7920 | Retained |
| Iteration 1 | 120 | 12640 | Both review orders preferred initial |
| Iteration 2 | 45 | 6920 | Inconsistent review; both responses chose left |

No revisions were accepted. The visual comparison panels also placed the reference subject at a much smaller scale than generated subjects. Neither the reviewer nor the metric establishes visual fidelity. Preserve this run as a negative reference-quality result, not a successful reconstruction or a scientific benchmark. The logged subprocess durations exclude Qwen planning, review and startup. The new runner records total elapsed time as well.

## Phase 1: OceanGen and land-aware FloraScatter

The existing planet specification now accepts ocean_coverage from 0 to 0.70, default 0 to preserve the original dry planet. A seeded continent field and fixed 4096-direction equal-area sampling approximate a sea-level threshold. Crossed icosphere triangles are clipped on the shared edge intersections, triangulated and joined into one closed exterior mesh. Water vertices are located at the sea-level radius; dry land vertices are raised with bounded relief. Ocean, sand and vegetation materials mark actual faces; the water is an editable part of the terrain mesh, not a separate fluid or ocean-floor simulation. The coastline shape is procedural, not reconstruction of Earth's geographic outlines.

FloraScatter rejects candidate directions within the field margin or on actual water faces, then uses the existing surface-normal placement. Validation measures angular water coverage from the generated triangle solid angles and checks a five-percentage-point tolerance, presence of land and water, ocean vertex radius, terrain edge incidence and tree anchors. It does not prove tree crowns cannot overhang water or that unrelated meshes do not intersect. The legacy art plan schema remains unchanged; the reference planner has an extended ocean coverage field. The new tests cover independent subdivided-sphere fixtures, deterministic scatter, invalid coverage and schema validation.

Run the deterministic fixture before spending GPU inference time:

```powershell
& $blender --background --factory-startup --python-exit-code 1 --python scripts/generate_forest_planet.py -- --spec configs/coastal_planet.json --output-dir outputs/forest_planet/coastal-001
```

This fixture requests 50% angular ocean coverage, 45 trees and radius 3; expect both water and land faces, all anchors on land, no terrain edge-incidence issues, measured coverage within 5 percentage points, and successful exports. Use the report and three renders as evidence. It is not the AI-selected reconstruction. Then run the existing reference CLI against the same source image in a fresh pilot-002 output directory. Do not force the model to choose a specific coverage; record what it actually chooses.

Local lint, tests and Blender integration for this change are pending. Remaining master-plan gates: collision/contact checks, degenerate geometry and material validation, full planet export/reimport, provider configuration, reference-aware visual metrics and the five-scene pilot. More elaborate tree shapes, studio presentation and independent image alignment are needed for visual fidelity; the current addition specifically closes the ocean/coastline capability gap.
