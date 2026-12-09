# Spatial fixture baseline — 2026-12-08

Contributor terminal report, not independently rerun. Blender 4.5.16 LTS, fixture run-t8f6gt0h. Original/imported GLB triangles: 320/320. Maximum world bounds discrepancy: 0.0 Blender units. This check does not validate full topology, materials, or UVs.

| Reference | Red cube | Blue cube |
| --- | ---: | ---: |
| x normalized | 0.2569444477558136 | 0.6944444179534912 |
| y normalized | 0.5 | 0.5 |
| z depth m | 4.1999993324279785 | 7.011490821838379 |
| ray distance m | 4.329260129840629 | 7.150345752932668 |
| camera normal x | 0 | 0.4161977469921112 |
| camera normal y | 0 | 0.1736481785774231 |
| camera normal z | -1 | -0.8925389647483826 |

The generated scene is square (512 x 512), with horizontal sensor fit. Blender camera angle_y metadata can reflect physical sensor dimensions rather than effective rendered image vertical field of view. Do not use the recorded vertical FOV as calibrated image intrinsics until recomputed from the render projection.

The next probe uses the pinned Molmo revision and encoded reference points, one task per point. An 8-pixel point correspondence tolerance is provisional; it does not guarantee the same surface or exact depth, particularly at discontinuities. Depth is compared against both optical-axis and ray references pending confirmation of upstream definition. Normals use camera x right, y down, z forward; signed angular error is reported. Output validity is not an accuracy pass. No camera metadata or depth labels are provided to the model. Absolute monocular scale is ambiguous. The probe has not been executed locally.
