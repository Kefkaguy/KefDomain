# Real-photo versus synthetic-scene control — 2026-12-08

Source: contributor terminal output, report outputs/molmo_3d_control/run-tsf1j_k6/report.json; not independently rerun. Model allenai/Molmo3-4B, revision 652d8f8166420a34bab1cde0a841290eb1c43f4d, BF16, peak reserved 10.633 GiB on each task.

| Task | Coffee photo usable / returned | Blender cubes usable / returned |
| --- | --- | --- |
| Given-point depth | 3/3 | 0/2 |
| Given-point normal | 3/3 | 0/2 |
| Object-referred depth | 1/1 | 0/2 |
| Object-referred normal | 1/1 | 0/2 |
| Total | 8/8 | 0/8 |

Coffee depth estimates: center 0.40 m, lower left 0.57 m, upper right 0.83 m, spoon 0.47 m. Ground truth absent; accuracy not established. The synthetic caption identified two cubes and their apparent sizes/positions, but the output was truncated and did not establish physical dimensions. Both synthetic depth methods returned -1; normals null. Negative depth and null normals mean unavailable values per official model card. Do not treat them as numeric geometry. No evidence of a general inference failure. Scene-dependent behavior is supported for these two images only; image style, scale, composition and other factors are confounded.

Design decision: deterministic Blender geometry is authoritative for generated scenes. External image perception is advisory, with explicit provenance and missing values. No retry loop solely to turn an abstention into an estimate. 3D estimates must never be treated as verified geometry. Next: basic box and multi-image availability probes; broader external-image accuracy benchmark deferred.

Official model card: https://huggingface.co/allenai/Molmo3-4B
