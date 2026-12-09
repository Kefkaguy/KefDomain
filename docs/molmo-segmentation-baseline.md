# Molmo3-4B segmentation baseline

Date: 2026-12-08. Source: contributor-provided local terminal report; not independently rerun. Model revision: 652d8f8166420a34bab1cde0a841290eb1c43f4d. BF16, RTX 5060 Ti 16 GB, Windows.

The original inference produced one segmentation mask. The initial evaluator incorrectly rejected it because mm_ids was null. The corrected evaluator at commit b4cf35f assigned the mask to the only input image and replayed the original saved response without repeating inference. No decode errors remained; Ruff passed.

| Metric | Value |
| --- | ---: |
| IoU | 0.9840754939545857 |
| Ground-truth pixels | 20321 |
| Predicted pixels | 20047 |
| True positives (derived) | 20022 |
| False positives (derived) | 25 |
| False negatives (derived) | 299 |
| Inference seconds (original run) | 2.165 |
| Cached model load seconds (original run) | 15.678 |
| Peak allocated GiB (original run) | 10.013 |
| Peak reserved GiB (original run) | 10.633 |

The 0.80 preliminary acceptance threshold passed. This is one simple 512 x 512 synthetic fixture, not a generalization benchmark. Missing image indices may only be inferred automatically when there is exactly one input image. Multi-image grounding, depth, normals, and 3D boxes are still unverified. Next: validate Blender headless execution to enable controlled 3D fixtures.
