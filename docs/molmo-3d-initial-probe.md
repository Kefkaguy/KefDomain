# Initial 3D probe — 2026-12-08

Contributor-provided terminal output, not independently rerun. Revision 652d8f8166420a34bab1cde0a841290eb1c43f4d, BF16, fixture run-t8f6gt0h, report run-ki4wpgdx. Four tasks: both depth outputs -1.0; both normals null with flag 1. Valid numerical measurements 0/4. All requested coordinates returned within 2 pixels. Latencies 2.403, 1.233, 1.238, 1.191 s. Peak reserved 10.633 GiB. Ruff passed.

The response types and locations were decoded, but no usable measurements were emitted. Do not interpret these as metric errors or as proof the model cannot estimate depth in general. Model card documents positive depth and numeric normal examples for coffee.png. Causes remain unknown: image domain, prompts, checkpoint/runtime behavior, or a combination. The next diagnostic uses the official sample image and its documented point queries plus referred-object queries and compares with the synthetic fixture. It measures output availability, not accuracy or reliability. No new model download required.

Official model card: https://huggingface.co/allenai/Molmo3-4B
Control image: https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/coffee.png
