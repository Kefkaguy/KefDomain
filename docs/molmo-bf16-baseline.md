# Molmo3-4B BF16 baseline — 2026-12-08

Source: contributor-provided local terminal report, not an independently rerun test.
Revision: 652d8f8166420a34bab1cde0a841290eb1c43f4d
Windows, RTX 5060 Ti, 15.928 GiB total VRAM, Python 3.11.18, torch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 5.5.3, accelerate 1.16.0.

- Reconstructed download: 19.5 GB.
- Initial load including download: 277.344 s; peak allocated 9.148 GiB.
- Caption: 5.258 s, peak allocated 10.028 GiB, peak reserved 10.633 GiB. Correct objects and horizontal ordering, incorrect relative vertical positioning (centers both y=240).
- Pointing: 1.374 s, peak allocated 10.027 GiB, peak reserved 10.633 GiB. Prediction (385.39130434782606, 240.69565217391303), target center (384,240), radial distance 1.5555 px approximately. Inside target: true.
- Grounding confidence: 0.9995307227945887; not a calibrated probability of coordinate correctness.
- Dependency check: 47 packages compatible. Ruff: all checks passed after fixes.
- nvidia-smi was sampled after inference exited; not a measurement of peak total GPU usage.

Single fixture and one run per task establish feasibility only. Segmentation, depth, normals, 3D boxes, repeatability and performance on realistic scenes remain unverified. Retain BF16 as baseline before quantization.
