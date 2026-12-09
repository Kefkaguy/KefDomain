# Phase 0 feasibility protocol

Target machine (reported 2026-12-08): RTX 5060 Ti 16 GB, 31.65 GiB RAM, Windows, NVIDIA driver 596.21, Python 3.11.18 via uv. CUDA 13.2 in nvidia-smi describes driver support, not the installed PyTorch runtime.

## Acceptance gates

- CUDA FP32 and BF16 operations execute correctly on the GPU.
- Record model checkpoint revision, package versions, inference precision, inputs, latency, peak allocated/reserved VRAM and failures.
- Test Molmo independently: captioning, pointing, segmentation, depth and normals on known references where supported.
- Establish a higher-precision baseline before measuring quantization tradeoffs.
- No claims of successful inference until local execution evidence exists.

Keep raw model weights and large outputs outside Git. Only small, shareable benchmark fixtures should be committed.

Official references: https://huggingface.co/allenai/Molmo3-4B and https://pytorch.org/get-started/previous-versions/.
