# KefDomain

KefDomain is an experimental, model-independent spatial intelligence framework for autonomous 3D modeling and verification.

## Initial objective

Generate an editable low-poly forest planet in Blender from a reference image, validate its geometry, and iteratively correct defects. This is a research objective, not an implemented capability.

## Phase 0

1. Establish the repository and isolated Python environment.
2. Verify CUDA execution and evaluate Molmo 3 4B independently.
3. Verify headless Blender modeling, rendering and export, then Blender MCP.
4. Connect a configurable reasoning model.

## Local development (Windows PowerShell)

Install Git and uv, then run:

```powershell
uv python install 3.11
uv venv --python 3.11
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe scripts/check_cuda.py
```

CUDA and model performance must be verified on the target hardware before further integration. Never commit secrets, model weights or generated research outputs.

## Research principles

Model independence, deterministic geometry, reproducible experiments, bounded execution and evidence-based evaluation. Blender is authoritative for exact scene geometry; visual model outputs are estimates.

## Status and licensing

Pre-alpha. No public software license has been selected yet.
