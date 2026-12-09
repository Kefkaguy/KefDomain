"""Validate actual CUDA execution before downloading model weights."""
import json
import platform
import sys

import torch


def main() -> int:
    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        if not report["cuda_available"]:
            raise RuntimeError("CUDA unavailable")
        device = torch.device("cuda:0")
        free, total = torch.cuda.mem_get_info(device)
        report.update(
            gpu=torch.cuda.get_device_name(device),
            compute_capability=list(torch.cuda.get_device_capability(device)),
            compiled_architectures=torch.cuda.get_arch_list(),
            free_vram_gib=round(free / 2**30, 3),
            total_vram_gib=round(total / 2**30, 3),
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
        x = torch.ones((128, 128), device=device, dtype=torch.float32)
        result = x @ x
        torch.cuda.synchronize(device)
        report["fp32_matmul_pass"] = bool(torch.all(result == 128).item())
        if report["bf16_supported"]:
            y = x.to(torch.bfloat16)
            result = y @ y
            torch.cuda.synchronize(device)
            report["bf16_matmul_pass"] = bool(torch.all(result == 128).item())
        else:
            report["bf16_matmul_pass"] = False
        report["passed"] = report["fp32_matmul_pass"] and report["bf16_matmul_pass"]
    except (RuntimeError, ValueError, OSError) as exc:
        report["error"] = str(exc)
        report["passed"] = False
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
