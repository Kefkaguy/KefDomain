"""MoGe-3 geometric perception. GPU imports are confined to the worker CLI."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

MODEL = "Ruicheng/moge-3-vitg"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def validate_maps(points, depth, mask, intrinsics, normal, shape):
    import numpy as np

    h, w = shape
    if (points.shape != (h, w, 3) or depth.shape != (h, w)
            or mask.shape != (h, w) or normal.shape != (h, w, 3)
            or intrinsics.shape != (3, 3)):
        raise ValueError("Unexpected MoGe output shapes")
    if mask.dtype != np.bool_:
        raise ValueError("Expected a binary validity mask")
    if (not np.isfinite(intrinsics).all() or intrinsics[0, 0] <= 0
            or intrinsics[1, 1] <= 0):
        raise ValueError("Invalid estimated camera intrinsics")
    valid = mask & np.isfinite(points).all(axis=-1) & np.isfinite(depth) & (depth > 0)
    valid &= np.isclose(points[..., 2], depth, rtol=1e-4, atol=1e-6)
    if not valid.any():
        raise ValueError("No valid 3D samples returned by MoGe")
    norm = np.linalg.norm(normal, axis=-1)
    normal_valid = valid & np.isfinite(normal).all(axis=-1) & (norm > 0.5) & (norm < 1.5)
    return valid, normal_valid


def seed_mesh(points, valid):
    """Coarse open visible-surface seed; within current 128-vertex/face registry caps.

    Does not segment objects, close occlusions, or infer hidden geometry.
    Entire valid-view region may include background. Never silently bridge invalid pixels.
    """
    import numpy as np

    ys, xs = np.where(valid)
    if not len(xs):
        return None
    rows = np.unique(np.rint(np.linspace(ys.min(), ys.max(), 9)).astype(int))
    cols = np.unique(np.rint(np.linspace(xs.min(), xs.max(), 9)).astype(int))
    raw, faces = [], []
    index = {}
    for iy, y in enumerate(rows):
        for ix, x in enumerate(cols):
            if valid[y, x]:
                index[iy, ix] = len(raw)
                raw.append(points[y, x].astype(np.float64))
    for iy in range(len(rows) - 1):
        for ix in range(len(cols) - 1):
            corners = [(iy, ix), (iy, ix+1), (iy+1, ix), (iy+1, ix+1)]
            if any(c not in index for c in corners):
                continue
            y0, y1 = rows[iy:iy+2]
            x0, x1 = cols[ix:ix+2]
            region = valid[y0:y1+1, x0:x1+1]
            if not region.all():
                continue
            z = points[y0:y1+1, x0:x1+1, 2]
            # Reject sharp depth jumps anywhere inside the sampled cell.
            if (np.any(np.abs(np.diff(z, axis=0)) > 0.08 * np.maximum(z[:-1], z[1:]))
                    or np.any(np.abs(np.diff(z, axis=1)) > 0.08 * np.maximum(z[:, :-1], z[:, 1:]))):
                continue
            a, b, c, d = (index[k] for k in corners)
            for tri in ((a, c, b), (b, c, d)):
                p, q, r = (raw[k] for k in tri)
                edges = [np.linalg.norm(q-p), np.linalg.norm(r-p), np.linalg.norm(r-q)]
                if min(edges) > 0 and np.linalg.norm(np.cross(q-p, r-p)) > 1e-7 * max(edges)**2:
                    faces.append(tri)
    if not faces:
        return None
    used = sorted({i for f in faces for i in f})
    remap = {old: new for new, old in enumerate(used)}
    camera = np.stack([raw[i] for i in used])
    # Right-handed CV camera -> Blender axes (x, z, -y).
    world = camera[:, [0, 2, 1]] * np.array([1, 1, -1])
    center = (world.min(axis=0) + world.max(axis=0)) / 2
    extent = float(np.ptp(world, axis=0).max())
    if not np.isfinite(extent) or extent <= 0:
        return None
    world = (world - center) * (2.0 / extent)
    return {"vertices": world.tolist(), "faces": [[remap[i] for i in f] for f in faces],
            "frame": "Blender (CV x, CV z, -CV y), centered, max extent 2",
            "source_center_blender_axes": center.tolist(), "scale": 2.0 / extent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--resolution-level", type=int, choices=range(10), default=4)
    parser.add_argument("--refine-steps", type=int, choices=range(4), default=3)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--fov-x", type=float)
    args = parser.parse_args()
    if not 64 <= args.max_side <= 2048:
        parser.error("max-side must be between 64 and 2048")
    if args.fov_x is not None and not 0 < args.fov_x < 180:
        parser.error("fov-x must be between 0 and 180 degrees")
    source = args.reference.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        parser.error("Output directory must be new")
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from moge.model.v3 import MoGeModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the MoGe environment")
    start = perf_counter()
    source_hash = sha256(source)
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    original_size = image.size
    image.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
    w, h = image.size
    rgb = np.asarray(image).copy()
    # Official API uses RGB CHW float32, with mixed precision selected by infer().
    torch.cuda.reset_peak_memory_stats()
    model = MoGeModel.from_pretrained(args.checkpoint).to("cuda").eval()
    tensor = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float32).permute(2, 0, 1) / 255
    with torch.inference_mode():
        result = model.infer(tensor, resolution_level=args.resolution_level,
                             refine_steps=args.refine_steps, use_fp16=True, fov_x=args.fov_x)
    torch.cuda.synchronize()
    arrays = {k: result[k].detach().cpu().numpy() for k in
              ("points", "depth", "normal", "mask", "intrinsics")}
    for key in ("points", "depth", "normal", "intrinsics"):
        arrays[key] = arrays[key].astype(np.float32)
    valid, normal_valid = validate_maps(arrays["points"], arrays["depth"], arrays["mask"],
                                        arrays["intrinsics"], arrays["normal"], (h, w))
    arrays["valid"] = valid
    arrays["normal_valid"] = normal_valid
    arrays["rgb"] = rgb
    # Keep raw invalid values in NPZ with explicit masks. Never use them in JSON.
    depth = arrays["depth"]
    lo, mid, hi = (float(v) for v in np.percentile(depth[valid], [5, 50, 95]))
    preview = np.zeros((h, w), np.uint8)
    preview[valid] = (np.clip((depth[valid]-lo)/max(hi-lo, 1e-8), 0, 1)*255).astype(np.uint8)
    npreview = np.zeros((h, w, 3), np.uint8)
    npreview[normal_valid] = (np.clip(arrays["normal"][normal_valid]*0.5+0.5, 0, 1)*255).astype(np.uint8)
    mesh = seed_mesh(arrays["points"], valid)
    # Small deterministic sample for Qwen, never a substitute for the full map.
    ys, xs = np.where(valid)
    samples = []
    for i in np.unique(np.rint(np.linspace(0, len(xs)-1, min(12, len(xs)))).astype(int)):
        y, x = int(ys[i]), int(xs[i])
        row = {"pixel": [x, y], "xyz_camera": arrays["points"][y, x].round(5).tolist()}
        if normal_valid[y, x]:
            row["normal_camera"] = arrays["normal"][y, x].round(4).tolist()
        samples.append(row)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "geometry.npz", **arrays)
    image.save(output / "input.png")
    Image.fromarray(preview).save(output / "depth.png")
    Image.fromarray(npreview).save(output / "normal.png")
    Image.fromarray(valid.astype(np.uint8)*255).save(output / "valid_mask.png")
    if mesh:
        write_json(output / "seed_mesh.json", mesh)
    report = {"completed": True, "provider": "moge-3", "checkpoint": args.checkpoint,
              "image_sha256": source_hash, "original_resolution": list(original_size),
              "resolution": [w, h], "coordinate_frame": "OpenCV camera: x right, y down, z forward",
              "intrinsics_normalized": arrays["intrinsics"].tolist(), "valid_pixels": int(valid.sum()),
              "valid_normals": int(normal_valid.sum()), "pixel_count": h*w,
              "estimated_depth_percentiles_m": [lo, mid, hi], "samples": samples,
              "seed": ({k: v for k, v in mesh.items() if k not in ("vertices", "faces")}
                       | {"vertices": len(mesh["vertices"]), "faces": len(mesh["faces"])} if mesh else None),
              "refine_steps": args.refine_steps, "resolution_level": args.resolution_level,
              "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
              "runtime_seconds": perf_counter()-start, "torch_version": torch.__version__,
              "maps_sha256": sha256(output / "geometry.npz"),
              "note": "Estimated visible geometry, not ground truth. Valid mask is not foreground segmentation. "
                      "Perspective and metric scale may be wrong for stylized/orthographic renders."}
    write_json(output / "report.json", report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def observe_moge(python, image, work, timeout):
    """Run separate GPU process so Qwen can load after MoGe exits."""
    image = Path(image).resolve(strict=True)
    work = Path(work).resolve()
    destination = work / "moge"
    cmd = [str(Path(python).resolve(strict=True)), "-u", str(Path(__file__).resolve()),
           "--reference", str(image), "--output", str(destination),
           "--checkpoint", os.environ.get("KEFDOMAIN_MOGE_CHECKPOINT", MODEL),
           "--resolution-level", os.environ.get("KEFDOMAIN_MOGE_LEVEL", "4"),
           "--refine-steps", os.environ.get("KEFDOMAIN_MOGE_REFINE", "3")]
    with (work / "moge.log").open("wb") as log:
        subprocess.run(cmd, check=True, timeout=timeout, stdout=log, stderr=subprocess.STDOUT)
    result = json.loads((destination / "report.json").read_text(encoding="utf-8"))
    if (result.get("completed") is not True or result.get("image_sha256") != sha256(image)
            or result.get("maps_sha256") != sha256(destination / "geometry.npz")
            or not result.get("valid_pixels")):
        raise RuntimeError("Incomplete or mismatched MoGe evidence")
    return result


if __name__ == "__main__":
    main()
