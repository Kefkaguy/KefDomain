"""Mesh the observed surface in an aligned MoGe image and depth map."""

import json

import numpy as np
from PIL import Image

from src.reference_reconstruction import Evidence, blender_axes
from src.spatial_transaction import digest


def load_surface_evidence(run):
    folder = run / "moge"
    image, maps = folder / "input.png", folder / "geometry.npz"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    hashes = {"image": digest(image), "maps": digest(maps)}
    if report.get("completed") is not True or report.get("maps_sha256") != hashes["maps"]:
        raise ValueError("Saved MoGe report and geometry do not match")
    with np.load(maps, allow_pickle=False) as data:
        points, valid, rgb, k = (data[name] for name in ("points", "valid", "rgb", "intrinsics"))
    with Image.open(image) as opened:
        width, height = opened.size
        if not np.array_equal(np.asarray(opened.convert("RGB")), rgb):
            raise ValueError("Saved reference pixels and MoGe geometry do not match")
    if (points.shape != (height, width, 3) or valid.shape != (height, width)
            or valid.dtype != bool or k.shape != (3, 3) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[[0, 1], [1, 0]], 0)
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("Invalid aligned point map, mask or camera intrinsics")
    valid &= np.isfinite(points).all(axis=2) & (points[..., 2] > 0)
    return Evidence(points, valid, rgb, k, {"visible_surface": valid}, hashes)


def sample_surface(evidence, valid, *, stride):
    points = evidence.points
    height, width = valid.shape
    if valid.sum() < 16:
        raise ValueError("Not enough valid depth to mesh a visible surface")
    y, x = np.mgrid[:height:stride, :width:stride]
    count = x.shape[1]
    m = valid[y, x].ravel()
    grid = points[y, x].reshape(-1, 3).astype(float)
    idx = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    a, b, c, d = idx, idx + 1, idx + count, idx + count + 1
    faces = np.concatenate((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
    faces = faces[m[faces].all(axis=1)]
    # Require valid pixels along the triangle edges, even between sampled vertices.
    yy, xx = y.ravel()[faces], x.ravel()[faces]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        for step in range(1, stride):
            inside = valid[(yy[:, i] * (stride - step) + yy[:, j] * step) // stride,
                           (xx[:, i] * (stride - step) + xx[:, j] * step) // stride]
            faces, yy, xx = faces[inside], yy[inside], xx[inside]
    # Derive a local jump threshold from camera sampling rather than spanning occlusions.
    triangle = grid[faces]
    z = triangle[..., 2]
    median_depth = np.median(z, axis=1)
    footprint = stride * median_depth / (width * evidence.intrinsics[0, 0])
    edges = np.roll(triangle, -1, axis=1) - triangle
    lengths = np.linalg.norm(edges, axis=2).max(axis=1)
    area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    faces = faces[(lengths <= 12 * footprint) & (np.ptp(z, axis=1) <= .08 * median_depth)
                  & (area > 1e-6 * lengths ** 2)]
    if not len(faces):
        raise ValueError("No usable triangles after depth continuity checks")
    used, ids = np.unique(faces, return_inverse=True)
    return grid[used], ids.reshape(-1, 3), y.ravel()[used], x.ravel()[used]


def visible_surface(evidence, image):
    height, width = evidence.valid.shape
    stride = max(2, int(np.ceil(np.sqrt(evidence.valid.size / 55000))))
    grid, faces, y, x = sample_surface(evidence, evidence.valid, stride=stride)
    lo, hi = np.min(grid, axis=0), np.max(grid, axis=0)
    center, scale = (lo + hi) / 2, (hi - lo).max() / 2
    camera = {"origin": blender_axes(-center / scale).tolist(), "intrinsics": evidence.intrinsics.tolist(),
              "width": width, "height": height, "surface_texture": True}
    uv = np.column_stack(((x + .5) / width, 1 - (y + .5) / height))
    return {"schema_version": 1, "evidence": evidence.provenance, "camera": camera,
            "fit": {"scale_cv": float(scale), "center_cv": center.tolist(), "grid_stride_px": stride},
            "requested_ids": ["visible_surface"], "skipped": {}, "objects": [{
                "id": "visible_surface", "kind": "observed_surface", "texture": str(image),
                "vertices": blender_axes((grid - center) / scale).tolist(),
                "faces": faces.tolist(), "uv": uv.tolist(),
            }]}
