"""Optional reference evidence, kept separate from measured scene geometry."""
import json
from pathlib import Path


class ReferenceSpace:
    def __init__(self, directory):
        self.directory = Path(directory).resolve(strict=True)
        self.maps = self.directory / "moge" / "geometry.npz"
        self.masks = self.directory / "sam" / "object_masks.npz"

    def report(self):
        result = {"source": "estimated_reference", "hidden_geometry": "unknown",
                  "frame": "camera_coordinates_not_aligned_to_scene"}
        for name, path in (("geometry", "moge/report.json"),
                           ("semantics", "molmo/inventory_observation.json"),
                           ("instances", "sam/scene_graph.json")):
            file = self.directory / path
            if file.is_file():
                result[name] = json.loads(file.read_text(encoding="utf-8"))
        return result

    def points(self, *, object_id=None, limit=128):
        if type(limit) is not int or not 1 <= limit <= 512:
            raise ValueError("Reference sample limit must be 1..512")
        import numpy as np

        with np.load(self.maps, allow_pickle=False) as maps:
            valid = maps["valid"].copy()
            if object_id is not None:
                with np.load(self.masks, allow_pickle=False) as masks:
                    matches = np.flatnonzero(masks["ids"] == object_id)
                    if len(matches) != 1:
                        raise KeyError(object_id)
                    valid &= masks["masks"][matches[0]]
            ys, xs = np.where(valid)
            count = len(xs)
            points, normals, rgb = maps["points"], maps["normal"], maps["rgb"]
            normal_valid = maps["normal_valid"]
            samples = []
            for i in np.unique(np.linspace(0, count-1, min(count, limit), dtype=int)):
                x, y = int(xs[i]), int(ys[i])
                samples.append({"pixel": [x, y], "xyz_camera": points[y, x].tolist(),
                                "rgb": rgb[y, x].tolist(),
                                "normal_camera": normals[y, x].tolist() if normal_valid[y, x] else None})
        return {"source": "estimated_reference", "object_id": object_id,
                "valid_count": count, "samples": samples,
                "hidden_geometry": "unknown", "frame": "camera_coordinates"}
