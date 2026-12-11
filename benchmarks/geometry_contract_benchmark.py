"""Deterministic valid and defective geometry contract regression fixtures."""

import json
from time import perf_counter

from src.geometry_contracts import certify_mesh
from src.scene_mesh import TriangleMesh


def run():
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    triangles = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    rows = []
    for scale in (.001, 1, 1000):
        for name, faces, kind, expected in [
            ("closed", triangles, "solid", "certified"),
            ("hole", triangles[:3], "solid", "invalid"),
            ("inverted", [(a, c, b) for a, b, c in triangles], "solid", "invalid"),
            ("surface", triangles[:1], "surface", "certified"),
        ]:
            # The surface fixture uses only the three vertices referenced by its face.
            points = [(x * scale + 3, y * scale - 2, z * scale + 4) for x, y, z in vertices]
            if name == "surface":
                points, faces = points[:3], [(0, 1, 2)]
            start = perf_counter()
            report = certify_mesh(TriangleMesh(points, faces), kind)
            row = {"fixture": name, "scale": scale, "expected": expected,
                   "actual": report["status"], "seconds": perf_counter() - start,
                   "pairs": report["pairs_visited"]}
            if row["actual"] != expected:
                raise AssertionError(row)
            rows.append(row)
    print(json.dumps({"passed": len(rows), "fixtures": rows}, indent=2))


if __name__ == "__main__":
    run()
