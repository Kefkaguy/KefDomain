"""Compare actual mesh direct distance queries and cached adaptive samples."""
import json
import random
from time import perf_counter

from src.scene_world import SceneWorld

V = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
T = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def run():
    rng = random.Random(42)
    points = [tuple(rng.random() for _ in range(3)) for _ in range(250)]
    points += points*3
    with SceneWorld(":memory:") as world:
        identity = world.put_mesh("tetrahedron", V, T)["id"]
        start = perf_counter()
        truth = [world.exact(identity, p)["distance"] for p in points]
        print(json.dumps({"mode": "direct_with_winding", "seconds": perf_counter()-start}))
        for adaptive in (False, True):
            world.sleep(identity)
            start = perf_counter()
            rows = [world.query(identity, p, tolerance=.02, adaptive=adaptive) for p in points]
            elapsed = perf_counter()-start
            errors = [abs(a-b["distance_estimate"]) for a, b in zip(truth, rows)]
            print(json.dumps({"mode": "complexity" if adaptive else "tolerance_only",
                              "seconds": elapsed, "max_error": max(errors),
                              "bounds_hold": all(e <= r["error_bound"]+1e-12 for e, r in zip(errors, rows)),
                              "tolerance_met": sum(r["tolerance_met"] for r in rows),
                              **world.stats()}))


if __name__ == "__main__":
    run()
