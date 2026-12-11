"""Deterministic analytic spike; not a Blender or RAM benchmark."""
import json
from math import ceil, log2, sqrt
from random import Random
from time import perf_counter

from src.scene_space import SceneSpace, box, sphere


def run():
    rng = Random(42)
    points = [tuple(rng.uniform(-1, 1) for _ in range(3)) for _ in range(1000)]
    tolerance = 0.025
    depth = ceil(log2(sqrt(3) / tolerance))
    for label, oracle in (("sphere", sphere((0, 0, 0), 0.5)),
                          ("box", box((0, 0, 0), (0.3, 0.4, 0.5)))):
        start = perf_counter()
        truth = [oracle(point) for point in points]
        print(json.dumps({"fixture": label, "mode": "direct", "oracle_calls": len(points),
                          "seconds": perf_counter() - start}))
        for mode, uniform in (("uniform", depth), ("adaptive", None)):
            space = SceneSpace(max_depth=depth, max_cells=4096)
            space.register(label, oracle)
            start = perf_counter()
            samples = [space.query(label, point, tolerance=tolerance, uniform_depth=uniform)
                       for point in points]
            elapsed = perf_counter() - start
            errors = [abs(sample.estimate - actual) for sample, actual in zip(samples, truth)]
            print(json.dumps({"fixture": label, "mode": mode, "seconds": elapsed,
                              "oracle_calls": space.misses, "hits": space.hits,
                              "evictions": space.evictions, "cached_cells": space.cached_cells,
                              "max_error": max(errors),
                              "bounds_hold": all(error <= sample.error_bound + 1e-12
                                                 for error, sample in zip(errors, samples)),
                              "tolerance_met": sum(sample.tolerance_met for sample in samples)}))


if __name__ == "__main__":
    run()
