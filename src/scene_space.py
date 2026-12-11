"""Experimental lazy octree samples of certified analytic signed-distance fields.

This is a derived cache, not a mesh engine or an OS memory quota. Providers must
supply a finite 1-Lipschitz signed distance in the same world-coordinate frame.
"""
from collections import OrderedDict
from dataclasses import dataclass
from math import dist, isfinite, sqrt
from typing import Callable

Point = tuple[float, float, float]
Path = tuple[int, ...]


def _point(value) -> Point:
    result = tuple(float(v) for v in value)
    if len(result) != 3 or not all(isfinite(v) for v in result):
        raise ValueError("Expected three finite coordinates")
    return result


def sphere(center: Point, radius: float) -> Callable[[Point], float]:
    center = _point(center)
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Radius must be positive and finite")
    return lambda point: dist(point, center) - radius


def box(center: Point, half_extents: Point) -> Callable[[Point], float]:
    center, half_extents = _point(center), _point(half_extents)
    if min(half_extents) <= 0:
        raise ValueError("Half extents must be positive")

    def distance(point):
        q = tuple(abs(x - c) - h for x, c, h in zip(point, center, half_extents))
        return sqrt(sum(max(v, 0) ** 2 for v in q)) + min(max(q), 0)

    return distance


@dataclass(frozen=True)
class Sample:
    estimate: float
    error_bound: float
    path: Path
    revision: int
    tolerance_met: bool

    @property
    def occupancy(self) -> str:
        if self.estimate - self.error_bound > 0:
            return "outside"
        if self.estimate + self.error_bound < 0:
            return "inside"
        return "unknown"


class SceneSpace:
    """Per-object implicit octree with lazy center samples and bounded LRU."""

    def __init__(self, *, center=(0, 0, 0), half_extent=1.0, max_depth=12,
                 max_cells=4096):
        self.center = _point(center)
        if not isfinite(half_extent) or half_extent <= 0:
            raise ValueError("Half extent must be positive and finite")
        if type(max_depth) is not int or not 0 <= max_depth <= 24:
            raise ValueError("max_depth must be an integer in [0, 24]")
        if type(max_cells) is not int or max_cells < 1:
            raise ValueError("max_cells must be a positive integer")
        self.half_extent = float(half_extent)
        self.max_depth = max_depth
        self.max_cells = max_cells
        self._objects = {}
        self._cache = OrderedDict()
        self.hits = self.misses = self.evictions = 0

    @property
    def cached_cells(self):
        return len(self._cache)

    def register(self, object_id: str, oracle: Callable[[Point], float]) -> int:
        """Register or replace an immutable provider; invalidate old samples."""
        if not isinstance(object_id, str) or not object_id or not callable(oracle):
            raise ValueError("Expected object ID and callable provider")
        previous = self._objects.get(object_id)
        revision = 1 if previous is None else previous[0] + 1
        self.sleep(object_id)
        self._objects[object_id] = (revision, oracle)
        return revision

    def sleep(self, object_id: str, prefix: Path = ()) -> int:
        """Discard cached descendants, retaining the provider for lazy wake."""
        keys = [key for key in self._cache
                if key[0] == object_id and key[1][:len(prefix)] == prefix]
        for key in keys:
            del self._cache[key]
        return len(keys)

    def _sample(self, object_id, path, center, oracle):
        key = (object_id, path)
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        value = float(oracle(center))
        if not isfinite(value):
            raise ValueError("Nonfinite signed distance")
        self.misses += 1
        self._cache[key] = value
        if len(self._cache) > self.max_cells:
            self._cache.popitem(last=False)
            self.evictions += 1
        return value

    def query(self, object_id: str, point: Point, *, tolerance: float,
              uniform_depth: int | None = None) -> Sample:
        """Approximate a distance with a Lipschitz bound, or fixed-depth control.

        Uses the actual point-to-center distance as the conservative error bound.
        Uniform mode descends to the specified depth without sampling parents.
        """
        point = _point(point)
        if not isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Tolerance must be positive and finite")
        if uniform_depth is not None and (
            type(uniform_depth) is not int or not 0 <= uniform_depth <= self.max_depth
        ):
            raise ValueError("Invalid uniform depth")
        revision, oracle = self._objects[object_id]
        center, half = self.center, self.half_extent
        if any(abs(p - c) > half for p, c in zip(point, center)):
            raise ValueError("Point outside Scene Space")
        path = ()
        while True:
            bound = dist(point, center)
            if uniform_depth is None or len(path) == uniform_depth:
                value = self._sample(object_id, path, center, oracle)
                if (uniform_depth is not None or bound <= tolerance
                        or len(path) == self.max_depth):
                    return Sample(value, bound, path, revision, bound <= tolerance)
            half /= 2
            bits = tuple(int(p >= c) for p, c in zip(point, center))
            child = bits[0] | (bits[1] << 1) | (bits[2] << 2)
            path += (child,)
            center = tuple(c + (half if bit else -half) for c, bit in zip(center, bits))
