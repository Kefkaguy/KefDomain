"""Bounded, Blender-independent forest planet specification and scatter planner."""

import math
import random
from dataclasses import dataclass

ART_CHOICES = {
    "distribution": ("uniform", "groves"),
    "tree_style": ("classic", "varied"),
    "palette": ("green", "autumn"),
    "lighting": ("soft", "cinematic"),
    "terrain_style": ("rolling", "alpine"),
}


@dataclass(frozen=True)
class PlanetSpec:
    seed: int = 42
    radius: float = 3.0
    subdivisions: int = 5
    relief: float = 0.055
    tree_count: int = 70
    min_chord: float = 0.20
    distribution: str = "uniform"
    tree_style: str = "classic"
    palette: str = "green"
    lighting: str = "soft"
    terrain_style: str = "rolling"
    ocean_coverage: float = 0.0

    def __post_init__(self):
        for key, choices in ART_CHOICES.items():
            value = getattr(self, key)
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{key} must be one of {choices}.")
        for key, low, high in (
            ("seed", 0, 2**32 - 1), ("subdivisions", 3, 6), ("tree_count", 0, 300),
        ):
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}].")
        for key, low, high in (
            ("radius", 0.5, 20.0), ("relief", 0.0, 0.12), ("min_chord", 0.12, 0.8),
            ("ocean_coverage", 0.0, 0.70),
        ):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{key} must be a finite number in [{low}, {high}].")


def terrain_radius(direction, spec):
    x, y, z = direction
    phase = (spec.seed % 10000) * 0.013
    field = (
        0.55 * math.sin(5 * x + phase) * math.cos(4 * y - phase)
        + 0.30 * math.sin(7 * z + 2 * x + phase)
        + 0.15 * math.cos(11 * y - 3 * z)
    )
    if spec.terrain_style == "alpine":
        # A bounded ridge field with sharper peaks and broader lowlands.
        ridge = 1 - abs(math.sin(3.5 * x + 2.0 * y - z + phase))
        envelope = (1 + math.sin(2.5 * z - 2.0 * x + phase)) / 2
        peaks = ridge**3 * envelope
        field = 0.30 * field + 0.70 * (2 * peaks - 1)
    return spec.radius * (1 + spec.relief * field)


def scatter_directions(spec, accept=None):
    """Uniform sphere candidates with deterministic bounded rejection."""
    from src.planet_ocean import inland_direction

    rng = random.Random(spec.seed)
    points = []
    for _ in range(max(1000, spec.tree_count * 500)):
        if len(points) == spec.tree_count:
            return points
        z = rng.uniform(-1, 1)
        azimuth = rng.uniform(0, math.tau)
        radial = math.sqrt(max(0, 1 - z * z))
        candidate = (radial * math.cos(azimuth), radial * math.sin(azimuth), z)
        if spec.ocean_coverage and not inland_direction(candidate, spec):
            continue
        if accept is not None and not accept(candidate):
            continue
        if spec.distribution == "groves":
            x, y, z = candidate
            phase = (spec.seed % 1000) * 0.03
            field = (math.sin(4 * x + phase) * math.cos(4 * y) + math.sin(4 * z)) / 2
            density = 0.12 + 0.88 * ((field + 1) / 2) ** 3
            if rng.random() > density:
                continue
        if all(math.dist(candidate, p) >= spec.min_chord for p in points):
            points.append(candidate)
    raise ValueError(f"Cannot place {spec.tree_count} trees at requested spacing; got {len(points)}.")
