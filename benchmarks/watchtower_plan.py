"""Deterministic example for exercising the full construction path without inference."""

import json
from math import cos, pi, sin
from pathlib import Path

STONE = [0.46, 0.41, 0.35, 1]
WOOD = [0.32, 0.135, 0.052, 1]
TRIM = [0.155, 0.062, 0.022, 1]
RED = [0.38, 0.032, 0.023, 1]


def primitive(name, shape, size, location, color, **options):
    return {
        "op": "create",
        "params": dict(id=name, kind=shape, scale=size, location=location, rgba=color, **options),
    }


def seat(upper, lower):
    return {"upper": upper, "lower": lower, "tolerance": 0.002, "max_overlap": 0.01}


def joint(a, b):
    return {"objects": [a, b], "tolerance": 0.002}


def arch(width, height, depth, angle, radius, z):
    r = width / 2
    profile = [[-r, 0], [r, 0]] + [
        [r * cos(k * pi / 8), height - r + r * sin(k * pi / 8)] for k in range(9)
    ]
    return {
        "profile": profile,
        "rotation": [pi / 2, 0, angle],
        "location": [radius * sin(angle), -radius * cos(angle), z],
        "sections": [{"center": [0, 0, d], "scale": [1, 1]} for d in (0, depth)],
    }


def watchtower():
    tasks = []

    def add(name, goal, build, *, strategy="primitive", **rules):
        objects = list(
            dict.fromkeys(op["params"].get("id") or op["params"]["target"] for op in build)
        )
        tasks.append(
            dict(
                id=name,
                goal=goal,
                objects=objects,
                strategy=strategy,
                material=objects,
                build=build,
                **rules,
            )
        )

    add(
        "base",
        "Stone footing and plinth",
        [
            primitive(
                "Footing",
                "frustum",
                [5.6, 5.6, 0.68],
                [0, 0, 0.34],
                STONE,
                segments=12,
                top_ratio=0.9,
            ),
            primitive(
                "Plinth",
                "cylinder",
                [5.12, 5.12, 0.22],
                [0, 0, 0.8],
                [0.32, 0.29, 0.26, 1],
                segments=12,
            ),
        ],
        support=[seat("Plinth", "Footing")],
    )
    add(
        "body",
        "Tapered masonry shell",
        [
            primitive(
                "Tower",
                "frustum",
                [4, 4, 6.3],
                [0, 0, 4],
                STONE,
                top_ratio=0.75,
                segments=12,
                rotation=[0, 0, pi / 12],
            )
        ],
        support=[seat("Tower", "Plinth")],
    )
    add(
        "windows",
        "Carve three recessed arches",
        [
            {"op": "cut_loft", "params": dict(target="Tower", **arch(0.49, 1.08, 0.95, a, 1.03, z))}
            for a, z in ((0, 4.4), (pi / 2, 3.5), (-pi / 2, 3.5))
        ],
        strategy="edit",
    )
    add(
        "door",
        "Arched timber entrance with iron straps",
        [
            {
                "op": "create_loft",
                "params": dict(id="Door", rgba=WOOD, **arch(1, 1.95, 0.38, 0, 1.63, 0.91)),
            },
            *[
                primitive(
                    f"Strap{i}", "box", [0.94, 0.06, 0.088], [0, -2.02, z], [0.07, 0.065, 0.06, 1]
                )
                for i, z in enumerate((1.33, 2.2))
            ],
            primitive(
                "Latch", "icosphere", [0.115] * 3, [0.31, -2.055, 1.73], [0.74, 0.42, 0.09, 1]
            ),
        ],
        strategy="mixed",
        contact=[joint("Door", x) for x in ("Tower", "Strap0", "Strap1", "Latch")],
    )
    for row in range(3):
        stones = []
        for i in range(4):
            a = (i * 3 + [1, 2, 1][row]) * pi / 6
            z = 1.6 + 1.55 * row + 0.27 * (i % 3)
            radius = (2 - (z - 0.9) * 0.5 / 6.3) * cos(pi / 12)
            stones.append(
                primitive(
                    f"Ashlar{row}_{i}",
                    "box",
                    [0.47 + 0.07 * i, 0.16, 0.27],
                    [radius * sin(a), -radius * cos(a), z],
                    [0.34 + 0.07 * row, 0.32, 0.275, 1],
                    rotation=[0, 0, a],
                )
            )
        add(
            f"masonry{row}",
            "Projecting stone details",
            stones,
            contact=[joint(op["params"]["id"], "Tower") for op in stones],
        )
    add(
        "deck",
        "Overhanging balcony",
        [primitive("Deck", "cylinder", [5, 5, 0.27], [0, 0, 7.4], WOOD, segments=8)],
        support=[seat("Deck", "Tower")],
    )
    arms, braces = [], []
    for i in range(4):
        name = f"Brace{i}"
        x, y = cos(i * pi / 2), sin(i * pi / 2)
        arms.append(primitive(name, "box", [0.22, 0.22, 1], [0, 0, 10], TRIM))
        braces.append(
            {
                "object": name,
                "start": "Tower",
                "end": "Deck",
                "tolerance": 0.002,
                "start_at": [0.5 + 0.5 * x, 0.5 + 0.5 * y, 0.77],
                "end_at": [0.5 + 0.445 * x, 0.5 + 0.445 * y, 0],
            }
        )
    add("braces", "Fit four diagonal braces between the wall and balcony", arms, span=braces)
    for k in range(2):
        posts = []
        for i in range(k, 8, 2):
            a = i * pi / 4
            h = 2.1 if k == 0 else 0.95
            posts.append(
                primitive(
                    f"Post{i}",
                    "box",
                    [0.18, 0.18, h],
                    [2.2 * cos(a), 2.2 * sin(a), 7.47 + h / 2],
                    TRIM,
                    rotation=[0, 0, a],
                )
            )
        add(
            f"posts{k}",
            "Roof supports and balusters",
            posts,
            support=[seat(p["params"]["id"], "Deck") for p in posts],
        )
    for k in (0, 4):
        rails, contacts = [], []
        for i in range(k, k + 4):
            a = (i + 0.5) * pi / 4
            r = 2.2 * cos(pi / 8)
            rails.append(
                primitive(
                    f"Rail{i}",
                    "box",
                    [2 * 2.2 * sin(pi / 8), 0.12, 0.14],
                    [r * cos(a), r * sin(a), 8.34],
                    WOOD,
                    rotation=[0, 0, a + pi / 2],
                )
            )
            contacts.extend(joint(f"Rail{i}", f"Post{j}") for j in (i, (i + 1) % 8))
        add(f"rails{k}", "Connect each rail to both posts", rails, contact=contacts)
    add(
        "roof",
        "Faceted red roof, eaves and finial",
        [
            primitive("Eaves", "cylinder", [5.4, 5.4, 0.16], [0, 0, 9.65], TRIM, segments=8),
            primitive("Roof", "cone", [5.6, 5.6, 2.95], [0, 0, 11.2], RED, segments=8),
            primitive("Finial", "icosphere", [0.24] * 3, [0, 0, 12.62], [0.63, 0.32, 0.075, 1]),
        ],
        support=[seat("Roof", "Eaves")],
        contact=[joint("Eaves", f"Post{i}") for i in range(0, 8, 2)] + [joint("Roof", "Finial")],
    )
    return {"action": "plan", "revision": 0, "tasks": tasks}


if __name__ == "__main__":
    import sys

    Path(sys.argv[1]).write_text(json.dumps(watchtower(), indent=2), encoding="utf-8")
