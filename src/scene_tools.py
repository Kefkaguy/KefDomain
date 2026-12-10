"""Model-independent, read-only spatial tools with explicit mutation approval."""
from src.scene_world import SceneWorld


class SpatialTools:
    def __init__(self, world: SceneWorld):
        self.world = world

    @staticmethod
    def catalog():
        return {
            "list_objects": {}, "inspect_object": {"object_id": "string"},
            "probe": {"object_id": "string", "point": "XYZ", "tolerance": "positive number"},
            "surface": {"object_id": "string", "point": "XYZ"},
            "complexity": {"object_id": "string", "offset": "integer", "limit": "integer"},
            "relationships": {"object_id": "string", "limit": "integer"},
            "stats": {}, "sleep": {"object_id": "string"},
            "vdb_probe": {"object_id": "string", "point": "XYZ", "voxel": "positive number"},
            "scan": {"object_id": "string", "tolerance": "positive number",
                     "band": "nonnegative number", "max_samples": "integer"},
        }

    def call(self, name, args):
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be an object")
        if name == "list_objects":
            return self.world.objects()
        if name == "stats":
            return self.world.stats()
        if name == "inspect_object":
            return self.world.inspect(args["object_id"])
        if name == "probe":
            return self.world.query(args["object_id"], args["point"],
                                    tolerance=args.get("tolerance", 0.01),
                                    signed=args.get("signed", False))
        if name == "vdb_probe":
            return self.world.vdb_probe(args["object_id"], args["point"], voxel=args.get("voxel", .05))
        if name == "scan":
            return self.world.scan(args["object_id"], tolerance=args.get("tolerance", .05),
                                   band=args.get("band", .05),
                                   max_visits=args.get("max_visits", 4096),
                                   max_samples=args.get("max_samples", 128))
        if name == "surface":
            return self.world.exact(args["object_id"], args["point"])
        if name == "complexity":
            offset, limit = args.get("offset", 0), args.get("limit", 128)
            if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 512:
                raise ValueError("Invalid pagination")
            values = self.world.complexity(args["object_id"])
            return {"total": len(values), "items": values[offset:offset+limit]}
        if name == "sleep":
            return {"released_cells": self.world.sleep(args["object_id"])}
        if name == "relationships":
            limit = args.get("limit", 100)
            if type(limit) is not int or not 1 <= limit <= 512:
                raise ValueError("Invalid limit")
            first = self.world.inspect(args["object_id"])
            lo, hi = first["bounds"]
            result = []
            for obj in self.world.objects():
                if obj["id"] == first["id"]:
                    continue
                other = self.world.inspect(obj["id"])
                a, b = other["bounds"]
                gap = tuple(max(x-v, u-y, 0.) for x, y, u, v in zip(lo, hi, a, b))
                result.append({"id": obj["id"], "aabb_gap": gap,
                               "aabb_overlap": all(x == 0 for x in gap)})
            return sorted(result, key=lambda r: sum(x*x for x in r["aabb_gap"]))[:limit]
        raise ValueError("Unknown spatial tool")
