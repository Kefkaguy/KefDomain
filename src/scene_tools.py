"""Model-independent, read-only spatial tools with explicit mutation approval."""
from src.scene_intelligence import SceneIntelligence
from src.scene_world import SceneWorld


class SpatialTools:
    def __init__(self, world: SceneWorld):
        self.world = world
        self.intelligence = SceneIntelligence(world)

    @staticmethod
    def catalog():
        return {
            "list_objects": {}, "inspect_object": {"object_id": "string", "certify": "optional boolean",
                                                  "kind": "solid or surface"},
            "certify": {"object_id": "string", "kind": "solid or surface", "pair_budget": "0..500000"},
            "probe": {"object_id": "string", "point": "XYZ", "tolerance": "positive number"},
            "surface": {"object_id": "string", "point": "XYZ"},
            "surface_query": {"target": "string", "point": "XYZ",
                              "direction": "optional nonzero XYZ", "max_distance": "optional positive number"},
            "support": {"object_id": "upper object ID", "other_id": "lower object ID",
                        "min_fraction": "optional fraction in (0,1]"},
            "signed_probe": {"object_id": "string", "point": "XYZ", "tolerance": "positive number"},
            "topology": {"object_id": "string", "crease": "degrees", "limit": "integer 1..128"},
            "shape_fit": {"object_id": "string", "samples": "integer 32..1024"},
            "section_graph": {"object_id": "string", "axis": "XYZ direction", "slices": "integer 2..64"},
            "contact": {"object_id": "string", "other_id": "string", "pair_budget": "integer",
                        "tolerance": "positive number"},
            "complexity": {"object_id": "string", "offset": "integer", "limit": "integer"},
            "relationships": {"object_id": "string", "limit": "integer"},
            "stats": {}, "sleep": {"object_id": "string"},
            "prefetch": {"object_id": "string"},
            "knowledge": {"object_id": "optional string", "include_stale": "boolean",
                          "offset": "integer", "limit": "integer"},
            "dependencies": {"object_id": "string", "limit": "integer"},
            "scene_graph": {"object_ids": "optional list of up to 32 IDs", "tolerance": "positive number",
                            "max_pairs": "integer 1..128", "pair_budget": "integer 1..10000"},
            "skeleton": {"object_id": "string", "resolution": "integer 12..80",
                         "offset": "integer", "limit": "integer 1..128"},
            "object_structure": {"object_id": "string", "samples": "integer 32..1024"},
            "vdb_probe": {"object_id": "string", "point": "XYZ", "voxel": "positive number"},
            "scan": {"object_id": "string", "tolerance": "positive number",
                     "band": "nonnegative number", "max_samples": "integer"},
        }

    def call(self, name, args):
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be an object")
        if name == "surface_query":
            from src.spatial_registry import OPERATIONS, validate
            from src.spatial_queries import ray_hit

            validate(args, OPERATIONS["surface_query"].parameters)
            maximum = args.get("max_distance", 100000.)
            if "direction" not in args:
                hit = self.world.exact(args["target"], args["point"])
                return dict(hit, hit=True) if hit["distance"] <= maximum else {"hit": False}
            geometry = self.world.geometry(args["target"])
            return ray_hit(geometry["vertices"], geometry["triangles"],
                           args["point"], args["direction"], maximum)
        if name == "support":
            from src.support_geometry import support_measurement

            upper = self.world.geometry(args["object_id"])
            lower = self.world.geometry(args["other_id"])
            return support_measurement(upper["vertices"], upper["triangles"],
                                       lower["vertices"], lower["triangles"],
                                       min_fraction=args.get("min_fraction", .05))
        if name == "knowledge":
            return self.intelligence.knowledge(**args)
        if name == "dependencies":
            return self.intelligence.dependencies(args["object_id"], limit=args.get("limit", 128))
        if name == "scene_graph":
            return self.intelligence.graph(**args)
        if name == "object_structure":
            ident = args["object_id"]
            return {"measurements": self.world.inspect(ident),
                    "topology": self.world.topology(ident, limit=8),
                    "shape_candidates": self.world.shape_fit(ident, samples=args.get("samples", 128)),
                    "knowledge": self.intelligence.knowledge(ident, limit=16),
                    "dependencies": self.intelligence.dependencies(ident, limit=32)}
        if name == "skeleton":
            offset, limit = args.get("offset", 0), args.get("limit", 128)
            if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 128:
                raise ValueError("Invalid skeleton pagination")
            report = self.world.skeleton(args["object_id"], resolution=args.get("resolution", 40),
                                         ray_budget=args.get("ray_budget", 4000000))
            nodes, edges = report.pop("nodes"), report.pop("edges")
            selected = nodes[offset:offset+limit]
            ids = {n["id"] for n in selected}
            return dict(report, nodes=selected, edges=[(a,b) for a,b in edges if a in ids or b in ids],
                        total_nodes=len(nodes), total_edges=len(edges), offset=offset,
                        truncated=offset+limit<len(nodes))
        if name == "list_objects":
            return self.world.objects()
        if name == "stats":
            return self.world.stats()
        if name == "inspect_object":
            if type(args.get("certify", False)) is not bool:
                raise ValueError("certify must be a boolean")
            return self.world.inspect(args["object_id"], certify=args.get("certify", False),
                                       kind=args.get("kind", "solid"))
        if name == "certify":
            return self.world.certify(args["object_id"], kind=args.get("kind", "solid"),
                                      pair_budget=args.get("pair_budget", 50000))
        if name == "probe":
            return self.world.query(args["object_id"], args["point"],
                                    tolerance=args.get("tolerance", 0.01),
                                    signed=args.get("signed", False))
        if name == "signed_probe":
            return self.world.signed_probe(args["object_id"], args["point"],
                                           tolerance=args.get("tolerance", .01))
        if name == "topology":
            return self.world.topology(args["object_id"], crease=args.get("crease", 30.),
                                       limit=args.get("limit", 32))
        if name == "shape_fit":
            return self.world.shape_fit(args["object_id"], samples=args.get("samples", 256))
        if name == "section_graph":
            return self.world.section_graph(args["object_id"], axis=args.get("axis", (0, 0, 1)),
                                            slices=args.get("slices", 16))
        if name == "contact":
            return self.world.contact(args["object_id"], args["other_id"],
                                      pair_budget=args.get("pair_budget", 100000),
                                      tolerance=args.get("tolerance", 1e-6))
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
        if name == "prefetch":
            return {"resident_cells": self.world.prefetch(args["object_id"])}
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
        raise ValueError(f"Unknown spatial tool {name!r}; use registered query tools: "
                         + ", ".join(sorted(self.catalog()))
                         + ". Use surface for nearest points or surface_query for directional rays.")
