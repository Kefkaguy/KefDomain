"""Persistent scene registry and bounded, lazy mesh-backed spatial field."""
import json
import os
import sqlite3
import sys
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from math import dist, isfinite, pi, sqrt
from pathlib import Path
from uuid import uuid4

from src.scene_mesh import TriangleMesh, xyz
from src.spatial_pages import SpatialPages


def deep_size(value):
    """Approximate retained Python payload, excluding allocator and SQLite overhead."""
    seen = set()
    stack = [value]
    total = 0
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        total += sys.getsizeof(item)
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (tuple, list, set)):
            stack.extend(item)
        elif hasattr(item, "__dict__"):
            stack.append(vars(item))
    return total


class SceneWorld:
    def __init__(self, path, *, max_cells=8192, max_resident_meshes=4, max_depth=16,
                 max_mesh_bytes=128*1024**2, max_cell_bytes=8*1024**2, max_vdb_bytes=64*1024**2,
                 max_page_bytes=0):
        if (type(max_cells) is not int or max_cells < 1
                or type(max_resident_meshes) is not int or max_resident_meshes < 1
                or type(max_depth) is not int or not 0 <= max_depth <= 24
                or type(max_mesh_bytes) is not int or max_mesh_bytes < 1
                or type(max_cell_bytes) is not int or max_cell_bytes < 1
                or type(max_vdb_bytes) is not int or max_vdb_bytes < 1
                or type(max_page_bytes) is not int or max_page_bytes < 0):
            raise ValueError("Invalid resource limits")
        self.max_cells, self.max_meshes, self.max_depth = max_cells, max_resident_meshes, max_depth
        self.max_mesh_bytes, self.max_cell_bytes = max_mesh_bytes, max_cell_bytes
        self.mesh_sizes, self.cell_sizes = {}, {}
        self.mesh_bytes = self.cell_bytes = 0
        self.max_vdb_bytes = max_vdb_bytes
        self.vdb_fields = OrderedDict()
        self.vdb_bytes = 0
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("""CREATE TABLE IF NOT EXISTS objects (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, revision INTEGER NOT NULL,
            geometry TEXT NOT NULL, metadata TEXT NOT NULL, active INTEGER NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS references_evidence (
            id TEXT PRIMARY KEY, payload TEXT NOT NULL)""")
        self.db.commit()
        self.pages = SpatialPages(self.db, max_page_bytes) if max_page_bytes else None
        self.meshes, self.cells = OrderedDict(), OrderedDict()
        self.certificates = OrderedDict()
        self.hits = self.misses = self.evictions = 0
        self._signed_key = self._signed_field = None
        self._signed_bytes = 0
        self._batch_active = False
        self._contacts = OrderedDict()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._contacts.clear()
        self._clear_signed()
        self.meshes.clear()
        self.cells.clear()
        self.vdb_fields.clear()
        self.vdb_bytes = 0
        self.mesh_sizes.clear()
        self.cell_sizes.clear()
        self.mesh_bytes = self.cell_bytes = 0
        self.db.close()

    @contextmanager
    def batch(self):
        """Publish a synchronized mesh snapshot in one SQLite transaction."""
        if self._batch_active:
            raise RuntimeError("Scene batches cannot be nested")
        self.db.execute("BEGIN IMMEDIATE")
        self._batch_active = True
        try:
            with self.db:
                yield
        except BaseException:
            self._clear_signed()
            for key in list(self.meshes):
                self._drop_mesh(key)
            for key in list(self.cells):
                self._drop_cell(key)
            for key in list(self.vdb_fields):
                self._drop_vdb(key)
            self.certificates.clear()
            raise
        finally:
            self._batch_active = False

    def scene_revision(self):
        """A cheap version token for read-only clients polling the live registry."""
        return self.db.execute("SELECT COALESCE(SUM(revision), 0) FROM objects").fetchone()[0]

    def put_mesh(self, name, vertices, triangles, *, object_id=None, metadata=None):
        mesh = TriangleMesh(vertices, triangles)
        object_id = object_id or str(uuid4())
        if not isinstance(object_id, str) or not object_id or not isinstance(name, str):
            raise ValueError("Invalid object identity")
        geo = json.dumps({"vertices": mesh.vertices, "triangles": mesh.triangles}, allow_nan=False)
        metadata = json.dumps(metadata or {}, allow_nan=False, sort_keys=True)
        with nullcontext() if self._batch_active else self.db:
            row = self.db.execute("SELECT revision, active, name, geometry, metadata FROM objects WHERE id=?",
                                  (object_id,)).fetchone()
            if row and not row[1]:
                raise ValueError("Deleted object identity cannot be reused")
            # Re-import of an unchanged accepted snapshot must not stale observations.
            if row and row[2] == name and row[3] == geo and json.loads(row[4]) == json.loads(metadata):
                return {"id": object_id, "revision": row[0]}
            revision = row[0]+1 if row else 1
            self.db.execute("""INSERT INTO objects VALUES (?, ?, ?, ?, ?, 1)
                ON CONFLICT(id) DO UPDATE SET name=excluded.name, revision=excluded.revision,
                geometry=excluded.geometry, metadata=excluded.metadata""",
                            (object_id, name, revision, geo, metadata))
        self.sleep(object_id, persist=False)
        if self.pages:
            self.pages.discard(object_id, commit=not self._batch_active)
        self._retain((object_id, revision), mesh)
        return {"id": object_id, "revision": revision}

    def objects(self):
        rows = self.db.execute("SELECT id, name, revision, metadata FROM objects WHERE active=1")
        return [{"id": i, "name": n, "revision": r, "metadata": json.loads(m)}
                for i, n, r, m in rows]

    def delete(self, object_id):
        with nullcontext() if self._batch_active else self.db:
            result = self.db.execute("UPDATE objects SET active=0, geometry='', revision=revision+1 "
                                     "WHERE id=? AND active=1", (object_id,))
            if not result.rowcount:
                raise KeyError(object_id)
        self.sleep(object_id, persist=False)
        if self.pages:
            self.pages.discard(object_id, commit=not self._batch_active)

    def sleep(self, object_id, prefix=(), *, persist=True):
        """Drop a spatial subtree, or all derived data for the object."""
        for key in list(self._contacts):
            if object_id in (key[0][0], key[1][0]):
                del self._contacts[key]
        if self._signed_key and self._signed_key[0] == object_id:
            self._clear_signed()
        keys = [k for k in self.cells if k[0] == object_id and k[2][:len(prefix)] == prefix]
        if self.pages and persist and not prefix and keys:
            revision = self.db.execute("SELECT revision FROM objects WHERE id=? AND active=1",
                                       (object_id,)).fetchone()
            if revision:
                rows = [(key[2], self.cells[key]) for key in keys if key[1] == revision[0]]
                if rows:
                    self.pages.save(object_id, revision[0], rows)
        for key in keys:
            self._drop_cell(key)
        if not prefix:
            for key in list(self.meshes):
                if key[0] == object_id:
                    self._drop_mesh(key)
            for key in list(self.vdb_fields):
                if key[0] == object_id:
                    self._drop_vdb(key)
        return len(keys)

    def _drop_mesh(self, key):
        if key == self._signed_key:
            self._clear_signed()
        del self.meshes[key]
        self.mesh_bytes -= self.mesh_sizes.pop(key)

    def _drop_cell(self, key):
        del self.cells[key]
        self.cell_bytes -= self.cell_sizes.pop(key)

    def _retain(self, key, mesh):
        size = deep_size((key, mesh)) + mesh.native_bytes
        if size > self.max_mesh_bytes:
            return False
        if key in self.meshes:
            self._drop_mesh(key)
        while self.meshes and (len(self.meshes) >= self.max_meshes
                              or self.mesh_bytes + size > self.max_mesh_bytes):
            self._drop_mesh(next(iter(self.meshes)))
        self.meshes[key] = mesh
        self.mesh_sizes[key] = size
        self.mesh_bytes += size
        return True

    def _mesh(self, object_id):
        row = self.db.execute("SELECT revision FROM objects WHERE id=? AND active=1",
                              (object_id,)).fetchone()
        if not row:
            raise KeyError(object_id)
        key = (object_id, row[0])
        if key not in self.meshes:
            data = self.db.execute("SELECT geometry FROM objects WHERE id=? AND revision=?",
                                   key).fetchone()
            if not data:
                raise RuntimeError("Scene changed during read; retry")
            mesh = TriangleMesh(**json.loads(data[0]))
            if not self._retain(key, mesh):
                # Oversize mesh is usable for this query, but is never retained.
                return key, mesh
        self.meshes.move_to_end(key)
        return key, self.meshes[key]

    def prefetch(self, object_id):
        if not self.pages:
            return 0
        row = self.db.execute("SELECT revision FROM objects WHERE id=? AND active=1",
                              (object_id,)).fetchone()
        if not row:
            raise KeyError(object_id)
        for path, sample in self.pages.take(object_id, row[0]):
            self._retain_cell((object_id, row[0], path), sample)
        return sum(key[0] == object_id and key[1] == row[0] for key in self.cells)

    def certify(self, object_id, *, kind="solid", pair_budget=50000):
        from src.geometry_contracts import certify_mesh

        key, mesh = self._mesh(object_id)
        cache_key = (key, kind, pair_budget)
        if cache_key not in self.certificates:
            self.certificates[cache_key] = certify_mesh(mesh, kind, pair_budget=pair_budget)
            if len(self.certificates) > 128:
                self.certificates.popitem(last=False)
        self.certificates.move_to_end(cache_key)
        return dict(deepcopy(self.certificates[cache_key]), id=object_id, revision=key[1])

    def inspect(self, object_id, *, certify=False, kind="solid"):
        key, mesh = self._mesh(object_id)
        lo, hi = mesh.bounds
        result = {"id": object_id, "revision": key[1], "bounds": mesh.bounds,
                "dimensions": tuple(b-a for a, b in zip(lo, hi)),
                "vertices": len(mesh.vertices), "triangles": len(mesh.triangles),
                "closed_oriented_edges": mesh.closed_oriented,
                "backend": "cpp" if mesh.native else "python",
                "surface_area": mesh.area,
                "volume_estimate": abs(mesh.oriented_volume) if mesh.closed_oriented else None,
                "solid_validity_certified": False,
                "solid_validity_status": "not_checked",
                "certification_hint": "Use certify or inspect_object(certify=true) for bounded solid certification"}
        if certify:
            certificate = self.certify(object_id, kind=kind)
            result.update(solid_validity_certified=certificate["solid_validity_certified"],
                          solid_validity_status=certificate["status"] if kind == "solid" else "not_applicable",
                          surface_validity_certified=certificate["surface_validity_certified"],
                          geometry_kind=kind, geometry_validity_status=certificate["status"],
                          certification=certificate)
        return result

    def geometry(self, object_id):
        _, mesh = self._mesh(object_id)
        return {"vertices": mesh.vertices, "triangles": mesh.triangles}

    def complexity(self, object_id):
        _, mesh = self._mesh(object_id)
        return mesh.complexity()

    def exact(self, object_id, point):
        point = xyz(point)
        key, mesh = self._mesh(object_id)
        hit = mesh.nearest(point)
        occupancy = mesh.occupancy(point, hit["distance"])
        signed = {"inside": -hit["distance"], "outside": hit["distance"], "surface": 0.}.get(occupancy)
        return dict(hit, id=object_id, revision=key[1], occupancy=occupancy,
                    signed_distance_estimate=signed, sign_certified=False, source="mesh")

    def _sample(self, key, mesh, center):
        if key in self.cells:
            self.hits += 1
            self.cells.move_to_end(key)
            return self.cells[key]
        self.misses += 1
        hit = mesh.nearest(center)
        sample = (hit["distance"], hit["normal_variation"], hit["feature_scale"])
        self._retain_cell(key, sample)
        return sample

    def _retain_cell(self, key, sample):
        if key in self.cells:
            return
        size = deep_size((key, sample))
        if size > self.max_cell_bytes:
            return
        if (self.cell_bytes + self._signed_bytes + size > self.max_cell_bytes
                or len(self.cells) + self._signed_count() >= self.max_cells):
            self._clear_signed()
        while self.cells and (len(self.cells) >= self.max_cells
                             or self.cell_bytes + size > self.max_cell_bytes):
            self._drop_cell(next(iter(self.cells)))
            self.evictions += 1
        self.cells[key] = sample
        self.cell_sizes[key] = size
        self.cell_bytes += size

    def query(self, object_id, point, *, tolerance=0.01, adaptive=True, signed=False):
        """Bounded unsigned distance approximation; optional exact winding sign."""
        p = xyz(point)
        if not isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Tolerance must be finite and positive")
        key, mesh = self._mesh(object_id)
        if self.pages and not any(k[0] == object_id and k[1] == key[1] for k in self.cells):
            self.prefetch(object_id)
        lo, hi = mesh.bounds
        center = tuple((a+b)/2 for a, b in zip(lo, hi))
        half = max(max(b-a for a, b in zip(lo, hi))/2, mesh.epsilon)
        path = ()
        if any(abs(x-c) > half for x, c in zip(p, center)):
            hit = mesh.nearest(p)
            value, bound, local = hit["distance"], 0., tolerance
        else:
            while True:
                value, variation, scale = self._sample((*key, path), mesh, center)
                bound = dist(p, center)
                # Feature-driven refinement only near surfaces; never weakens caller tolerance.
                local = tolerance
                if adaptive and value <= 2*half:
                    local = min(local, max(mesh.epsilon, scale/4)/(1+variation/pi))
                if bound <= local or len(path) == self.max_depth:
                    break
                half /= 2
                bits = tuple(int(x >= c) for x, c in zip(p, center))
                path += (bits[0] | bits[1]<<1 | bits[2]<<2,)
                center = tuple(c+(half if bit else -half) for c, bit in zip(center, bits))
        occupancy, sign = "unknown", None
        if signed:
            exact = self.exact(object_id, p)
            occupancy, sign = exact["occupancy"], exact["signed_distance_estimate"]
        return {"id": object_id, "revision": key[1], "distance_estimate": value,
                "error_bound": bound, "tolerance_met": bound <= tolerance,
                "local_target_met": bound <= local, "local_target": local, "path": path,
                "occupancy": occupancy, "signed_distance_estimate": sign, "sign_certified": False}

    def scan(self, object_id, *, tolerance=0.05, band=0.05, max_visits=4096, max_samples=512):
        """Generate sparse, complexity-adaptive surface-band samples on demand.

        Conservative distance bounds cull irrelevant cells. Explicit truncation
        reports an incomplete scan. Samples are spatial measurements, not mesh vertices.
        """
        if (not isfinite(tolerance) or tolerance <= 0 or not isfinite(band) or band < 0
                or type(max_visits) is not int or not 1 <= max_visits <= 65536
                or type(max_samples) is not int or not 1 <= max_samples <= 4096):
            raise ValueError("Invalid scan budget")
        key, mesh = self._mesh(object_id)
        if self.pages and not any(k[0] == object_id and k[1] == key[1] for k in self.cells):
            self.prefetch(object_id)
        lo, hi = mesh.bounds
        center = tuple((a+b)/2 for a, b in zip(lo, hi))
        half = max(max(b-a for a, b in zip(lo, hi))/2, mesh.epsilon)
        stack = [((), center, half)]
        rows, visited = [], 0
        while stack and visited < max_visits and len(rows) < max_samples:
            path, center, half = stack.pop()
            value, variation, scale = self._sample((*key, path), mesh, center)
            visited += 1
            bound = sqrt(3)*half
            if value-bound > band:
                continue
            local = min(tolerance, max(mesh.epsilon, scale/4)/(1+variation/pi))
            if bound <= local or len(path) == self.max_depth:
                rows.append({"xyz": center, "distance_estimate": value, "error_bound": bound,
                             "path": path, "spacing": 2*half, "target_met": bound <= local})
                continue
            child_half = half/2
            for child in reversed(range(8)):
                child_center = tuple(c+(child_half if child & (1<<i) else -child_half)
                                     for i, c in enumerate(center))
                stack.append((path+(child,), child_center, child_half))
        return {"id": object_id, "revision": key[1], "samples": rows, "visited": visited,
                "truncated": bool(stack), "root_covers_object_bounds": True,
                "scope": "object bounding cube, not the exterior beyond it"}

    def _clear_signed(self):
        self._signed_key = self._signed_field = None
        self._signed_bytes = 0

    def _signed_count(self):
        return len(self._signed_field.cache) if self._signed_field is not None else 0

    def signed_probe(self, object_id, point, *, tolerance=.01):
        """Continuous signed interpolation with revision-keyed bounded sample cache.

        Arbitrary closed meshes remain conditional on valid, non-self-intersecting
        solid input. Open/ambiguous input never invents a sign.
        """
        from src.implicit_geometry import AdaptiveField, mesh_field, positive

        p, tolerance = xyz(point), positive(tolerance)
        key, mesh = self._mesh(object_id)
        if self._signed_key != key:
            self._clear_signed()
        field = self._signed_field
        try:
            if field is None:
                count = max(8, min(4096, self.max_cells, self.max_cell_bytes//512))
                field = AdaptiveField(mesh_field(mesh), max_depth=min(self.max_depth, 20),
                                      max_samples=count)
            result = field.query(p, tolerance)
        except ValueError as exc:
            self._clear_signed()
            return {"id": object_id, "revision": key[1], "value": None, "error_bound": None,
                        "occupancy": "unknown", "bound_certified": False, "reason": str(exc)}
        size = deep_size(field.cache)
        if (key in self.meshes and size + self.cell_bytes <= self.max_cell_bytes
                and len(field.cache) + len(self.cells) <= self.max_cells):
            self._signed_key, self._signed_field, self._signed_bytes = key, field, size
        else:
            self._clear_signed()
        return dict(result, id=object_id, revision=key[1], retained_samples=self._signed_count(),
                    sign_certified=False, source="mesh_winding_conditional")

    def topology(self, object_id, *, crease=30., limit=32):
        from src.shape_analysis import topology

        key, mesh = self._mesh(object_id)
        return dict(topology(mesh, crease, limit), id=object_id, revision=key[1])

    def shape_fit(self, object_id, *, samples=256):
        from src.shape_analysis import shape_fit

        key, mesh = self._mesh(object_id)
        try:
            report = shape_fit(mesh, samples)
        except ImportError as exc:
            raise RuntimeError("Shape fitting requires NumPy; install reconstruction dependencies") from exc
        return dict(report, id=object_id, revision=key[1])

    def section_graph(self, object_id, *, axis=(0, 0, 1), slices=16):
        from src.shape_analysis import section_graph

        key, mesh = self._mesh(object_id)
        return dict(section_graph(mesh, axis, slices), id=object_id, revision=key[1])

    def skeleton(self, object_id, *, resolution=40, ray_budget=4000000, max_nodes=2048):
        from src.object_skeleton import skeleton

        key, mesh = self._mesh(object_id)
        try:
            result = skeleton(mesh, resolution, ray_budget, max_nodes)
        except ImportError as exc:
            raise RuntimeError("Install the scene-intelligence optional dependencies") from exc
        return dict(result, id=object_id, revision=key[1])

    def contact(self, object_id, other_id, *, pair_budget=100000, tolerance=1e-6):
        from src.shape_analysis import contact

        if object_id == other_id:
            raise ValueError("Contact requires distinct objects")
        key, first = self._mesh(object_id)
        other_key, second = self._mesh(other_id)
        reverse = key > other_key
        a, b = (other_key, key) if reverse else (key, other_key)
        cache_key = (a, b, pair_budget, tolerance)
        if cache_key not in self._contacts:
            result = contact(second, first, pair_budget, tolerance) if reverse else contact(
                first, second, pair_budget, tolerance)
            self._contacts[cache_key] = result
            if len(self._contacts) > 64:
                self._contacts.popitem(last=False)
        self._contacts.move_to_end(cache_key)
        result = dict(self._contacts[cache_key])
        if reverse:
            result["containment_sample_estimates"] = list(reversed(result["containment_sample_estimates"]))
        return dict(result,
                    id=object_id, revision=key[1], other_id=other_id,
                    other_revision=other_key[1])

    def verified_contact(self, object_id, other_id, *, tolerance=1e-6):
        for budget in (4000, 16000, 64000, 250000):
            result = self.contact(object_id, other_id, pair_budget=budget, tolerance=tolerance)
            if result["status"] != "unknown":
                return dict(result, retry_budget=budget)
        return dict(result, retry_budget=budget)

    def _drop_vdb(self, key):
        self.vdb_bytes -= self.vdb_fields.pop(key).resident_bytes

    def _vdb(self, object_id, voxel, width):
        from src.openvdb_field import OpenVDBField

        library = os.getenv("KEFDOMAIN_OPENVDB_LIBRARY")
        if not library:
            raise RuntimeError("OpenVDB backend is not enabled")
        key, mesh = self._mesh(object_id)
        key = (*key, float(voxel), float(width))
        if key not in self.vdb_fields:
            # Release other grids before building to minimize peak retained memory.
            while self.vdb_fields:
                self._drop_vdb(next(iter(self.vdb_fields)))
            grid = OpenVDBField(library, mesh, voxel, width, max_bytes=self.max_vdb_bytes)
            self.vdb_fields[key] = grid
            self.vdb_bytes = grid.resident_bytes
        return key, self.vdb_fields[key]

    def vdb_probe(self, object_id, point, *, voxel=0.05, width=3):
        p = xyz(point)
        key, grid = self._vdb(object_id, voxel, width)
        if any(abs(x/voxel) > 1e8 for x in p):
            raise ValueError("OpenVDB query exceeds index budget")
        return dict(grid.probe(p), id=object_id, revision=key[1], voxel=voxel,
                    active_voxels=grid.active_voxels)

    def export_vdb(self, object_id, path, *, voxel=0.05, width=3):
        _, grid = self._vdb(object_id, voxel, width)
        grid.write(path)

    def add_reference(self, payload, *, reference_id=None):
        """Store optional evidence separately; it never edits accepted geometry."""
        reference_id = reference_id or str(uuid4())
        with self.db:
            self.db.execute("INSERT INTO references_evidence VALUES (?, ?)",
                            (reference_id, json.dumps(payload, allow_nan=False)))
        return reference_id

    def references(self):
        return [{"id": i, "evidence": json.loads(p)} for i, p in
                self.db.execute("SELECT id, payload FROM references_evidence")]

    def stats(self):
        return {"cached_cells": len(self.cells) + self._signed_count(), "resident_meshes": len(self.meshes),
                "signed_samples": self._signed_count(), "signed_sample_bytes": self._signed_bytes,
                "cell_limit": self.max_cells, "mesh_limit": self.max_meshes,
                "estimated_cell_bytes": self.cell_bytes + self._signed_bytes, "estimated_mesh_bytes": self.mesh_bytes,
                "cell_byte_budget": self.max_cell_bytes, "mesh_byte_budget": self.max_mesh_bytes,
                "vdb_bytes": self.vdb_bytes, "vdb_byte_budget": self.max_vdb_bytes,
                "page_bytes": self.pages.bytes() if self.pages else 0,
                "page_byte_budget": self.pages.budget if self.pages else 0,
                "hits": self.hits, "misses": self.misses, "evictions": self.evictions}

    def export(self, path):
        payload = {"schema": 1, "frame": "world_xyz", "objects": [
            dict(o, **self.geometry(o["id"])) for o in self.objects()]}
        Path(path).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
