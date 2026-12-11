"""Explicit opt-in OpenVDB narrow-band level set; never certifies hidden geometry."""
import ctypes as c
from math import ceil, isfinite, prod
from pathlib import Path
from weakref import finalize


class OpenVDBField:
    __slots__ = ("_lib", "_ptr", "_finalizer", "__weakref__")

    def __init__(self, library, mesh, voxel, width, *, max_bytes, max_voxels=2_000_000):
        if not mesh.closed_oriented:
            raise ValueError("OpenVDB signed field requires closed, consistently oriented edges")
        if not isfinite(voxel) or voxel <= 0 or not isfinite(width) or not 1 <= width <= 8:
            raise ValueError("Invalid voxel size or band width")
        lo, hi = mesh.bounds
        spans = [(b-a)/voxel for a, b in zip(lo, hi)]
        if (any(not isfinite(x) or x > max_voxels for x in spans)
                or prod(ceil(x)+2*ceil(width)+3 for x in spans) > max_voxels
                or any(abs(x/voxel) > 1e8 for p in mesh.bounds for x in p)):
            raise ValueError("Requested OpenVDB grid exceeds preflight voxel/index budget")
        lib = c.CDLL(str(Path(library).resolve(strict=True)))
        lib.kd_vdb_version.argtypes = []
        lib.kd_vdb_version.restype = c.c_int
        if lib.kd_vdb_version() != 1:
            raise RuntimeError("Unsupported OpenVDB ABI")
        lib.kd_vdb_create.argtypes = [c.POINTER(c.c_double), c.c_size_t, c.POINTER(c.c_uint32),
                                      c.c_size_t, c.c_double, c.c_float, c.c_uint64]
        lib.kd_vdb_create.restype = c.c_void_p
        lib.kd_vdb_destroy.argtypes = [c.c_void_p]
        lib.kd_vdb_destroy.restype = None
        for f in (lib.kd_vdb_bytes, lib.kd_vdb_voxels):
            f.argtypes = [c.c_void_p]
            f.restype = c.c_uint64
        lib.kd_vdb_probe.argtypes = [c.c_void_p, c.POINTER(c.c_double), c.POINTER(c.c_double),
                                     c.POINTER(c.c_double), c.POINTER(c.c_int)]
        lib.kd_vdb_probe.restype = c.c_int
        lib.kd_vdb_write.argtypes = [c.c_void_p, c.c_char_p]
        lib.kd_vdb_write.restype = c.c_int
        points = (c.c_double*(3*len(mesh.vertices)))(*(x for p in mesh.vertices for x in p))
        triangles = (c.c_uint32*(3*len(mesh.triangles)))(*(x for t in mesh.triangles for x in t))
        self._lib = lib
        self._ptr = lib.kd_vdb_create(points, len(mesh.vertices), triangles, len(mesh.triangles),
                                      voxel, width, max_bytes)
        if not self._ptr:
            raise RuntimeError("OpenVDB grid creation failed or exceeded retained-byte budget")
        self._finalizer = finalize(self, lib.kd_vdb_destroy, self._ptr)

    @property
    def resident_bytes(self):
        return self._lib.kd_vdb_bytes(self._ptr)

    @property
    def active_voxels(self):
        return self._lib.kd_vdb_voxels(self._ptr)

    def probe(self, point):
        p, center = (c.c_double*3)(*point), (c.c_double*3)()
        value, active = c.c_double(), c.c_int()
        if not self._lib.kd_vdb_probe(self._ptr, p, c.byref(value), center, c.byref(active)):
            raise RuntimeError("OpenVDB probe failed")
        return {"voxel_center": tuple(center), "active": bool(active.value),
                "signed_distance_estimate": value.value if active.value else None,
                "error_bound": None, "sign_certified": False, "source": "openvdb_level_set"}

    def write(self, path):
        path = Path(path).resolve()
        if path.exists():
            raise ValueError("Refusing to overwrite VDB file")
        if not self._lib.kd_vdb_write(self._ptr, str(path).encode("utf-8")):
            raise RuntimeError("OpenVDB export failed")
