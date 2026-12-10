"""Optional C++ geometry backend. Explicit opt-in, versioned C ABI."""
import ctypes as c
from pathlib import Path
from weakref import finalize


class NativeMesh:
    __slots__ = ("_lib", "_ptr", "_finalizer", "__weakref__")

    def __init__(self, path, vertices, triangles):
        lib = c.CDLL(str(Path(path).resolve(strict=True)))
        lib.kd_version.argtypes = []
        lib.kd_version.restype = c.c_int
        if lib.kd_version() != 1:
            raise RuntimeError("Unsupported KefDomain native ABI")
        lib.kd_mesh_create.argtypes = [c.POINTER(c.c_double), c.c_size_t,
                                       c.POINTER(c.c_uint32), c.c_size_t]
        lib.kd_mesh_create.restype = c.c_void_p
        lib.kd_mesh_destroy.argtypes = [c.c_void_p]
        lib.kd_mesh_destroy.restype = None
        lib.kd_mesh_bytes.argtypes = [c.c_void_p]
        lib.kd_mesh_bytes.restype = c.c_size_t
        lib.kd_nearest.argtypes = [c.c_void_p, c.POINTER(c.c_double), c.POINTER(c.c_double),
                                   c.POINTER(c.c_double), c.POINTER(c.c_uint32)]
        lib.kd_nearest.restype = c.c_int
        lib.kd_winding.argtypes = [c.c_void_p, c.POINTER(c.c_double), c.POINTER(c.c_double)]
        lib.kd_winding.restype = c.c_int
        v = (c.c_double*(len(vertices)*3))(*(x for p in vertices for x in p))
        t = (c.c_uint32*(len(triangles)*3))(*(x for p in triangles for x in p))
        self._lib = lib
        self._ptr = lib.kd_mesh_create(v, len(vertices), t, len(triangles))
        if not self._ptr:
            raise RuntimeError("Native mesh construction rejected geometry")
        self._finalizer = finalize(self, lib.kd_mesh_destroy, self._ptr)

    @property
    def resident_bytes(self):
        return self._lib.kd_mesh_bytes(self._ptr)

    def nearest(self, point):
        p, q = (c.c_double*3)(*point), (c.c_double*3)()
        d, i = c.c_double(), c.c_uint32()
        if not self._lib.kd_nearest(self._ptr, p, q, c.byref(d), c.byref(i)):
            raise RuntimeError("Native nearest query failed")
        return i.value, tuple(q), d.value

    def winding(self, point):
        p, result = (c.c_double*3)(*point), c.c_double()
        if not self._lib.kd_winding(self._ptr, p, c.byref(result)):
            raise RuntimeError("Native winding query failed")
        return result.value
