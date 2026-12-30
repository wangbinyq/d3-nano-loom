"""Small host adapter for Loom's amdgpu-hsaco target. No HIP C++ kernels."""

import ctypes as c
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

PTR = c.c_void_p
TARGET = "gfx1151"


class GPU:
    """A single in-order GPU queue. The adapter owns every allocation until close."""

    def __init__(self):
        self.lib = c.CDLL("libamdhip64.so")
        self.lib.hipGetErrorString.restype = c.c_char_p
        self.check(self.lib.hipInit(0))
        self.check(self.lib.hipSetDevice(0))
        name = c.create_string_buffer(256)
        self.check(self.lib.hipDeviceGetName(name, len(name), 0))
        self.name = name.value.decode()
        self.modules = []
        self.kernels = {}
        self.blocks = []
        self.allocated = 0
        self.calls = 0
        with tempfile.TemporaryDirectory(prefix="d3loom-") as tmp:
            for src in sorted(Path(__file__).with_name("kernels").glob("*.loom")):
                out = Path(tmp, src.stem + ".hsaco")
                subprocess.run(
                    [
                        "loom-compile",
                        str(src),
                        "--format=amdgpu-hsaco",
                        "--target=amdgpu:" + TARGET,
                        "--output=" + str(out),
                        "--artifact-manifest=summary",
                    ],
                    check=True,
                )
                meta = json.loads(Path(str(out) + ".manifest.json").read_text())
                if meta["targets"][0]["processor"] != TARGET:
                    raise RuntimeError("unexpected target")
                module = PTR()
                self.check(self.lib.hipModuleLoad(c.byref(module), bytes(out)))
                self.modules.append(module)
                for fn in meta["functions"]:
                    func = PTR()
                    key = fn["name"]
                    self.check(self.lib.hipModuleGetFunction(c.byref(func), module, key.encode()))
                    interface = fn["interface"]
                    # These kernels all use 32-bit indices followed by buffer pointers.
                    scalars = interface["constant_byte_length"] // 4
                    buffers = interface["binding_count"]
                    if interface["parameter_count"] != scalars + buffers:
                        raise RuntimeError(f"unexpected ABI for {key}")
                    block = fn["execution"]["workgroup_size"]
                    self.kernels[key] = (func, block, scalars, buffers)

    def check(self, status):
        if status:
            raise RuntimeError(f"HIP {status}: {self.lib.hipGetErrorString(status).decode()}")

    def alloc(self, size, *, clear=False):
        p = PTR()
        self.check(self.lib.hipMalloc(c.byref(p), c.c_size_t(size)))
        self.blocks.append(p)
        if clear:
            self.check(self.lib.hipMemset(p, 0, c.c_size_t(size)))
        self.allocated += size
        return p.value

    def upload(self, data, dst=None):
        a = np.ascontiguousarray(data)
        if dst is None:
            dst = self.alloc(a.nbytes)
        self.check(self.lib.hipMemcpy(PTR(dst), PTR(a.ctypes.data), c.c_size_t(a.nbytes), 1))
        return dst

    def floats(self, src, shape):
        out = np.empty(shape, np.float32)
        self.check(self.lib.hipMemcpy(PTR(out.ctypes.data), PTR(src), c.c_size_t(out.nbytes), 2))
        return out

    def copy(self, dst, src, size):
        self.check(self.lib.hipMemcpyAsync(PTR(dst), PTR(src), c.c_size_t(size), 3, None))

    def run(self, key, grid, *args):
        func, block, n, m = self.kernels[key]
        if len(args) != n + m:
            raise ValueError(f"{key} expects {n} indices and {m} buffers")
        # Keep all argument storage alive through hipModuleLaunchKernel.
        words = [c.c_uint32(i) for i in args[:n]] + [PTR(p) for p in args[n:]]
        params = (PTR * len(words))(*(c.addressof(w) for w in words))
        gx, gy, gz = tuple(grid) + (1,) * (3 - len(grid))
        self.check(self.lib.hipModuleLaunchKernel(func, gx, gy, gz, *block, 0, None, params, None))
        self.calls += 1

    def close(self):
        self.check(self.lib.hipDeviceSynchronize())
        while self.blocks:
            self.check(self.lib.hipFree(self.blocks.pop()))
        while self.modules:
            self.check(self.lib.hipModuleUnload(self.modules.pop()))
