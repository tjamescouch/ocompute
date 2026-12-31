"""Enough of CuPy to run CUDA C on a CPU: every thread of every block, in turn.

It checks the kernel text and the host code around it. It says nothing about
speed, NVRTC, or a real GPU's arithmetic.
"""
import ctypes
import subprocess
import tempfile
import types

import numpy as np

SHIM = """#include <cmath>
typedef unsigned long ulong;  // as glibc has it, so the kernels must not redefine it
#define __global__
#define __device__
#define __fake_grid 1
struct dim3 { unsigned x, y, z; };
static thread_local dim3 blockIdx, blockDim, threadIdx;
// The card has instructions for these; here the compiler's own f16 stands in.
#define OC_TO_HALF(h, x) { _Float16 y = (_Float16)(x); __builtin_memcpy(&h, &y, 2); }
#define OC_TO_HALF_D OC_TO_HALF
#define OC_FROM_HALF(x, h) { _Float16 y; __builtin_memcpy(&y, &h, 2); x = y; }
"""


def _args(source, name):
    head = source.split(f"void {name}(", 1)[1].split(")", 1)[0]
    return head.count(",") + 1


class RawModule:
    def __init__(self, code, options=()):
        self.code, self.dir = code, tempfile.TemporaryDirectory()
        names = [x.split("(")[0] for x in code.split("__global__ void ")[1:]]
        run = "".join(
            f'extern "C" void run_{n}(unsigned blocks, unsigned per, void** a) {{ blockDim.x = per;\n'
            f"  for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) for (threadIdx.x = 0; threadIdx.x < per; ++threadIdx.x)\n"
            f"    {n}({', '.join(f'(decltype(arg<{i}>({n})))a[{i}]' for i in range(_args(code, n)))}); }}\n" for n in names)
        arg = "template<int I, class... A> auto arg(void(*)(A...)) -> __type_pack_element<I, A...>;\n"
        path = self.dir.name + "/k"
        open(path + ".cc", "w").write(SHIM + arg + code + run)
        r = subprocess.run(["clang++", "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-Wno-everything", "-o", path + ".so", path + ".cc"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr)
        self.lib = ctypes.CDLL(path + ".so")

    def get_function(self, name):
        fn = getattr(self.lib, "run_" + name)
        fn.restype = None

        def call(grid, block, args):
            ptrs = (ctypes.c_void_p * len(args))(*[a.ctypes.data for a in args])
            fn(ctypes.c_uint(grid[0]), ctypes.c_uint(block[0]), ptrs)

        return call


def empty(n, dtype):
    return np.empty(n, dtype)


def array(a, blocking=False):
    return np.array(a)


asnumpy = np.array


class OutOfMemoryError(MemoryError):
    pass


class Pool:
    kept = 0  # bytes of freed buffers

    def free_bytes(self):
        return self.kept

    def free_all_blocks(self):
        self.kept = 0


_pool = Pool()


def get_default_memory_pool():
    return _pool


cuda = types.SimpleNamespace(
    runtime=types.SimpleNamespace(getDeviceProperties=lambda i: {"name": b"CUDA C on a CPU (test)"}, memGetInfo=lambda: (64 << 30, 80 << 30)),
    memory=types.SimpleNamespace(OutOfMemoryError=OutOfMemoryError),
    get_current_stream=lambda: types.SimpleNamespace(synchronize=lambda: None))


def backend():
    """The CUDA back end, on this module."""
    import sys

    from ocompute.backends.cuda import CudaBackend

    b = CudaBackend()
    b._cp, b.device = sys.modules[__name__], "CUDA C on a CPU (test)"
    return b
