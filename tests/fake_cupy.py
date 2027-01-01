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
#include <pthread.h>
typedef unsigned long ulong;  // as glibc has it, so the kernels must not redefine it
#define __global__
#define __device__
#define __fake_grid 1
struct dim3 { unsigned x, y, z; };
static thread_local dim3 blockIdx, blockDim, threadIdx;
#define __shared__ static  // one block runs at a time
template<class T> struct alignas(2 * sizeof(T)) two { T x, y; };
template<class T> struct alignas(4 * sizeof(T)) four { T x, y, z, w; };
typedef two<float> float2; typedef two<double> double2; typedef two<int> int2; typedef two<unsigned> uint2;
typedef four<float> float4; typedef four<int> int4; typedef four<unsigned> uint4;
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t all_here = PTHREAD_COND_INITIALIZER;
static unsigned here, turn;
static void __syncthreads() {
  pthread_mutex_lock(&gate);
  if (unsigned t = turn; ++here == blockDim.x) { here = 0; ++turn; pthread_cond_broadcast(&all_here); }
  else while (turn == t) pthread_cond_wait(&all_here, &gate);
  pthread_mutex_unlock(&gate);
}
struct Thread { dim3 block, size, at; void (*kernel)(void**); void** args; };
static void* start(void* p) {
  Thread* t = (Thread*)p;
  blockIdx = t->block; blockDim = t->size; threadIdx = t->at;
  t->kernel(t->args);
  return nullptr;
}
static void grid(unsigned blocks, unsigned per, bool meet, void (*kernel)(void**), void** args) {
  for (unsigned b = 0; b < blocks; ++b) {
    Thread ts[256];
    pthread_t ids[256];
    for (unsigned t = 0; t < per; ++t) {
      ts[t] = {{b, 0, 0}, {per, 1, 1}, {t, 0, 0}, kernel, args};
      if (!meet) start(&ts[t]);
      else if (pthread_create(&ids[t], nullptr, start, &ts[t])) __builtin_trap();
    }
    for (unsigned t = 0; meet && t < per; ++t) pthread_join(ids[t], nullptr);
  }
}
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
        # Threads that wait for each other are real ones; the others take turns.
        run = "".join(
            f"static void go_{n}(void** a) {{ {n}({', '.join(f'(decltype(arg<{i}>({n})))a[{i}]' for i in range(_args(code, n)))}); }}\n"
            f'extern "C" void run_{n}(unsigned blocks, unsigned per, void** a) {{ grid(blocks, per, {str("__syncthreads" in body).lower()}, go_{n}, a); }}\n'
            for n, body in zip(names, code.split("__global__ void ")[1:]))
        arg = "template<int I, class... A> auto arg(void(*)(A...)) -> __type_pack_element<I, A...>;\n"
        path = self.dir.name + "/k"
        open(path + ".cc", "w").write(SHIM + arg + code + run)
        r = subprocess.run(["clang++", "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", "-Wno-everything", "-o", path + ".so", path + ".cc"], capture_output=True, text=True)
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


class ndarray(np.ndarray):
    @property
    def data(self):
        return types.SimpleNamespace(ptr=self.ctypes.data)


def empty(n, dtype):
    return np.empty(n, dtype).view(ndarray)


def array(a, blocking=False):
    return np.array(a).view(ndarray)


class PinnedMemory:
    def __init__(self, size):
        self.held = np.empty(size, np.uint8)
        self.ptr = self.held.ctypes.data


class Stream:
    ptr = 0

    def synchronize(self):
        pass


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
    PinnedMemory=PinnedMemory,
    runtime=types.SimpleNamespace(getDeviceProperties=lambda i: {"name": b"CUDA C on a CPU (test)"}, memGetInfo=lambda: (64 << 30, 80 << 30), memcpyHostToDevice=1, memcpyDeviceToHost=2,
                                  memcpy=lambda to, at, n, kind: ctypes.memmove(to, at, n),
                                  memcpyAsync=lambda to, at, n, kind, stream: ctypes.memmove(to, at, n)),
    memory=types.SimpleNamespace(OutOfMemoryError=OutOfMemoryError),
    get_current_stream=Stream)


def backend():
    """The CUDA back end, on this module."""
    import sys

    from ocompute.backends.cuda import CudaBackend

    b = CudaBackend()
    b._cp, b.device = sys.modules[__name__], "CUDA C on a CPU (test)"
    return b
