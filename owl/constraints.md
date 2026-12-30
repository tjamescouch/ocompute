# Constraints

## Separation of concerns
- A program says *what* is computed. Where it runs is an argument of the call, never part of the program.
- ocompute contains no compiler. A language feature that is missing is added to `sel` first, then to `sel2metal` and `sel2rtl`.

## Correctness
- A cached kernel never answers for data, shapes or constants it was not compiled for.
- Every backend is held to the `cpu` backend, and the `cpu` backend to the `sel` interpreter, in CI.
- Each of those checks is shown to fail when a fault is planted.

## Network and secrets
- Running a program opens no network connection. Any later backend that leaves the machine is off unless the caller names it, and one that leaves the LAN also needs a budget [not-implemented: no such backend exists]
- No credential or environment variable is written to a Witness, a log or a cache.

## Shared hardware
- A device that cannot be shared, such as an FPGA on USB, is locked for the length of a run [not-implemented: no such backend exists]
- A peer's program runs only inside a browser's WebGPU or WebAssembly sandbox, with limits on memory and steps [not-implemented: no peer backend exists]

## Dependencies
- Running needs Python 3.10 or later and NumPy. Building needs a C++20 compiler and `make`, and on Linux OpenBLAS, LAPACK and zlib.
- `sel` and JAX are optional, for verification.
- Specification file names are lowercase Markdown.
