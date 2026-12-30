# Omni-JIT

Turns a lowered graph into something a device can run, and keeps it for next time.

## State
- A cache in the process from `(graph fingerprint, backend)` to a compiled Metal pipeline with its buffers. It holds 64 entries and drops the least recently used.
- Nothing on disk [not-implemented: macOS keeps its own shader cache, which ocompute neither reads nor controls]

## Capabilities
- **Metal:** emit Metal Shading Language with `sel2metal` and compile it at call time, in `metal-f32` or `metal-df64`.
- **CPU:** walk the graph with vectorised float64 kernels. Nothing is compiled, and the record says so.
- **Solves** (`@`, `min`, `max`, roots and the definitions that use them) run through `sel2metal`'s own solver loop. It compiles for itself and reuses shaders with identical source, so the record reports the cache as `solver`, neither a hit nor a miss.
- **CUDA and WebGPU** [not-implemented: `sel2metal` has both runtimes; ocompute's build does not link them]
- **FPGA overlay, and Verilog in the background** [not-implemented: step 3 of the order of work]

## Invariants
- The program is lowered again on every call, with that call's data. Only compilation is skipped on a hit.
- A hit gives the same bits as compiling afresh.
- A changed scalar, shape, seed or program can never be answered by a kernel compiled for the old one.
- A compile error becomes an error with the compiler's message. It never ends the caller's process.
