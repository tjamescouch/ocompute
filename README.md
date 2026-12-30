# ocompute

> **⚠️ Experimental Software:** Early-stage architecture and [OWL](https://github.com/tjamescouch/owl) specification under active design. APIs, intermediate representations, and backend contracts may change without notice.

**Omni-compilation and heterogeneous compute dispatch wrapped in a Selection Calculus (`sel`) Witness monad.**

`ocompute` lets you express **what** to compute once—across dense/sparse tensors, semirings (`siglang`), finite fields (`aleph`), bitwise Boolean circuits (`liquid-fpga`), or variational objectives (`sel`)—and compiles + dispatches each stage to whatever hardware fits best:

- **Apple Silicon GPUs** (Metal / MLX on Mac Studio & MacBook Pro)
- **NVIDIA CUDA GPUs** (local Linux workstations & burst Google Colab A100/L4 runtimes)
- **FPGAs** (parameterized SRAM overlays & synthesizable Verilog bitstreams over USB-FIFO, LiteEth UDP, or PCIe)
- **Browser Peers** (WebGPU compute + serverless WebRTC ring/mesh topologies with zero central coordinator)
- **Multi-core CPUs** (SIMD / SWAR fallback & reference oracle)

Every computation runs inside a **`Witness` monad** compatible with [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel): you don't just get a tensor or scalar back—you get composable provenance (which device, backend, precision, and wall/thermal cost produced it, plus optional cross-hardware or Schwartz-Zippel verification certificates).

## Specification

See [owl/product.md](owl/product.md) for the full declarative OWL specification:

- **Components:**
  - [ir](owl/components/ir.md) — Domain-polymorphic compute & algebraic intermediate representation
  - [omni-jit](owl/components/omni-jit.md) — Tiered multi-target JIT compiler (Metal, CUDA/JAX, two-tier FPGA overlay + async RTL cache, WGSL/WASM, CPU SWAR)
  - [fabric-router](owl/components/fabric-router.md) — Capability-, thermal-, and cost-aware heterogeneous scheduler
  - [backends](owl/components/backends.md) — Uniform execution contract across LAN nodes, FPGAs, cloud burst runtimes, and WebRTC browser rings
  - [witness-monad](owl/components/witness-monad.md) — Composable monadic Witness wrapper for `sel` integration
- **Behaviors:**
  - [jit-and-dispatch](owl/behaviors/jit-and-dispatch.md)
  - [browser-ring-execution](owl/behaviors/browser-ring-execution.md)
  - [cross-hardware-verification](owl/behaviors/cross-hardware-verification.md)
- **Constraints:** [owl/constraints.md](owl/constraints.md)

## License

[MIT](./LICENSE) © 2026 James Couch
