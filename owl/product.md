# ocompute

An omni-JIT compilation and heterogeneous dispatch library that just-in-time lowers hardware-neutral mathematical programs onto CPUs, Metal/CUDA GPUs, FPGAs, cloud runtimes, and peer-to-peer browser rings inside a composable Witness monad.

## Components
- [ir](components/ir.md) - Domain-polymorphic intermediate representation spanning tensors, semirings, finite fields, bitwise logic, and variational objectives
- [omni-jit](components/omni-jit.md) - Tiered just-in-time compiler lowering IR graphs on the fly into device-native shaders, kernels, or FPGA overlay configurations that need no place and route
- [fabric-router](components/fabric-router.md) - Telemetry-, latency-, and budget-aware scheduler matching JIT-compiled stages to available compute targets
- [backends](components/backends.md) - Uniform runtime drivers for local GPUs, FPGAs, burst cloud accelerators, and WebRTC/WebGPU browser rings
- [jobs](components/jobs.md) - Job queue, HTTP handler and MCP server that never ask for hardware
- [witness-monad](components/witness-monad.md) - Monadic computation and provenance container integrating directly with Selection Calculus (`sel`)

## Behaviors
- [jit-and-dispatch](behaviors/jit-and-dispatch.md) - Tracing/lowering a program at call time, caching compiled artifacts, routing to healthy hardware, and returning a Witness
- [data-parallel-sharding](behaviors/data-parallel-sharding.md) - Splitting a batch or associative map-reduce axis concurrently across heterogeneous targets
- [cluster-scheduling](behaviors/cluster-scheduling.md) - Tiles pulled by machines of any speed, surviving stalls and losses
- [browser-ring-execution](behaviors/browser-ring-execution.md) - JIT-shipping WGSL/WASM kernels across peer-to-peer browser nodes in a decentralized ring topology
- [memory-management](behaviors/memory-management.md) - Refusing work that will not fit, and stopping work that runs away
- [thermal-management](behaviors/thermal-management.md) - Resting warm hosts and keeping work off hot ones
- [cross-hardware-verification](behaviors/cross-hardware-verification.md) - Auditing or dual-executing critical stages across independent backends to certify result trustworthiness

## Constraints
See [constraints.md](constraints.md).
