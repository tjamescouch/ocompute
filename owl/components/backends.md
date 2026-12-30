# Backends

Uniform runtime execution contract abstracting local CPUs/GPUs, LAN cluster nodes, FPGAs, burst cloud GPUs, and peer-to-peer browser WebGPU rings.

## State
- Per-backend device handles, buffer pools, exclusive hardware locks (for serial/JTAG/FIFO FPGAs), and active peer channel tables (for WebRTC browser rings).

## Capabilities
- **Local & LAN Native Backends:** Execute JIT artifacts on local CPU/Metal/CUDA or dispatch across LAN nodes (integrating cleanly with Command Center's SSH job runner and pollable queue).
- **FPGA Backend:** Acquire exclusive board lock, verify or flash base overlay bitstream when needed, stream Tier-1 overlay configuration frames and input vectors over USB-FIFO / LiteEth UDP / PCIe DMA, and read back hardware cycle counters and output buffers.
- **Cloud Burst Backend (Opt-In):** Lease or connect to remote GPU runtimes (such as Google Colab A100/L4), track compute-unit burn rate, stream compiled JAX/CUDA stages, and auto-disconnect on idle or budget limit.
- **Browser Ring Backend:** Join peer browser tabs/devices over WebRTC binary `RTCDataChannel`s arranged in a logical ring (no central tensor relay), JIT-compile WGSL/WASM modules in each peer's WebGPU context, and forward intermediate activations hop-by-hop around the ring.

## Interfaces
- **exposes:** `probe() -> TargetTelemetry`, `compile_target()`, and `execute(artifact, inputs) -> RawExecutionResult` (outputs + timing, device ID, precision, cycle/energy telemetry).
- **depends on:** Optional host hardware runtimes loaded on demand.

## Invariants
- Every non-shareable physical device (such as a USB-attached FPGA) is guarded by an atomic lock so two dispatches never interleave on the wire.
- Browser ring peers reconfigure or fail cleanly with retryable stage errors when a tab disconnects mid-ring rather than hanging indefinitely.
- Missing optional SDKs disable only that specific backend without breaking core `ocompute` imports.
