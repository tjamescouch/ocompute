# Backends

Uniform runtime execution contract abstracting local CPUs/GPUs, LAN cluster nodes, FPGAs, burst cloud GPUs, and peer-to-peer browser WebGPU rings.

## State
- Per-backend device handles, buffer pools, exclusive hardware locks (for serial/JTAG/FIFO FPGAs), and active peer channel tables (for WebRTC browser rings).

## Capabilities
- **Local & LAN Native Backends:** Execute JIT artifacts on local CPU/Metal/CUDA or dispatch across LAN nodes (integrating cleanly with Command Center's SSH job runner and pollable queue). [partial: LAN nodes come from Command Center's registry over its SSH rules, but its job queue is not used, and no run has been made against a real node]
- **FPGA Backend:** Acquire exclusive board lock, verify or flash base overlay bitstream when needed, stream Tier-1 overlay configuration frames and input vectors over USB-FIFO / LiteEth UDP / PCIe DMA, and read back hardware cycle counters and output buffers. [partial: serial port only, no USB-FIFO, UDP or PCIe; the host checks that the overlay is present but does not flash it; never run on a board]
- **Cloud Burst Backend (Opt-In):** Lease or connect to remote GPU runtimes (such as Google Colab A100/L4), track compute-unit burn rate, stream compiled JAX/CUDA stages, and auto-disconnect on idle or budget limit. [partial: connects through a command you supply; does not lease a runtime; never run against a paid machine]
- **Browser Ring Backend:** Join peer browser tabs/devices over WebRTC binary `RTCDataChannel`s arranged in a logical ring (no central tensor relay), JIT-compile WGSL/WASM modules in each peer's WebGPU context, and forward intermediate activations hop-by-hop around the ring. [partial: JavaScript where WebGPU is missing, no WASM]

## Interfaces
- **exposes:** `probe() -> TargetTelemetry`, `compile_target()`, and `execute(artifact, inputs) -> RawExecutionResult` (outputs + timing, device ID, precision, cycle/energy telemetry). [partial: no energy telemetry]
- **depends on:** Optional host hardware runtimes loaded on demand.

## Invariants
- Every non-shareable physical device (such as a USB-attached FPGA) is guarded by an atomic lock so two dispatches never interleave on the wire.
- Browser ring peers reconfigure or fail cleanly with retryable stage errors when a tab disconnects mid-ring rather than hanging indefinitely.
- Missing optional SDKs disable only that specific backend without breaking core `ocompute` imports.
