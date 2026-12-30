# Fabric Router

Capability-, thermal-, latency-, and budget-aware scheduler that decides *where* each JIT-compiled stage executes across available local, LAN, FPGA, browser-ring, and cloud hardware.

## State
- Live hardware catalog containing discovered/registered execution targets, their capabilities (`metal`, `cuda`, `fpga`, `fp64`, `webgpu`, `cpu`), memory headroom, thermal/load status, interconnect bandwidth, and cost policy.

## Capabilities
- Match IR stage requirements (such as strict hardware `f64`, bitwise gate density, VRAM footprint, or low-latency streaming) against eligible backends.
- Honor explicit user or `sel` `via` directives (e.g., `via metal`, `via fpga`, `via colab`, `via browser-ring(peers=4)`) while providing automatic cost/latency placement under `via auto`.
- Enforce thermal and load admission thresholds on local machines (shedding or queueing work away from hot laptops onto desktop workstations, attached FPGAs, or opt-in cloud burst nodes).
- Partition large pipeline or map-reduce stages across multi-node topologies (such as memory-weighted ring shards across LAN Macs or WebRTC browser peers). [partial: pipelines only, split evenly or by speed; no map-reduce and no split by memory]

## Interfaces
- **exposes:** `route(ir_graph, policy) -> ExecutionPlan` mapping each stage to concrete target endpoints and transport links.
- **depends on:** [ir](ir.md) cost metadata and live telemetry from [backends](backends.md).

## Invariants
- Never routes strict-precision workloads (such as `f64` or exact `GF(p)`) onto a backend that silently downcasts below requested precision unless explicitly permitted by policy.
- Never routes data off the local network (to cloud runtimes or external WebRTC signaling) unless explicitly authorized by the active `via` policy and remaining budget.
- Never dispatches onto a thermally throttled or disk/memory-starved local node when a healthy alternative or queue slot exists.
