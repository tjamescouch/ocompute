# Fabric Router

Capability-, thermal-, latency-, and budget-aware scheduler that decides *where* each JIT-compiled stage executes across available local, LAN, FPGA, browser-ring, and cloud hardware.

## State
- Live hardware catalog containing discovered/registered execution targets, their capabilities (`metal`, `cuda`, `fpga`, `fp64`, `webgpu`, `cpu`), memory headroom, thermal/load status, interconnect bandwidth, and cost policy.

## Capabilities
- Match IR stage requirements (such as strict hardware `f64`, bitwise gate density, VRAM footprint, or low-latency streaming) against eligible backends.
- Honor explicit user or `sel` `via` directives (e.g., `via metal`, `via fpga`, `via colab`, `via browser-ring(peers=4)`) while providing automatic cost/latency placement under `via auto`.
- Enforce thermal and load admission thresholds on local machines (shedding or queueing work away from hot laptops onto desktop workstations, attached FPGAs, or opt-in cloud burst nodes).
- Partition large pipeline, data-parallel, or associative map-reduce stages across multi-target topologies (`pipeline(...)` and `shard(...)`), weighted evenly, by throughput (`weights=speed`), or by probed free memory (`weights=memory`), while capping shards to each target's memory headroom. [partial: inside a single WebRTC browser ring, peers still run pipeline stages rather than in-ring allreduce]

- Let targets pull tiles at their own pace (`cluster(...)`): see [cluster-scheduling](../behaviors/cluster-scheduling.md).

## Interfaces
- **exposes:** `route(ir_graph, policy) -> ExecutionPlan` mapping each stage to concrete target endpoints and transport links.
- **depends on:** [ir](ir.md) cost metadata and live telemetry from [backends](backends.md).

## Invariants
- Never routes strict-precision workloads (such as `f64` or exact `GF(p)`) onto a backend that silently downcasts below requested precision unless explicitly permitted by policy.
- Never routes data off the local network (to cloud runtimes or external WebRTC signaling) unless explicitly authorized by the active `via` policy and remaining budget.
- Never dispatches onto a thermally throttled or disk/memory-starved local node when a healthy alternative or queue slot exists.
