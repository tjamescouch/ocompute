# Browser Ring Execution

Decentralized execution of a partitioned compute graph across peer-to-peer browser nodes using WebRTC data channels and WebGPU compute shaders with no central data coordinator.

## Flow
1. Participating browser nodes exchange lightweight WebRTC session descriptions via an initial bootstrap room (LAN or opt-in signaling) and establish direct binary `RTCDataChannel` links arranged in a logical ring (`Peer 0 -> Peer 1 -> ... -> Peer N-1 -> Peer 0`).
2. Each peer advertises its WebGPU adapter limits (max buffer size, `shader-f16` support, workgroup limits) around the ring. [partial: each peer tells the local server, not the ring]
3. [fabric-router](../components/fabric-router.md) partitions the IR pipeline or ring-allreduce stages proportionally to each peer's memory and compute capacity. [partial: pipeline stages by measured speed; no ring-allreduce]
4. Each peer runs [omni-jit](../components/omni-jit.md) locally in-browser to JIT-compile its assigned IR partition into WGSL compute shaders (`GPUShaderModule`) and WASM host glue. [partial: this machine lowers each partition to WGSL and the peer compiles that; no WASM]
5. Execution proceeds around the ring: Peer `k` runs its WebGPU compute pass, maps the boundary activation/state buffer, and streams binary chunks directly to Peer `(k + 1) mod N` over WebRTC until all pipeline steps or ring reductions complete.
6. The initiating peer assembles the final output and per-hop latency/adapter records into a [witness-monad](../components/witness-monad.md) `Witness`.

## Failure Modes
- **Peer tab closes or stalls mid-ring:** Heartbeat timeout triggers ring healing—surviving peers splice out the dropped node and re-route the affected partition from the last checkpointed boundary buffer.
- **Background tab throttling:** Peers detect degraded frame/timer cadence and shed shard weight during the next ring rebalance.
- **WebGPU unavailable on a peer:** Peer automatically falls back to WASM SIMD for small stages or marks itself ineligible for heavy GPU shards. [partial: falls back to JavaScript, not WASM SIMD]
