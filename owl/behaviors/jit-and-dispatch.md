# JIT and Dispatch

End-to-end execution flow when an `@omnijit` function or `sel` program is invoked across heterogeneous hardware.

## Flow
1. The caller invokes an `@omnijit` function (or `sel` expression with a `via` policy) on concrete inputs.
2. [ir](../components/ir.md) traces or lowers the expression into a canonical, content-hashed IR graph annotated with domain, precision, and memory metadata. A function is not traced again while nothing that it can read has changed, as shown by its byte code and the values it reaches; where that cannot be shown, it is traced on every call.
3. [fabric-router](../components/fabric-router.md) queries live telemetry from [backends](../components/backends.md) and produces an `ExecutionPlan` assigning each stage to the optimal healthy target respecting thermal, LAN/cloud boundary, and budget constraints.
4. For each planned stage, [omni-jit](../components/omni-jit.md) looks up `(ir_hash, target_arch, shape_signature, precision)` in the artifact cache; on a miss, it JIT-compiles the stage (e.g., MSL shader, CUDA/XLA kernel, WGSL module, or Tier-1 FPGA overlay config frame) and caches the artifact.
5. [backends](../components/backends.md) executes the compiled stage(s), streaming intermediate buffers across devices if pipelined, and collects timing and hardware counters.
6. [witness-monad](../components/witness-monad.md) packages the final output, provenance DAG, and convergence/precision notes into a `Witness[T]` returned to the caller.
7. If a stage was marked hot on an FPGA target, [omni-jit](../components/omni-jit.md) optionally schedules an asynchronous Tier-2 RTL synthesis job in the background for future calls.

## Failure Modes
- **Target busy or thermally throttled:** [fabric-router](../components/fabric-router.md) transparently re-routes to the next eligible backend (or queues) and records the fallback in the Witness provenance.
- **JIT compilation failure on experimental target:** Falls back to a verified reference backend (e.g., CPU/Metal) unless strict target pinning was requested, logging the compiler diagnostic in Witness notes.
- **Off-LAN cloud dispatch without opt-in:** Rejected immediately before any network socket opens outside the LAN.
