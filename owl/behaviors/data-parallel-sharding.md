# Data-Parallel Sharding

Splitting an independent batch or associative reduction axis of one compute graph across multiple execution targets concurrently, and reassembling or folding partial shard outputs into a single Witness.

## Flow
1. The caller invokes an `@omnijit` function under a `shard(...)` `via` policy naming two or more targets (such as `shard(metal, cpu)`, `shard(cpu, k=4)`, `shard(metal, cpu, weights=speed)`, `shard(lan-studio, metal, weights=memory)`, or `shard(metal, cpu, axis=0)`).
2. [ir](../components/ir.md) traces axis independence from inputs to outputs to select a shardable extent `N >= 2` (honoring an explicit `axis` on the first sharded input when given, or picking the widest independent axis otherwise), identifying which inputs slice along that extent, which inputs replicate whole, and how each output reassembles:
   - **sliced** along a mapped output axis (concatenated in shard order),
   - **reduced** over the sharded axis by an associative reducer (`add`, `mul`, `min`, `max`, `and`, `or`, `xor`) or index selection (`argmin`, `argmax`), or
   - **invariant** across shards (computed once without duplication).
3. [fabric-router](../components/fabric-router.md) probes candidate targets, assigns contiguous non-empty intervals `[start, stop)` according to `weights` (`even` by default, `speed` by target throughput, or `memory` by probed free memory above admission limits), and shifts excess elements away from targets whose per-shard memory footprint exceeds their free memory headroom.
4. [ir](../components/ir.md) specializes a shard subgraph for each slice width (producing identical content hashes for equal-width shards whenever no non-broadcast constant is sliced), and [omni-jit](../components/omni-jit.md) compiles or reuses cached artifacts per `(ir_hash, target)`.
5. [backends](../components/backends.md) executes all shards concurrently across their placed targets, passing sliced views for sharded inputs and full arrays for invariant inputs.
6. The runtime concatenates sliced outputs, folds partial reductions (and offset-adjusted `argmin` / `argmax` winners preserving first-tie and first-NaN rules) under the carrier's exact or floating-point arithmetic, and returns a [witness-monad](../components/witness-monad.md) `Witness` whose provenance DAG records all concurrent shard executions and slice intervals.

## Failure Modes
- **Explicit `axis` is out of range or coupled across elements (by `roll`, `slice`, `concat`, `take` along the table axis, `contract` inner dimension, `reshape` mixing the axis, or a reduction followed by further operations):** Refused immediately with `IRError` naming the coupling construct.
- **No independent shardable axis of extent at least 2:** Refused with `IRError` when `strict=true`; otherwise executed whole on the first healthy target with an explicit note in Witness provenance.
- **Shard axis shorter than the target list (`2 <= N < K`):** Splits into `N` unit-width shards across the first `N` targets and notes the unused targets in Witness provenance.
- **A shard target is unhealthy or fails during compilation or execution:** Re-routes that shard to an eligible healthy fallback target with a note in its Witness record (or raises `RoutingError` / `BackendError` when `strict=true`).
- **Verification of a sharded Witness:** [cross-hardware-verification](cross-hardware-verification.md) refuses any referee target that ran any shard, checks exact carriers bit-for-bit (including random-point polynomial checks over `GF(p)`), and holds floating-point map-reduce sums to the graph's summation-order rounding bound.
