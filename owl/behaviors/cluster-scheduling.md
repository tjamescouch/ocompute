# Cluster Scheduling

Running one program on many machines that differ in speed, join late, stall or disappear, with the answer unaffected by any of it.

## Flow
1. The caller names a cluster: `cluster` (every healthy automatic target on this network), `cluster(metal, lan-studio)`, or `cluster(..., tile=64)`.
2. [ir](../components/ir.md) finds the independent axis, as for [data-parallel-sharding](data-parallel-sharding.md).
3. The axis is cut into tiles of one width, at most 256 of them (64 for a float reduction), each worth at least 2^24 scalar operations. The width comes from the program alone.
4. Each target is probed on its own thread and starts work as soon as it answers; none waits for another.
5. A target pulls a lease: a run of neighbouring tiles worth about 50 ms at the speed it has shown (longer over a slow link), and never more than half its fair share of what is left. Speeds are remembered between calls.
6. A lease runs as blocks of 1, 8 or 64 tiles, each one kernel. A target tries the next size up once and keeps whichever was fastest.
7. A worker process receives a lease in one message. Graphs, and inputs that every tile reads whole, are sent once and then named by their SHA-256.
8. Partial results are put together in axis order, and the [Witness](../components/witness-monad.md) gets one record per target and kernel shape.

## Invariants
- The answer does not depend on which targets took part, how fast they were, or which were lost, provided each target rounds the same way. Targets that round floats differently (Metal and a CPU, say) may still differ in the last bits. Exact carriers never differ.
- A float reduction adds the same partial sums in the same order every time. It is never run as blocks, and never combined on a worker.
- A target compiles at most four kernel shapes per program: three block sizes and the shorter last tile.
- A lease counts once, however many targets answered it.
- A rented machine is never part of a cluster, named or not.
- A worker checks every graph and tensor against its hash, and every value against its carrier, before running anything.

## Failure Modes
- **A target fails:** its lease is queued again. A fault that may pass is forgiven once, and a dead worker process is started again; two in a row, or one that cannot pass, and the target is let go with a note.
- **A target stalls:** once its lease has taken twice as long as it should, an idle target runs the same lease, and the first answer wins. The answer does not wait for the stalled one, and neither do later calls: a worker that is busy for more than half a second counts as over its limits. One still silent 30 s after its job ended is stopped, and started again when next needed.
- **A target is over its load or memory limits, or is rated ten times slower at one tile than another at the whole job:** held in reserve, and used only if no healthy target is left.
- **A target's machine is hot:** it takes no lease until it is calm, and a warm one rests after each lease for as long as it worked ([thermal-management](thermal-management.md)). If every target left stays hot for `heat_wait` seconds (600), the job fails.
- **A worker stops part way to cool down:** its lease goes back to the queue and is not held against it.
- **Every target is lost:** `BackendError`, with the reason for each.
- **`strict=true`:** any target failing or missing is an error.
- **A worker has dropped a tensor to save memory:** it says which, and is sent everything again.
- **A worker older than this protocol:** left out, with a note to update it.
- **No independent axis, or too little work for two tiles:** the program runs whole on one target, with a note.
- **A short exact job, and one target with at least 80% of the rated speed:** it runs whole on that target, with a note, and in tiles if that fails. Real-valued jobs are always tiled.
- **This process stops:** the job is lost. [not-implemented: nothing is written to disk to resume from]

## Limits
- One axis is split, once. Programs that need machines to exchange data partway [not-implemented: refused or run whole, never approximated]
- A target works on one lease at a time and waits for the link between leases [partial: leases are made longer on slow links instead]
