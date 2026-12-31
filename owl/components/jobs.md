# Jobs

One way in for work from outside the process: a program and its inputs, never hardware, submitted once and read back by id, over HTTP or as MCP tools.

## State
- A bounded queue of jobs not yet run and a bounded memory of finished ones, both held to a byte limit; a server `epoch` that changes at each restart.

## Capabilities
- Accept a program as one written expression (with `name = expression` lines before it) or as an IR graph with its hash, and inputs as numbers, raw bytes, or a recipe (`random`, `zeros`, `iota`) made only when the job runs.
- Run each job through `via cluster`, optionally check it with the numpy interpreter, and answer with the values, their trust, which machines ran it, and any notes.
- Give the same job the same id, so sending it twice runs it once unless `fresh` is set. Failed, cancelled and `DISAGREE` jobs run again when sent again.
- Cancel a queued job. [not-implemented: a running job cannot be cancelled]
- Summarize a large output by shape, carrier and hash, and serve slices of it.

## Interfaces
- **exposes:** `Jobs.submit / status / wait / result / cancel / list`; `handle(method, path, headers, body, key)` for `/jobs`, `/jobs/<id>` and `/jobs/<id>/result`, to be mounted by whichever server owns the cluster's address; `python3 -m ocompute.mcp`, a stdio MCP server with `submit_job`, `job_status`, `job_result` and `cluster_status`.
- **depends on:** [ir](ir.md), [fabric-router](fabric-router.md) and its cluster policy, and [witness-monad](witness-monad.md).

## Invariants
- A program is walked against fixed lists of syntax, functions and methods. It is never evaluated as Python, and no attribute outside those lists is read.
- Source length, graph size, loop steps, operations, input bytes and memory are checked before an array is allocated.
- A job that names hardware is refused.
- Every HTTP answer, errors included, says `Cache-Control: no-store`; none carries a CORS header; none is given without the bearer key; none contains a traceback.
- Jobs live in memory only. After a restart an old id is unknown and the epoch differs, so a client can tell and send the job again.
- The MCP server writes nothing but protocol messages to stdout and leaves when stdin closes. It has a queue of its own, not the HTTP server's. [partial: MCP 2026-07-28 and the `initialize` handshake of 2025-11-25, 2025-06-18 and 2024-11-05]
