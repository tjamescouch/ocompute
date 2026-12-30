# Witness Monad

Composable monadic container wrapping every `ocompute` computation so values travel permanently paired with verifiable execution provenance and numerical/algebraic trust evidence—designed as a native companion to Selection Calculus (`sel`).

## State
- Wrapped result value `value` (scalar, tensor, circuit, or symbolic object).
- Structured `provenance` log: sequence of executed IR hashes, target hardware IDs, backend tiers (e.g., `metal-jit`, `fpga-overlay-tier1`, `cuda-colab-a100`, `webgpu-ring-4peers`), precision mode, wall/kernel duration, and hardware counters.
- Trust & verification certificate `evidence`:
  - Solver convergence / gradient norms / multi-start agreement (matching `sel` witnesses)
  - Optional cross-backend discrepancy bounds (e.g., `max_abs_err` between FPGA/WebGPU and CPU/FP64 oracle, or Schwartz-Zippel finite-field collision probability `<= (d/p)^K`).

## Capabilities
- **Monadic composition:**
  - `pure(x)`: Lift a plain value into a trivial local Witness.
  - `bind(fn)` / `flat_map(fn)`: Sequence dependent stages across *different* hardware backends while accumulating provenance and propagating failure/disagreement notes automatically (e.g., FPGA bitwise pre-filter → Metal tensor solve → Colab FP64 refinement).
  - `map(fn)`: Transform the wrapped value within the computation context.
  - `all(witnesses)` / `zip`: Execute independent branches in parallel across heterogeneous nodes (e.g., two FPGAs + M3 Ultra simultaneously) and merge their provenance DAGs.
  - `verify(via=...)`: Dual-run or spot-check a computation against a second independent backend or algebraic fingerprint oracle, upgrading the Witness trust level (or flagging `DISAGREE`).
- Render concise, human- and `sel`-readable witness summaries showing both the answer and why/how far to trust it.

## Interfaces
- **exposes:** `Witness[T]` monad (`pure`, `map`, `bind`, `all`, `verify`), `@omnijit` decorator returning `Witness[T]`, and `sel` `via` backend adapter hooks.
- **depends on:** [ir](ir.md), [omni-jit](omni-jit.md), [fabric-router](fabric-router.md), and [backends](backends.md).

## Invariants
- **Monad laws:** Left identity, right identity, and associativity hold over value semantics while provenance forms an associative append-DAG.
- **Honest trust:** Precision downgrades, non-convergent solves, or cross-backend discrepancies beyond tolerance are always recorded visibly in `evidence`—never silently swallowed.
