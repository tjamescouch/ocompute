# Witness Monad

The value of a computation, together with how it was made and how far to trust it.

## State
- `value`: an array; for a solve, its unknown, or a dict of them if there are several; for several definitions, a dict by name.
- `steps`: one record per program run, in order: the graph fingerprint, the backend and device, the precision, cache `hit`, `miss`, `none` or `solver`, and milliseconds spent lowering, compiling and running.
- `evidence`: one record per solve (status, objective, gradient) and per check (what was compared, the largest difference, the tolerance).
- `notes`: anything a reader should know, such as a fallback.

## Capabilities
- `pure(x)` wraps a value with no history.
- `map(f)` changes the value and keeps the history.
- `bind(f)` passes the value to a function that returns a Witness, and joins the two histories.
- `all(witnesses)` gathers values into a tuple and joins the histories in order. The branches have already run, one after another [partial: nothing runs in parallel]
- `verify(via)` runs the same program another way: see [cross-hardware-verification](../behaviors/cross-hardware-verification.md).
- `trust` is `DISAGREE`, `UNSOLVED`, `AGREE` or `UNCHECKED`, the first that applies.
- `str(w)` shows the value, the steps and the evidence.
- `via` lines inside a `sel` program choosing an ocompute backend [not-implemented: `via` in `sel` names a solver]

## Invariants
- Left identity, right identity and associativity hold for value, steps, evidence and notes.
- A failed solve or a disagreement stays in the evidence through `map`, `bind` and `all`.
- No environment variable, credential or input data is copied into a step, a note or a piece of evidence.
