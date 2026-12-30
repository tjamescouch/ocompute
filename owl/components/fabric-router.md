# Fabric Router

Decides where a program runs.

## Capabilities
- `via` names a backend: `cpu`, `metal-f32` or `metal-df64` (`metal` is short for `metal-df64`).
- `via="auto"` (the default) uses `metal-df64` when a GPU is present and the graph does at least 4 million element operations, and the CPU otherwise. For a solve, `sel2metal`'s own rule decides.
- Under `auto`, a GPU failure is retried on the CPU, and the Witness notes the failure.
- Load, heat and memory admission; budgets; LAN, cloud and browser targets [not-implemented: there is one machine and one process]

## Invariants
- A named backend is used or the call fails. It is never swapped for another.
- `auto` never chooses `metal-f32`: float32 is used only when asked for by name.
- Running a program opens no network connection.
