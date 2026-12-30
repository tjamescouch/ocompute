# Cross-Hardware Verification

Runs the same program a second way and compares the answers.

## Flow
1. The caller uses `w.verify("cpu")`, or passes `verify="cpu"` to the call.
2. The same source, data and seed run on the second backend.
3. Each evaluated value is compared element by element. Each solve is compared by whether it succeeded and by its objective, because two correct solvers can stop at different, equally good points.
4. The comparison is added to the evidence as `AGREE` or `DISAGREE`, with the largest difference and the tolerance.

## Tolerances
A share of `max(1, |reference|)`: `1e-10` for values and `1e-7` for objectives, or `1e-5` for both if either side is float32. A caller can pass another. These are the figures of omnicompile's `compare-targets`.

## How independent each check is
- `cpu` against Metal: separate kernels and arithmetic, but the same parser, lowering and derivatives. It catches faults in code generation and precision.
- `sel` against either: separately written throughout. It catches faults in lowering too.

## Failure Modes
- **The answers differ:** `DISAGREE`. The first answer is still returned, and `trust` shows the disagreement.
- **A value is not finite on one side only:** `DISAGREE`.
- **The second backend cannot run the program:** the error is raised. It is never counted as agreement.
- **Random draws:** `sel` and `sel2metal` draw different numbers for everything except `rng`, `rngstep` and `rngunit`, so checking such a program against `sel` reports `DISAGREE`.

Schwartz-Zippel fingerprints for finite fields [not-implemented: no finite-field carrier]
