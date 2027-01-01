# Cross-Hardware Verification

Certifying numerical or algebraic trustworthiness of heterogeneous acceleration by checking results across independent hardware backends or probabilistic algebraic witnesses.

## Flow
1. A caller invokes `.verify()` on a `Witness[T]` (or runs under a high-trust `via` policy such as `via (fpga, verify=metal)`).
2. For exact finite-field or polynomial IR graphs (`GF(p)`), [omni-jit](../components/omni-jit.md) evaluates Schwartz-Zippel random point fingerprints on an independent reference backend and bounds failure probability `<= (d/p)^K`.
3. For floating-point / PDE / optimization IR graphs, `ocompute` either re-evaluates the final objective/residual on a higher-precision backend (e.g., Colab A100 hardware `f64` or CPU `f64`) or spot-checks sampled slices across two distinct architectures.
4. [witness-monad](../components/witness-monad.md) records agreement status (`AGREE` within a worst-case bound on what rounding can do, or within `tol` if the caller gave one, `DISAGREE` with max discrepancy norm, or `UNDECIDED` where rounding alone could tip the result) directly inside the returned `Witness`.

## Failure Modes
- **The referee is the target itself:** Refused, also when it would come about through `auto` or a fallback.
- **The referee cannot run:** The answer is returned, unverified, with a note.
- **Silent precision loss or hardware bit-flip (e.g., overclocked GPU or timing-violating FPGA bitstream):** Discrepancy exceeds tolerance; the Witness explicitly flags `DISAGREE`, quarantines any promoted Tier-2 cache entry, or the target for that whole program if Tier 1 was wrong, and optionally returns the verified reference result.
- **Several targets shared a wrong answer:** Each is run again alone, on its part, beside the interpreter; those that are wrong are quarantined. If the fault does not show again, none is, and later answers carry a note. A rented machine is not run again.
