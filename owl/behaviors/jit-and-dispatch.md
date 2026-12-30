# JIT and Dispatch

One call, from source text to Witness.

## Flow
1. The caller writes `f = ocompute.jit(source)` and calls `f(A=A, x=x)`, or uses `ocompute run program.sel --data in.npz`.
2. The program is lowered with this call's data and fingerprinted ([ir](../components/ir.md)).
3. The backend is chosen ([fabric-router](../components/fabric-router.md)).
4. On Metal, a cached kernel is reused if the fingerprint and backend match. Otherwise one is compiled and kept ([omni-jit](../components/omni-jit.md)).
5. This call's data is written to the kernel's inputs, and it runs.
6. The answer comes back as a [Witness](../components/witness-monad.md).

A program that solves for something runs whole, in order, so later definitions see the solved values.

## Failure Modes
- **The program is wrong, or uses something the compiler cannot lower:** `Refused`, with the compiler's message.
- **The named backend is not available here:** `Unavailable`, with the reason.
- **The GPU fails under `auto`:** the CPU answers, and the Witness notes the failure.
- **The library has not been built:** `Unavailable`, naming `ocompute build`.
