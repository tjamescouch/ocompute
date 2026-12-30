# ocompute

Runs one Selection Calculus (`.sel`) program on whatever hardware is present: it compiles the program when it is called, reuses the compiled kernel when that is safe, and returns the answer with a record of how it was made.

ocompute is the runtime of [omnicompile](https://github.com/tjamescouch/omnicompile). The compilers are `sel`, `sel2metal` and `sel2rtl`; ocompute drives them and contains no compiler of its own.

## Components
- [ir](components/ir.md) - The lowered graph ocompute runs, and the fingerprint that says when two graphs are the same
- [omni-jit](components/omni-jit.md) - Lowers on every call, compiles on the first, and reuses the kernel after that
- [fabric-router](components/fabric-router.md) - Chooses the device, and says why
- [backends](components/backends.md) - The devices a program can run on
- [witness-monad](components/witness-monad.md) - The answer, how it was made, and how far to trust it

## Behaviors
- [jit-and-dispatch](behaviors/jit-and-dispatch.md) - One call, from source text to Witness
- [cross-hardware-verification](behaviors/cross-hardware-verification.md) - Running the program a second way and comparing
- [browser-ring-execution](behaviors/browser-ring-execution.md) - Splitting a program across browsers [not-implemented: see there]

## Order of work
1. **Local JIT:** CPU and Metal in one process, with verification. Built.
2. **More devices:** CUDA, then WebGPU, through the backends `sel2metal` already has.
3. **Silicon:** `sel2rtl` Verilog, simulated first and then on a board.
4. **More than one machine:** LAN, browsers, cloud.

## Omnicompile stages
- Stages 1 to 3 apply (specification, CPU, GPU).
- Stage 4 (silicon) and stage 5 (browser) apply [not-implemented: steps 2 and 3 of the order of work]

## Constraints
See [constraints.md](constraints.md).
