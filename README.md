# ocompute

> **⚠️ Experimental Software:** Early-stage architecture and [OWL](https://github.com/tjamescouch/owl) specification under active design. APIs, intermediate representations, and backend contracts may change without notice.

**Omni-compilation and heterogeneous compute dispatch wrapped in a Selection Calculus (`sel`) Witness monad.**

```python
import numpy as np
import ocompute as oc

@oc.omnijit
def f(a, b):
    return (a @ b + a).sum(0)

F = oc.gf(2147483647)
r = np.random.default_rng(0)
a, b = (oc.array(r.integers(0, 2147483647, (512, 512)), F) for _ in "ab")

w = f.on("metal")(a, b).verify("cpu")   # same function, another target, then a second opinion
w.value                                 # the answer
print(w)                                # where it ran, how long it took, how far to trust it
```

The function never says where it runs. `f.on(...)` does:

| `via` | Meaning |
|---|---|
| `auto` | the healthy target with the lowest estimated time |
| `metal`, `cpu`, `cuda`, `fpga` | that one, falling back with a note in the Witness |
| `(metal, strict=true)` | that one or an error |
| `(fpga, verify=metal)` | run on one, check on the other |
| `pipeline(metal, cpu)` | split the graph across them |
| `browser-ring(peers=4)` | browser tabs over WebRTC |
| `mycloud(budget=2)` | a rented machine you registered; refused without a budget |

## What is checked

Each target is compared with a plain numpy interpreter that shares no code with the kernel emitter, on
random programs over 13 carriers: `f16 f32 f64 i32 u32 u64 u1`, four `GF(p)` and two fixed-point formats.

| Target | How it was checked | Status |
|---|---|---|
| CPU (C, 64-way SWAR for bits) | random programs | works |
| Metal (through MLX) | random programs on an M3 Ultra | works |
| FPGA overlay, simulated | random programs in Icarus Verilog; small ones **proved equal for every input** with yosys | works in simulation |
| FPGA board | the full design driven through its serial pins in simulation | **never run on a board** |
| Browser ring | random programs in headless Chrome, 3 peers, WebGPU and JavaScript; a tab killed mid-job | works on one machine |
| CUDA | the emitted CUDA C run on a CPU through a stand-in for CuPy | **never run on an NVIDIA GPU** |
| LAN node | the worker over a local pipe; the SSH command and address rules | **never run against another machine** |
| Cloud | budgets, idle teardown and refusals, with a local worker | **never run against a paid machine** |
| `.sel` through [sel2metal](https://github.com/tjamescouch/sel2metal) | random real-valued programs on its CPU and df64 Metal targets | works |

The checks are themselves checked. The tests plant faults (a wrong modulus in the emitter, a flipped bit in
an FPGA configuration, a backend that is right only at zero, a Tier-2 build off by one) and fail unless each
is caught.

Kernel times on an M3 Ultra, second run, including copies to and from the GPU:

| | CPU | Metal |
|---|---|---|
| matrix product over GF(2³¹−1), 512² | 15 ms | 1.5 ms |
| min-plus product, 512² | 5.9 ms | 1.1 ms |
| Game of Life, 2048², 64 steps, bit-packed | 11 ms | 2.0 ms |
| sum of squares, 8M `f32` | 0.7 ms | 3.7 ms |

## Install

```sh
pip install "ocompute[metal] @ git+https://github.com/tjamescouch/ocompute"
```

Only numpy is required. Everything else is found at run time, and a missing tool disables only its own
target: `clang` for CPU kernels (else numpy), MLX for Metal, CuPy for CUDA, `iverilog` and `yosys` for the
FPGA, Chrome for a ring, `sel2metal` on `PATH` or in `$SEL2METAL`.

## More

**Witness.** `map`, `bind`, `all` and `zip` compose results and keep their provenance as a graph. `trust` is
`AGREE` only when a check covers every stage, and `DISAGREE` if any check failed. Plain `verify()` asks the
numpy interpreter, the most independent referee; CPU, Metal, CUDA and the ring share one kernel emitter. A polynomial program over
`GF(p)` is also tried at random points; a wrong polynomial of no greater degree `d` slips past `K` of them
with probability at most `(d/p)^K`.

**Browser ring.** `print(oc.browser_ring())`, then open that address in a few tabs. The local server only
introduces the tabs and feeds the first one; tensors between stages go from tab to tab. Pass
`host="<your LAN address>"` for other machines. Browsers offer WebGPU only on localhost or https, so give
`cert` and `key` too, or those tabs compute in JavaScript.

**LAN.** `for n in oc.lan_nodes(): oc.runtime().register(n)` adds each machine in Command Center's registry
as `lan-<name>`, over SSH with its pinned host keys. `ocompute` must be installed there.

**Rented machines.** `oc.runtime().register(oc.CloudBackend("mycloud", ["ssh", "gpu-host", "python3 -m ocompute.worker"], rate=1.5, session_budget=5))`.
The meter starts with the first run and stops at a budget or after five idle minutes. Pass `teardown=[...]`
to run your provider's stop command; without it, only the connection is closed.

**`.sel` programs.** `oc.sel.run(source, data, via="metal-df64")` returns a Witness holding the solver's
evidence, `oc.sel.compare(source)` runs one program on every target, and `oc.sel.build_rtl(...)` hands it to
[sel2rtl](https://github.com/tjamescouch/sel2rtl).

**Derivatives.** `oc.derivative(fn)` is exact over any carrier, finite fields included.

**FPGA.** See [boards/icesugar-pro](boards/icesugar-pro/README.md).

## Test

```sh
pip install -e ".[test]" && python -m pytest
```

Tests for tools you do not have are skipped.

## Specification

See [owl/product.md](owl/product.md) for the full declarative OWL specification. Lines tagged `[partial: …]` or `[not-implemented: …]` say what is still missing:

- **Components:**
  - [ir](owl/components/ir.md) — Domain-polymorphic compute & algebraic intermediate representation
  - [omni-jit](owl/components/omni-jit.md) — Tiered multi-target JIT compiler (Metal, CUDA, two-tier FPGA overlay, WGSL, CPU SWAR)
  - [fabric-router](owl/components/fabric-router.md) — Capability-, thermal-, and cost-aware heterogeneous scheduler
  - [backends](owl/components/backends.md) — Uniform execution contract across LAN nodes, FPGAs, cloud burst runtimes, and WebRTC browser rings
  - [witness-monad](owl/components/witness-monad.md) — Composable monadic Witness wrapper for `sel` integration
- **Behaviors:**
  - [jit-and-dispatch](owl/behaviors/jit-and-dispatch.md)
  - [browser-ring-execution](owl/behaviors/browser-ring-execution.md)
  - [cross-hardware-verification](owl/behaviors/cross-hardware-verification.md)
- **Constraints:** [owl/constraints.md](owl/constraints.md)

## License

[MIT](./LICENSE) © 2026 James Couch
