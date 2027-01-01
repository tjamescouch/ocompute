# ocompute

**Write a numeric function once, run it on whatever hardware you have, and get told how far to trust the answer.**

![The same Game of Life board computed on a CPU, on Metal and in a browser ring, each marked AGREE, beside a deliberately broken target marked DISAGREE with its wrong patch in red](docs/life.png)

*A real run of [examples/life.py](examples/life.py) on an M3 Ultra, 30 December 2026. The browser panel is headless Chrome
on the same machine. The small patch in the last panel was flipped on purpose, and the check caught it.*

```python
import numpy as np
import ocompute as oc

@oc.omnijit
def f(a, b):
    return (a @ b + a).sum(0)

F = oc.gf(2147483647)
r = np.random.default_rng(0)
a, b = (oc.array(r.integers(0, 2147483647, (512, 512)), F) for _ in "ab")

w = f.on("metal")(a, b).verify()        # run it on Metal, then ask an independent referee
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
| `pipeline(metal, cpu)` | split the graph stages across them |
| `shard(metal, cpu)` | split a batch or map-reduce axis across them in parallel |
| `cluster`, `cluster(metal, lan-studio)` | cut that axis into tiles that machines pull at their own pace; survives slow and lost ones |
| `browser-ring(peers=4)` | browser tabs over WebRTC |
| `mycloud(budget=2)` | a rented machine you registered; refused without a budget |

## What is checked

Each target is compared with a plain numpy interpreter that shares no code with the kernel emitter, on
random programs over 14 carriers: `f16 f32 f64 i32 i64 u32 u64 u1`, four `GF(p)` and two fixed-point formats.

| Target | How it was checked | Status |
|---|---|---|
| CPU (C, 64-way SWAR for bits) | random programs | works |
| Metal (through MLX) | random programs on an M3 Ultra | works |
| FPGA overlay, simulated | random programs in Icarus Verilog; for small ones yosys also **proves, for every input, that scheduling changed nothing** (the overlay program against the gates it was made from) | works in simulation; the step from your program to gates, and the overlay circuit itself, are tested, not proved |
| FPGA board | the full design driven through its serial pins in simulation | **never run on a board** |
| Browser ring | random programs in headless Chrome, 3 peers, WebGPU and JavaScript; a tab killed mid-job | works on one machine |
| CUDA | the emitted CUDA C run on a CPU through a stand-in for CuPy | **never run on an NVIDIA GPU** |
| LAN node | the worker over a local pipe; the SSH command and address rules | **never run against another machine** |
| Cluster | worker processes on one machine: one killed mid-job, one hung, one failing, one that forgets its inputs | works on one machine; **never run across a network** |
| Cloud | budgets, refusals, and teardown when idle, on exit, on a crash and on `kill -9`, with a local worker | **never run against a paid machine** |
| `.sel` through [sel2metal](https://github.com/tjamescouch/sel2metal) | random real-valued programs on its CPU and df64 Metal targets | works |

The checks are themselves checked. The tests plant faults (a wrong modulus in the emitter, a flipped bit in
an FPGA configuration, a backend that is right only at zero, a Tier-2 build off by one) and fail unless each
is caught.

Kernel times on an M3 Ultra, second run, including copies to and from the GPU:

| | CPU | Metal |
|---|---|---|
| matrix product over GF(2³¹−1), 512² | 15 ms | 1.5 ms |
| min-plus product, 512², `f32` | 12 ms | 0.7 ms |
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
with probability at most `(d/p)^K`. That step is skipped when either side is a rented machine, since it means more paid runs.

Exact carriers must match to the last bit. Each real is held to a bound on what rounding could do to it, worked out from the program
and your inputs; an error past that bound is a fault however small it is. The bound is a worst case, so it is loose for long sums and
ill-conditioned programs, and an error within it can still pass as `AGREE`. Passing `tol=` replaces the bound with your own. Where
rounding alone could tip a result either way (a comparison at a tie, say) the check says `UNDECIDED` and the answer stays
`UNVERIFIED`. A target that the interpreter proves wrong is not used for that program again in the same process. If several
targets shared the work, each is run again alone, on its part, to find which was wrong. A fault that does not show again cannot be pinned on
one of them, so all stay in use and later answers carry a note saying so.

**Numbers.** The same rules hold on every target, and they are numpy's where numpy has one.

- `==` and `!=` are traced like `<`. Python `if` on a traced value is an error; use `oc.where`.
- numpy's `int64` is `i64`, a full 64 bits. Metal, CPU, CUDA and the FPGA have it; browsers do not. It does not mix with `i32` unless you cast.
- A comparison with NaN is false, except `!=`. `min` and `max` give NaN if any operand is NaN, and `argmin` and `argmax` give the first one.
- A real cast to an integer carrier truncates toward zero, then saturates to the nearest value that fits, and NaN goes to 0. A real cast to fixed point floors the scaled value, then saturates the same way. Integer casts wrap.
- WebGPU lets a browser assume that NaN and infinity never happen. Tests, `min`, `max` and casts here look at the bits instead, but arithmetic is up to the browser.

**Heat.** Each host reports calm, warm or hot, without admin rights: macOS thermal pressure, Linux sensors and throttle counters, `nvidia-smi`. A warm
host rests between cluster tiles for as long as it worked. A hot one gets no new work until it is calm, and long loops pause between kernels. If every host stays hot for
`heat_wait` seconds (600) the job fails instead of running anyway. A single kernel is never interrupted, and a host with no readings is not managed.
Tested with faked readings only.

**Memory.** A program that will not fit is refused before it allocates. While one runs, its memory is checked ten times a second, GPU buffers
included, and it is stopped with a `MemoryShort` error if it passes its limit or leaves the machine too little. The limit is half of the machine's
memory; set `OCOMPUTE_MEMORY=16G` (or `25%`) to change it. A single kernel is never interrupted. Only ocompute's own work is stopped. To put the
same guard around any script, whatever it uses:

```bash
python3 -m ocompute.guard --limit 32G -- python3 script.py
```

**Jobs.** `python3 -m ocompute.mcp` lets an MCP client such as Claude submit jobs: a graph, or an expression like `(a @ b + a).sum(0)` that is parsed
and never evaluated as Python. `ocompute.jobs.handle` is the same queue for an HTTP server to mount at `/jobs`, behind a bearer key. Jobs live in memory, so a restart loses them.

**Compute Streak.** Worker nodes on Compute Share earn a daily streak when they finish at least one leased, verified shard. The calendar day is `America/Edmonton` unless `OCOMPUTE_STREAK_TZ` says otherwise. Unverified or lease-less results never count. Each streak day adds `0.05` to the payout multiplier, capped at `2.0` after 20 days. A missed day halves the streak (floor), once per missed day. After verification, a jackpot roll (`HMAC-SHA256` of `job_id:shard_id` with a server secret, default 1/200) pays 50× base credits. If every registered online node finishes a verified job the same day, that day's payouts get a further `1.5×` fleet combo; combo stacks multiplicatively with the streak multiplier. One designated boss job per ISO week, if fully verified by Sunday end-of-day, splits a bonus pool by verified contribution and records a badge. Bonus math is integer micro-credits. Buyer escrow still pays the base payout; streak, jackpot, combo, and boss extras are platform-issued credits. `GET /v1/streak` and `python -m ocompute.streak status` show per-device streak, multiplier, last active day, jackpots, combo, and boss state. Set `OCOMPUTE_STREAK_PATH` to persist the ledger.

**Browser ring.** `print(oc.browser_ring())`, then open that address in a few tabs. The local server only
introduces the tabs and feeds the first one; tensors between stages go from tab to tab. Pass
`host="0.0.0.0"` for other machines. Browsers offer WebGPU only on localhost or https, so give
`cert` and `key` too, or those tabs compute in JavaScript. A device that cannot look up this machine's name can use
its IP address instead. A browser without WebRTC, such as a PS5's, takes whole jobs when no better tab is open.

**The address never moves.** It is always port 7117 with this machine's own room key, kept in `~/.config/ocompute/room`,
so it can be bookmarked. If the port is taken, starting fails with an error instead of picking another. No page is
cached, and tabs left open reload themselves when ocompute restarts. Anyone with the address can join the
ring and read the dashboard; delete the file to change the key.

**Dashboard.** `print(oc.dashboard())` gives its address: what is running, recent runs and where each stage went,
which back ends are ready and why the others are not, the tabs in the ring, and this machine's load, memory and heat
where it reports them. It shows the Python process that started it, and shows timings and errors but no data.

![The dashboard, with recent runs, back ends, browser tabs and this machine](docs/dashboard.png)

**Cluster.** `cluster(...)` is for machines that differ in speed or may vanish. Try it with worker processes on one machine:

```python
for b in oc.local_workers(4): oc.runtime().register(b)
w = f.on("cluster")(a, b)                # every healthy target; or name them, as in cluster(metal, local-0)
```

Each machine compiles the kernel for itself and pulls work sized to the speed it shows. Inputs that every tile needs are sent to it once.
Work held by a machine that dies or stalls is done by another. A worker still silent
30 s after its job ended is stopped, and started again when next needed; until then, later calls go elsewhere. One that hangs while idle is
noticed at the next call that considers it, which can take 20 s. If the process that started the job stops, the job is lost. The program alone decides where the cuts fall, so a float sum comes out
the same to the last bit whichever machines of one kind took part. [examples/cluster.py](examples/cluster.py) kills a worker partway to show it.

A cluster on one machine is for trying things out, not for speed: the plain `cpu` target does the same work with less overhead.
[benchmarks/cluster.py](benchmarks/cluster.py) draws a Mandelbrot set each way. On an M3 Ultra that was also doing other work, 31 December 2026,
median of 9 whole calls:

| 1536² | |
|---|---|
| 1 one-core worker | 217 ms |
| 4 one-core workers | 91 ms (2.4 times as fast) |
| `cpu`, 4 threads, no cluster | 51 ms |
| `metal`, no cluster | 119 ms |

At 4096² the 4 workers were 3.4 times as fast as one, level with `cpu`. Speed across several machines has not been measured. Programs whose
parts must exchange data as they go run whole, on one machine.

**LAN.** `for n in oc.lan_nodes(): oc.runtime().register(n)` adds each machine in Command Center's registry
as `lan-<name>`, over SSH with its pinned host keys, and `cluster` then uses it. `ocompute` must be installed there, at this version.

**Rented machines.** `oc.runtime().register(oc.CloudBackend("mycloud", ["ssh", "gpu-host", "python3 -m ocompute.worker"], rate=1.5, session_budget=5))`.
The meter starts with the first run and stops at a budget or after five idle minutes. Pass `teardown=[...]`
to run your provider's stop command; without it, only the connection is closed. A small separate process runs it, so it
happens even if your script crashes or is killed. **It cannot run if the computer itself loses power, sleeps or loses its network**, so
set a spending limit with the provider too. A failed teardown is reported on stderr and not retried.

**`.sel` programs.** `oc.sel.run(source, data, via="metal-df64")` returns a Witness holding the solver's
evidence, `oc.sel.compare(source)` runs one program on every target, and `oc.sel.build_rtl(...)` hands it to
[sel2rtl](https://github.com/tjamescouch/sel2rtl).

**Video.** `python -m ocompute.video noisy.mp4 clean.mp4 --strength 6` removes noise or grain from a video file. ffmpeg decodes and
encodes, and ocompute does the arithmetic between. It is ffmpeg's own `nlmeans` sum, and the pictures differ by at most one brightness
level in 255. From a noisy 1080p file to a clean one, on an M3 Ultra whose GPU was also busy with something else:

| | frames a second | likeness to the clean original (PSNR) |
|---|---|---|
| ocompute on Metal | 35 | 44.1 dB |
| ffmpeg `nlmeans`, 4 threads | 1.6 | 42.6 dB, over fewer frames |
| ffmpeg `hqdn3d`, a much simpler filter | 37 | 32.2 dB |
| no filter: decode and encode only | 37 | 27.4 dB |

The first frame waits about 4 s for compiling. `video.apply(fn, "in.mp4", "out.mp4")`, after `from ocompute import video`, runs any function of
a frame's planes. Encoding and decoding stay with ffmpeg and the media hardware, which do them better.
[benchmarks/video.py](benchmarks/video.py) repeats the measurement.

**Derivatives.** `oc.derivative(fn)` differentiates programs made of `+ - * @`, integer powers, sums and slices. The result is exact
over `GF(p)` and the integers, rounded over floats, and rounded down at each product over fixed point. Division, `exp`, `tanh`
and the like are refused.

**FPGA.** See [boards/icesugar-pro](boards/icesugar-pro/README.md).

## Mac app

A native SwiftUI app lives in [`apps/mac`](apps/mac). It is the product window, not a browser and not a wrapper around a dashboard. Drop an ocompute job file (`.ocjob` or `.json` with a `program` and `inputs`) and the app hands it to `ocompute.jobs.Jobs`, which runs it with `via cluster`.

```sh
pip install -e .
# from a clone, or after installing the package:
python3 -m ocompute.macd          # optional: the app starts this itself
open dist/ocompute.app            # after apps/mac/scripts/bundle.sh
```

To build the unsigned app on a Mac with Xcode:

```sh
apps/mac/scripts/bundle.sh dist
open dist/ocompute.app
```

The first launch needs Python 3 with `ocompute` and numpy. The app looks for Homebrew and system `python3`, or `OCOMPUTE_PYTHON`. Sample jobs are in the Compute menu.

**What is real.** The drop target, job queue, cluster scheduler, Witness check, this Mac's CPU/Metal/CUDA probes, load and heat, and live tile counts from the running cluster board. LAN machines appear only when they are already in Command Center's registry (`~/.config/command-center/nodes.json`) and answer over SSH.

**What is not in this first version.** There is no Bonjour browser on `main`, so other Macs are not discovered by sitting on the same Wi-Fi. The iPhone, PS5, and browser ring are not started. The app does not invent placeholder devices. If only this Mac is available, the window says so and the job still runs here. GitHub Actions builds an unsigned `.app`, zips it, and wraps a `.dmg`; Gatekeeper will ask you to confirm an unsigned build.

## Test

```sh
pip install -e ".[test]" && python -m pytest
```

Tests for tools you do not have are skipped.

## Specification

Version 0.1: names may still change. See [owl/product.md](owl/product.md) for the full declarative [OWL](https://github.com/tjamescouch/owl) specification. Lines tagged `[partial: …]` or `[not-implemented: …]` say what is still missing:

- **Components:**
  - [ir](owl/components/ir.md) — Domain-polymorphic compute & algebraic intermediate representation
  - [omni-jit](owl/components/omni-jit.md) — Tiered multi-target JIT compiler (Metal, CUDA, two-tier FPGA overlay, WGSL, CPU SWAR)
  - [fabric-router](owl/components/fabric-router.md) — Capability-, thermal-, and cost-aware heterogeneous scheduler
  - [backends](owl/components/backends.md) — Uniform execution contract across LAN nodes, FPGAs, cloud burst runtimes, and WebRTC browser rings
  - [jobs](owl/components/jobs.md) — Job queue, HTTP handler and MCP server
  - [witness-monad](owl/components/witness-monad.md) — Composable monadic Witness wrapper for `sel` integration
- **Behaviors:**
  - [jit-and-dispatch](owl/behaviors/jit-and-dispatch.md)
  - [data-parallel-sharding](owl/behaviors/data-parallel-sharding.md)
  - [cluster-scheduling](owl/behaviors/cluster-scheduling.md)
  - [browser-ring-execution](owl/behaviors/browser-ring-execution.md)
  - [memory-management](owl/behaviors/memory-management.md)
  - [thermal-management](owl/behaviors/thermal-management.md)
  - [cross-hardware-verification](owl/behaviors/cross-hardware-verification.md)
- **Constraints:** [owl/constraints.md](owl/constraints.md)

## License

[MIT](./LICENSE) © 2026 James Couch
