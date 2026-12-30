# Backends

| Backend | Numbers | Machine | State |
|---|---|---|---|
| `cpu` | float64 | macOS (Accelerate), Linux (OpenBLAS) | built |
| `metal-df64` | double-float, about 48 bits | Apple Silicon | built |
| `metal-f32` | float32 | Apple Silicon | built |
| `sel` | float64, by the `sel` interpreter on JAX | anywhere `selection-calculus` is installed | built, for checking only |
| `cuda-*` | float64, double-float, float32 | NVIDIA | [not-implemented: not linked, and no card to test on] |
| `webgpu-f32` | float32 | browsers, Dawn | [not-implemented: not linked] |
| `rtl` | fixed point | Verilog simulator, FPGA | [not-implemented: needs `sel2rtl` and its sidecar] |
| LAN, cloud, browser ring | | | [not-implemented: step 4 of the order of work] |

## Capabilities
- `ocompute build` compiles `sel2metal` at a pinned commit into one shared library. It downloads that commit from GitHub, or uses a checkout named by `--sel2metal`.
- `ocompute info` lists each backend and, for one that cannot run, the reason.

## Invariants
- Only `ocompute build` uses the network.
- Importing `ocompute` needs only NumPy. A missing library or a missing `sel` disables what needs it, and the error names the command that fixes it.
- Calls from several threads are safe; they run one at a time.
