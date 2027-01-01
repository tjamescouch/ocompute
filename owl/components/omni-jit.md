# Omni-JIT

Tiered just-in-time compiler that specializes canonical IR graphs at runtime for whichever hardware backend is selected—including an overlay JIT for FPGAs that needs no place and route. [partial: never run on a board; over its 115200 baud serial port, sending 425 configuration frames would take about 0.4 s]

## State
- Content-addressed artifact cache mapping `(ir_hash, target_arch, shape_signature, precision)` to compiled device binaries, shaders, or FPGA configuration frames.
- Background specialization queue for asynchronous tier-up compilation of hot kernels.

## Capabilities
- **GPU Shader/Kernel JIT:** Lower IR at call time into Metal Shading Language / MLX graphs (Apple Silicon), CUDA / PTX / XLA kernels (NVIDIA local & Colab GPUs), or WebGPU WGSL shaders (browser nodes). [partial: CUDA kernels have never run on an NVIDIA GPU; no JAX, PTX or XLA]
- **CPU Vector/SWAR JIT:** Lower IR into vectorized native kernels (including 64-way bitwise SWAR packing for Boolean/cellular-automata workloads).
- **Two-Tier FPGA Silicon JIT:**
  - *Tier 1 (Overlay JIT):* Compile bitwise, finite-field, or streaming dataflow IR immediately into SRAM LUT/gate/routing configuration frames for a pre-flashed FPGA overlay fabric—zero place-and-route wait at call time. [partial: runs in simulation; never run on a board]
  - *Tier 2 (Background RTL Specialization — cached):* Optionally synthesize frequently executed hot IR subgraphs into dedicated Verilog bitstreams asynchronously in the background and swap them into the artifact cache once verified. [partial: Verilog is built and swapped in under simulation; no place and route, so none on a board]
- Specialize kernels dynamically on runtime shapes, semiring operators, or finite-field moduli `p`, reusing cached binaries on subsequent calls with matching signatures.

## Interfaces
- **exposes:** `jit_compile(ir_stage, target_descriptor) -> CompiledArtifact` and asynchronous tier-up promotion hooks.
- **depends on:** [ir](ir.md) and target toolchain compilers exposed by [backends](backends.md).

## Invariants
- The cache is bounded and drops what was used least recently.
- Cache hits bypass recompilation completely in O(1) lookup by `(ir_hash, target_arch, shape_signature, precision)`.
- Tier-2 FPGA bitstream promotion never blocks Tier-1 execution and only replaces Tier-1 after bit-exact equivalence passes on test vectors.
- Compilation failures on an accelerator target surface cleanly so [fabric-router](fabric-router.md) can fall back to an alternate compatible backend without crashing user code.
