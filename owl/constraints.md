# Constraints

## Architecture & Separation of Concerns
- **What vs. How (`sel` alignment):** Programs declare *what* is computed; placement, target lowering, and topology (`via metal`, `via fpga`, `via colab`, `via browser-ring`, or `via auto`) remain strictly orthogonal so changing hardware never requires rewriting program logic.
- **No central bottleneck required:** Peer-to-peer browser ring topologies must operate without routing tensor payloads through a central relay server after WebRTC peer establishment.
- **Fast FPGA turnaround:** Prefer microsecond configuration of pre-synthesized FPGA overlays over full RTL place-and-route during interactive dispatch; reserve full bitstream synthesis for offline or cached compilation. [partial: the overlay needs no place and route, but over a 115200 baud serial port a configuration takes tenths of a second]

## Security & Network Boundaries
- **Explicit off-LAN consent:** Local LAN targets (discovered or managed via Command Center) execute strictly on the local network by default. Bursting to external cloud runtimes (such as Google Colab) or public WebRTC signaling must be opt-in via explicit `via` policy and budget caps. [partial: there is no public WebRTC signaling at all, so nothing to opt in to]
- **Sandboxed kernel execution:** Untrusted or peer-contributed workloads in browser rings execute exclusively inside browser WebGPU / WebAssembly sandboxes with explicit memory and step quotas.
- **Zero credential leakage:** Backend drivers and Witness records must never serialize API keys, SSH material, or environment secrets into logs, artifacts, or peer messages.

## Thermal, Memory & Cost Guardrails
- **Thermal & memory admission:** Local dispatches must respect node headroom (CPU load, GPU/MPS memory pressure, thermal throttling state, and disk free space) rather than overloading host machines. [partial: reads CPU load, memory, disk and thermal limits; not GPU memory pressure]
- **Spend & credit budgets:** Cloud/Colab and paid compute backends must enforce explicit per-run and per-session compute-unit / time budgets with automatic teardown on completion, idle timeout, or the end of the process, however it ends. [partial: nothing tears down if the host itself stops]
- **Exclusive hardware locking:** Non-shareable physical devices (such as USB/JTAG-attached FPGAs) must be protected by atomic exclusive locks so concurrent jobs never collide on serial or DMA channels.

## Dependencies & Compatibility
- Core IR, Witness monad, and router must remain lightweight with minimal required dependencies; hardware toolchains (MLX, JAX/CUDA, `openFPGALoader`/Verilator, WebGPU/WebRTC runtime) load lazily as optional backend plugins.
- All `owl/` specification filenames must remain lowercase Markdown.
