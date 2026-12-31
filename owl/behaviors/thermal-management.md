# Thermal Management

Keeping each machine from overheating under ocompute's own work, without the caller having to say so.

## Flow
1. Each machine reads its own heat about once a second, by whatever needs no admin rights: macOS thermal pressure (or the CPU speed limit of an Intel Mac), Intel throttle counters and sensor temperatures against the limits the hardware declares on Linux, and thermal slowdown and temperature margin from `nvidia-smi`. The hottest reading speaks for the whole machine, since its processors share a case.
2. A reading is a level: 0 calm, 1 warm, 2 or more hot, or unknown.
3. [backends](../components/backends.md) carry the level in telemetry, and a worker puts it in every reply.
4. A machine's governor lets it work freely when calm, makes it rest as long as it worked when warm, and gives it nothing when hot until it is calm again.
5. [fabric-router](../components/fabric-router.md) passes over a hot target. If no other target can run the stage it waits, up to `heat_wait` seconds (600 unless told otherwise).
6. A program already running looks at most twice a second and waits between kernels while its machine is hot. Compiled CPU code is told to pause from outside, and its threads sleep before their next piece of work, at most 256 turns of a loop later. The answer does not change.

## Failure Modes
- **Nothing reports heat:** The level is unknown, and the source says that heat is not managed. It is never reported as calm.
- **A hot machine's sensor goes silent:** It stays stopped for a minute, then counts as unmanaged.
- **Every eligible machine stays hot:** Refused with a retryable `RoutingError` that names each one. Nothing is run anyway.
- **A machine stays hot in the middle of a program:** The stage fails with a retryable error, after 120 seconds in a worker and 600 in the caller's own process, so that it can move.

## Invariants
- No stage starts on a machine known to be hot.
- Heat management never changes a result, only when and where it is computed.
- Reading heat never needs admin rights, never raises, and never makes a dispatch wait for a busy worker.

## Limits
- One kernel is never interrupted; a pause comes at the next one. A GPU is handed about a second of kernels at a time, so a pause there can start that much later.
- A level of warm slows the pieces of a job, not the inside of one.
