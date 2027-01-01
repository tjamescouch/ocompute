# Memory Management

Keeping ocompute's own work from taking the memory that the rest of the machine needs.

## Flow
1. The caller's process has a limit on what running programs may add to it: half of the machine's memory, or `OCOMPUTE_MEMORY`. Local workers divide that limit among them. A twelfth of the machine's memory, and at least 1 GiB, is always left to everything else.
2. Before a program allocates, its [backend](../components/backends.md) adds up the buffers it will hold and refuses it with `MemoryShort` if they do not fit. Programs already running in the same process count, and are waited for.
3. While a program runs, its footprint and the machine's free memory are read ten times a second. It is stopped when it is over the limit or the machine is short, or would be within half a second at the rate it is growing.
4. The program stops between kernels. Compiled CPU code is told to stop from outside.
5. A stopped or refused stage is not tried again on another target of the same machine, only on one elsewhere.
6. Metal runs its waiting kernels once they would write 4 GiB, or an eighth of the limit, and computes everything still held. MLX's own limits are lowered for each program and then put back.
7. `python3 -m ocompute.guard` watches any command and all the processes it starts, in the same way, and stops those alone.

## Failure Modes
- **Something else fills the machine:** Work that holds less than 256 MiB goes on, since stopping it would not help.
- **No reading of free memory:** Only the limit applies.
- **A guarded command starts a process that leaves the family within half a second:** It is not watched.

## Invariants
- No process that ocompute, or the guard, did not start is ever stopped.
- Sizes are footprints, which include GPU buffers on a Mac. Resident size does not.
- A program that is stopped gives an error, never a partial answer.

## Limits
- One kernel is never interrupted, and nor is a batch of kernels already given to the GPU.
- macOS keeps some large freed blocks for reuse and goes on counting them, so CPU work near its limit can be stopped a little early. Starting Python with `MallocLargeCache=0` avoids that.
- CUDA counts the card's memory before a program starts, not while it runs. Every buffer is taken before the first kernel, so a program does not grow on the card after that.
- Private copies of large arguments, and a card's large answers, are in blocks that are used again. Up to 256 MiB of them wait unused. With a card they are page-locked: 1 GiB at most, or an eighth of the machine's memory, counting those that the caller's own answers still hold.
- A browser tab is bound by its own quota of bytes, not by this.
