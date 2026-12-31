# Cluster

Presents every healthy local and LAN target, however unlike, as one machine: a job names no hardware, and its answer does not depend on who did the work.

## State
- Per-member telemetry, whether it is busy, and how long a lost one is left alone, shared by every job of a runtime.
- Measured pace of each program on each member, in seconds per unit of width, without compile time.

## Capabilities
- Run a job under `via cluster` on every registered automatic target that the [fabric-router](fabric-router.md) permits; a target that is off the LAN never joins.
- Cut a job by the program alone, so the pieces and their fold order are the same whoever is present. A small or unsplittable job runs whole on one member, and so does a short exact job when one member has at least 80% of the speed.
- Pass over a member rated ten times slower at one piece than another at the whole job, and remember a program that a member cannot run.
- Let members pull pieces as they finish, and leave the last pieces to those that will finish them soonest.
- Move the piece of a lost member to another, and ask the lost one again after 30 seconds.
- Rest a warm machine and give a hot one nothing until it is calm. Targets on one host share its heat.
- Keep a real-valued job to one numeric class with `cluster(repeatable=true)`: members with the same engine, architecture and math library. [partial: a remote is a class of its own unless its probe says otherwise]
- [not-implemented: a second copy of a straggling piece on an idle member; keeping replicated inputs on a remote between pieces]

## Interfaces
- **exposes:** `via="cluster"`, with `repeatable`, `heat_wait` (seconds, 600 by default) and `verify`.
- **depends on:** [ir](ir.md) for cuts, [fabric-router](fabric-router.md) for hard rules, [backends](backends.md) for telemetry and heat, and [witness-monad](witness-monad.md) for provenance.

## Invariants
- Exact carriers give the same bits for any set of members.
- Heat limits are never overridden: when every member is hot the job waits, and fails if that lasts past `heat_wait`.
- A target named as referee runs no piece of the job it judges.
- A job ends in an answer or an error: no member is tried twice for one piece.
- One job's failure leaves the others, and the members, as they were.
