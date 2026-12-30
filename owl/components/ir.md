# IR

Hardware-neutral, domain-polymorphic intermediate representation capturing *what* mathematical or logical transformation is computed independently of target silicon.

## State
- Content-addressed directed acyclic (and structured loop/scan) compute graphs parameterized by abstract algebraic carrier types and tensor/stream shapes.
- Algebraic domain descriptors:
  - Floating-point and fixed-point real/complex fields (`f16`, `bf16`, `f32`, `f64`, fixed `Q(m,n)`) [partial: no `bf16` or complex numbers]
  - Exact prime/extension finite fields `GF(p)` and dual rings `GF(p)[e]/(e^2)` (supporting symbolic fingerprinting and algebraic differentiation) [partial: prime fields and their dual rings only, no extension fields]
  - Arbitrary semirings and quantales `(S, ⊕, ⊗)` (supporting linear DSP, tropical min-plus dynamic programming, and fuzzy max-min morphology from a single combinator)
  - Bitwise Boolean / SWAR lattices (`u1`, packed `u64` bit-planes, LFSR stochastic streams)
  - Variational / `sel` selection nodes (`argmin`, `argmax`, expectation, integral/sum reductions) [partial: `argmin`, `argmax` and reductions are IR nodes; expectations, integrals and solves run as `.sel` through sel2metal]

## Capabilities
- Trace high-level declarative expressions (Python / `@omnijit` functions or `sel` ASTs) into canonical, immutable IR graphs. [partial: Python functions only; a `.sel` program is run by sel2metal, not turned into IR]
- Perform target-independent algebraic simplifications, operator fusion, shape/precision inference, and deterministic structural hashing.
- Partition composite graphs into pipeline stages or data-parallel / associative map-reduce shards annotated with compute intensity, memory footprint, precision requirements (e.g., strict `f64` or exact `GF(p)`), and communication volume.

## Interfaces
- **exposes:** Canonical IR graph construction, algebraic rewrite passes, content-hash keys, and stage cost metadata.
- **depends on:** Pure core data structures only (zero hardware SDK dependencies).

## Invariants
- Semantic equivalence: two graphs with identical canonical hashes denote the same mathematical function for a given carrier domain.
- Exact sharding invariance: sharding any exact-carrier computation (or `min`, `max`, `argmin`, `argmax` over any carrier) across arbitrary slice boundaries produces the exact same bits as unsharded execution.
- NaN, overflow in casts, and integer wrap-around have one meaning, given in the README, on every backend. [partial: a browser may assume that NaN never arises in arithmetic]
- A graph received from elsewhere is refused unless each node has the carrier and shape its operation gives.
- No hardware placement, device pointers, or transport details exist inside IR nodes.
