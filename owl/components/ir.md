# IR

The graph a program becomes once its data is known. It is `sel2metal`'s ranked-tensor SSA graph; ocompute defines no second one.

## State
- One graph per evaluated definition: operations, shapes, constants, named inputs and outputs, with recurrences as nested graphs.
- A 128-bit fingerprint of each graph.

## Capabilities
- Lower `.sel` source and its data to graphs. Shapes, recurrences and derivatives are resolved here.
- Fingerprint everything that affects the result except the values of named inputs: every operation and its attributes, every shape, every constant bit for bit, every input's name and shape, and nested graphs in full.
- Tensors of floating-point numbers.
- Finite fields `GF(p)`, arbitrary semirings, packed bit-planes and fixed-point carriers [not-implemented: `sel` has one number type]
- Tracing Python functions into a program [not-implemented: programs are `.sel` text]
- Splitting one graph into stages for several devices [not-implemented: a graph runs whole on one device]

## Invariants
- Two graphs with the same fingerprint compute the same function of their named inputs.
- **A data value that the compiler baked into the graph is part of the fingerprint.** `sel2metal` turns scalar data, and expressions that depend only on data, into constants when that helps, so source text and shapes alone do not identify a kernel.
- No device, pointer or transport detail is in a graph.
