# Akita GPU prover

A segment proves several sums of weighted products of up to three multilinear
columns over the Akita field. It commits the columns as one Akita group,
then derives a mixing coefficient for each additional relation from the
statement and commitment. One Metal Sumcheck reduces the relations to one
point and one Akita batch opening authenticates the terminal evaluations.
The CPU verifier reconstructs the mix, transcript, and opening claim.

`Prover::prove_one_hot` accepts K16 selectors as contiguous columns of bytes.
Values 0 through 15 select an address. Value 16 denotes an empty row.
The first four rounds work directly on the selected addresses and share a
16-element table of bound weights. The row rounds materialize one field value
per selector, combine the pending fold with the next coefficient reduction,
and finish in one threadgroup when the table fits.

Use a validated K16 schedule for the segment's arity and width. Attach
`jolt_akita::MetalTraceCompute` through
`AkitaProverSetup::with_trace_compute_kernel` for supported Akita commitment
and opening arithmetic. Akita owns schedule admission and the recursive
protocol. The dense `Prover::prove` entry point exercises the same Sumcheck
driver with field columns.

```sh
cargo test --manifest-path akita-gpu-prover/Cargo.toml --test segment
```

The tests require Apple Silicon with Metal support. The Qwen3 relation graph
and lookup forest are pending. Commit `17df19dd0` preserves the previous
implementation. DESIGN.md, BENCHMARKS.md, and the measurement CSVs document
that historical implementation and its precursors.
