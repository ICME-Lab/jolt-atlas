# Self-contained Akita Metal work

The Cargo package uses the Rust standard library. The native bridge links
the system Metal and Foundation frameworks through Apple Clang.

The current kernel computes batches of sparse K16 negacyclic ring products
for dimensions 128 and 512. It uploads the public polynomials when the
plan is created. Tests compare every coefficient of 47 products at each
dimension against an independent scalar calculation.

```sh
cargo test --manifest-path akita-gpu-prover/Cargo.toml
```

This operation is part of the inner commitment arithmetic. The full Akita
commitment and recursive opening are pending. Commit `4986deec1` preserves
the previous Qwen3 executor and first projection proof.

Before removing the external adapter, the archived implementation history
and a synthetic replay established the old backend boundary. Its K16
16-variable/47-column schedule used D128 and issued no Metal commitment,
packing, or root-fold dispatches. Its 21-variable/34-column D512
single-chunk schedule ran all three operations on Metal and performed the
remaining recursive proof on CPU. Those observations describe the old
adapter.
