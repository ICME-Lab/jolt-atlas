# Akita GPU prover

The previous implementation was removed for a complete rewrite. Its source is
preserved on `codex/akita-before-resident-rewrite-20261130` at `213e85363`.
Historical component measurements remain in BENCHMARKS.md and measurements/.
They are not measurements of the replacement implementation.

The replacement must record model execution, reverse Sumcheck and Akita PCS
work into a GPU-resident sequence. Only an explicit streaming boundary or the
final proof may wait for GPU completion. No arithmetic or PCS helper may submit
and wait independently. Akita equations and native transcript semantics remain
requirements; FlashProve supplies the execution reference, not a replacement PCS.

Rust implementation belongs in src/lib.rs, Metal in src/prover.metal, and tests
in tests/. No old implementation source is copied into the replacement.
Additional direct dependencies require the user's approval.
