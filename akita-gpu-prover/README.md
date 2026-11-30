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

## Replacement status

Production has no external Rust crate dependencies, direct or transitive.
Metal is called through the macOS system frameworks. CPU and Metal field
arithmetic are independently written over Akita's original prime.
Akita crates are restricted to dev-dependencies for independent test references.

The new src/lib.rs records arithmetic and ring commitments in one command
sequence, with one submission/completion wait in Program::execute. No source
from the deleted implementation or FlashProve is copied. The replacement is
still incomplete: the native transcript, recursive PCS opening and full model
proof/verification are not implemented. Component correctness tests are not
whole-model performance or soundness claims.
