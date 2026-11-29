# GPU Akita prover

Rust implementation is confined to `src/lib.rs`; MSL is in `src/prover.metal`.
Tests are separate. Neither model-specific proving crate is a dependency, and
no implementation source from either crate is copied or included. Jolt supplies
field arithmetic, the Metal runtime, transcript and Sumcheck protocol primitives.

## Complete target

Keep the admitted K=16 catalog and `(8, 2)` chunk geometry from Akita revision
5668262bcc0e8ddef005051fa66ad84255431294. Preserve its verifier equations,
Fiat-Shamir order, norm bounds, opening conventions and recursive witness layout.
An application model runs and proves on GPU; layer boundaries remain Sumcheck
chains. Only compact range/lookup witnesses require application commitments.
Akita recursive commitments remain required by the PCS itself.

GPU storage holds packed one-hot addresses, signed digits, field-valued reduced
suffixes, public matrices and all live recursive state. CPU owns protocol
sequencing, small public messages and proof I/O. A GPU result is not an oracle:
each exposed evaluation must close against Akita or the public statement.

The complete PCS backend must implement source openings, recursive response
construction, balanced digit decomposition, inner and outer commitments, Stage 1
range/norm, Stage 2 relation, optional Stage 3 setup accumulation and terminal
encoding. Standalone arithmetic or Sumcheck tests do not constitute a complete
Akita opening proof. No CPU proving fallback is allowed to be labelled GPU.

## Arithmetic and memory

Use the existing Akita field `2^128 - 0xffffa7f7`. Signed digits stay packed until
random folding requires field values. Equality weights remain factored. Delay
one-hot materialization through the first four rounds. Sumcheck reductions return
only degree+1 values; do not read back whole witness arrays. Two-factor relations
may use a small Gram matrix for several rounds with unchanged challenge order.
High-degree relations retain their original degree and use tiled reductions.

Negacyclic commitments use small-prime CRT NTTs. Reconstruct centered integer
convolutions before reducing to the Akita field; check the reconstruction bound.
Use transformed public keys across commitments. Digit decomposition is balanced,
checks its terminal carry, and produces the next source on GPU. Workspaces are
bounded by the current group/level rather than the whole model. Never assume a
recursive witness is smaller than its predecessor.

## Validation

Compare GPU arithmetic with independent exact CPU calculations on edge inputs.
Replay GPU Sumcheck messages with Jolt's CPU verifier and check the terminal
polynomial relation; altered claims must fail. Full completion additionally
requires an unmodified Akita verifier to accept a complete GPU-generated PCS
proof, followed by model-level proof/verify. Timing is separate from correctness;
no speedup is inferred from running a kernel on GPU.
