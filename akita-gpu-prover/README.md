# Akita GPU prover

[DESIGN.md](DESIGN.md) specifies the Qwen3 proof and the Akita PCS boundary.
The previous prototype is available at `akita-gpu-before-segment-rewrite`.
Its source was deleted in `80270ddad` before the current implementation.

The crate implements a Metal Sumcheck for a batch of products sharing one
token-axis equality point. It uses the Akita base field and a separate
SHAKE256 transcript for the model reduction. After operand upload, one
command buffer combines the products into round messages and folds in place.
An independent verifier replays the canonical proof bytes and hands the
terminal evaluations to a required authentication callback. Tests check them
against independent operand evaluations.

The integer output head computes greedy selection with signed wide
accumulation and lowest-ID tie breaking after rescaling. It keeps one candidate
per vocabulary tile and returns only the selected token IDs.

The Akita root commitment supports the catalog's 13-variable/2-column and
16-variable/47-column K16 profiles. It prepares the public setup once per
seed and shape, consumes packed addresses, and produces the 256-byte payload
in one GPU submission. Tests independently derive the setup using Akita and
recompute both root profiles with direct ring multiplication. The root opening
path prepares the partials and H payload. It binds the supplied descriptor
and the digest of the canonical root commitment. It derives the native batch
and sparse challenges and computes the eight chunk-local responses, packing
quotient, and relation quotients. Each attempt assembles the successor witness,
commits it, binds the payload, draws the ring-switch challenges, and proves
the basis-eight Stage 1 digit-range reduction in one Metal submission. The
packed witness feeds the first two rounds directly. Later rounds fold field
values on Metal. Digit overflow advances the response nonce within the
12-bit range. Tests check the successor layout against Akita, compare the
ring products and compression with independent products, replay the emitted
bytes with Akita's transcript, and compare the range-image evaluation with
an independent CPU evaluation of the witness. Stage 2 must still bind that
range image to the committed witness and check the lifted relations. The
recursive suffix and canonical instance descriptor remain outstanding.

The complete Qwen3 relations, authentication of output selection, and
recursive Akita opening remain outstanding. The performance record for the
current code is at the end of [BENCHMARKS.md](BENCHMARKS.md).
