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
and commitment digest, derives the native batch and sparse challenges, and
computes the eight chunk-local balanced responses and packing quotient on
Metal. Each attempt derives the challenges and folds the witness in one
submission. Digit overflow advances the response nonce within the 12-bit
range. Tests replay the emitted prefix with Akita's verifier transcript and
compare the fold output against the independently decoded sparse challenges.
Construction of the canonical descriptor and commitment digest, the remaining
relation quotients, and the recursive proof still need implementation.

The complete Qwen3 relations, authentication of output selection, and
recursive Akita opening remain outstanding. The performance record for the
current code is at the end of [BENCHMARKS.md](BENCHMARKS.md).
