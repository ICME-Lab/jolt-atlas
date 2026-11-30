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

The complete Qwen3 relations, authentication of output selection, and the
Akita commitment and opening path remain outstanding. The performance record
for the current code is at the end of [BENCHMARKS.md](BENCHMARKS.md).
