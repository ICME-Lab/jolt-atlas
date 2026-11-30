# Akita GPU prover

[DESIGN.md](DESIGN.md) specifies the Qwen3 proof and the Akita PCS boundary.
The previous prototype is available at `akita-gpu-before-segment-rewrite`.
Its source was deleted in `80270ddad` before the current implementation.

The crate implements a Metal Sumcheck for a batch of products sharing one
token-axis equality point. It uses the Akita base field and a separate
SHAKE256 transcript for the model-side reduction. A single command buffer
uploads the operands, combines the products into each round message, folds
the operands in place, and returns the messages and terminal evaluations.
An independent SHAKE256 and integer-arithmetic reference checks the output.

The caller supplies the public statement digest and segment claim. The
terminal evaluations still need authentication. The Qwen3 model relations,
Akita commitment and opening, and the independent full verifier are
outstanding. The performance record for the current code is at the end of
[BENCHMARKS.md](BENCHMARKS.md).
