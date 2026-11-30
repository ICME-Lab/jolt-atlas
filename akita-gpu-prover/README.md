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
commits it, binds the payload, draws the ring-switch challenges, and runs
both root sumchecks in one Metal submission. Stage 2 combines the lifted
relations, opening and binary constraints, and range-image claim. It keeps
their weights factored across 16-coefficient blocks and returns the next
witness evaluation and point. Both sumchecks reuse the same field scratch
buffers. Tests replay the emitted transcript, check the public initial
claim and terminal identity, and independently evaluate the packed witness
at the resulting point. The first recursive level consumes that point on
Metal, checks the carried value, and commits the packed opening partials.
It decodes the native mixed-sign sparse challenges and folds the digit
witness using a single-prime NTT. It prepares the relation quotients and
assembles and commits the next witness using the same layout routine as the
root. Tests compare both layouts with Akita and replay through the first
recursive Stage 2. The next level uses the evaluation-trace opening and
reduced ring relations. It generates the next commitment, digit-range proof
and Stage 2 successor claim. Tests replay both profiles with an independently
constructed Akita descriptor, check the initial Stage 2 claim and compare
the successor evaluation with a direct evaluation of the packed witness.
The descriptor binds the setup seed, selected catalog row, effective schedule,
grinding plan and opening layout.

Both schedules emit all five recursive proof levels and the terminal
response. The L2 folds use selective D64 challenges and batch the exact
response square sum with the final range substage. The fifth level binds
the terminal inner images before drawing its ring-switch challenges.
Metal computes the terminal ring partials, digests and folded response.
The host writes the Golomb-Rice payload.

The CPU-only `AkitaVerifier` prepares the seeded public matrices once
per catalog profile. Its `verify` method takes the public commitment,
session, evaluation point, claimed evaluations and proof bytes. It
recomputes challenges and Stage 2 relation weights, checks the range and
L2 claims, and recovers the two omitted terminal blocks before checking
their digests and the final scalar opening. It rejects truncated and
trailing proof bytes. It uses no Metal objects or prover state.

`Qwen3::load` loads the public Qwen3-0.6B BF16 safetensors checkpoint
and quantizes the weights to Q14. `Qwen3::trace` runs embeddings, all
Transformer layers, and the full-vocabulary greedy head on Metal. It
retains layer-boundary buffers on the device for the reverse proof pass.
The trace test compares every layer boundary with an independent Q14
reference. `Qwen3::reduce_qkv` uses the selected query point and the
distinct key and value token points in one Metal Sumcheck over features
and tokens. `QwenVerifier::verify_qkv` recomputes the public weight
evaluations and returns one evaluation of the normalized causal prefix.
`Qwen3::qkv_remainders` replays the signed remainders on Metal. The
remainder buffer can then feed a K16 packing dispatch and the native
Akita commitment in the same command buffer. The independent verifier
checks the digit-polynomial openings and a batched Sumcheck tying those
openings to the signed remainder claims consumed by the QKV reduction.
The same Sumcheck verifies Boolean coefficients and row sums in each
digit column, including padding and unused columns. The first four
rounds process packed addresses directly. Folding keeps one field
value per row after those rounds. The high digit carries two radix bits
and a unit increment. A support check excludes its eight invalid
addresses, so the reconstructed remainder is in the closed interval
[-8192, 8192]. The endpoint signs still need to be bound to the
rounded projection outputs.

The reverse pass at a requested output row batches the winning raw dot
product with a full-vocabulary evaluation. The CPU verifier streams
the tied public weights and checks the reduction to the normalized
hidden row. The next reduction combines the exact squared norm with
the weighted normalization relation and carries a claim for the last
layer's residual. The greedy bound across the vocabulary and the
normalization rounding still require witness constraints.

The reverse pass prepares one selected query row per layer. K and V
cover the full causal prefix. The score, attention output and MLP
buffers cover the selected row, and the post-MLP residual comes from
the forward boundary. The reductions share these resident buffers
and retain the pre-rotation query row and causal keys for RoPE.
The residual proofs follow the actual reverse dependency order.
The down projection yields the MLP product and skip claims. After the
MLP reduction, its RMSNorm combines the skip evaluation and the
normalization input relation in one Sumcheck. This gives one claim on
the post-attention row, which feeds the attention output projection
and then the preceding layer. The residual chain closes at the public
embedding. The MLP branch carries the gated product claim through a cubic Sumcheck
and batches the gate and up projections in a quadratic Sumcheck.
Both share one Metal submission and pass the sampled point on-device.
The SiLU lookup and exact rounding constraints remain outstanding. The attention branch batches the causal
weighted value relation and the QK score relation in one Metal
submission. It carries claims for Q and K after RoPE, V, the scores,
and the exponential weights. The sum of exponential weights is
checked against the claimed denominator of each head with independent
transcript challenges in the value Sumcheck. The rotary reductions use the public
sine and cosine values and carry Q and K through the per-head
normalization to their raw projections. The head normalization
Sumcheck verifies the squared norms and the weighted normalization
relation at once. The raw Q/K and V claims feed the joint projection
reduction. The attention input normalization combines the causal-prefix QKV claim
and the selected residual row in a single Sumcheck. Its input claim
can be checked against every public embedding at layer zero. The other
layers still need to consume this claim over the token axis. Softmax
and exact rounding also remain outstanding. See
[BENCHMARKS.md](BENCHMARKS.md) for measurements.
