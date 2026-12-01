# Akita GPU prover

[DESIGN.md](DESIGN.md) specifies the Qwen3 proof and the Akita PCS boundary.
The previous prototype is available at `akita-gpu-before-segment-rewrite`.
Its source was deleted in `80270ddad` before the current implementation.

For one selected query row, the attention proof records the weighted value,
score, RoPE, Q/K normalization, joint QKV projection and attention input
normalization in one Metal command buffer. Each consumer reads the point
derived by its producer on the GPU. The CPU verifier derives the same points
independently from the emitted messages.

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
witness in the polynomial ring. It prepares the relation quotients and
assembles and commits the next witness using the same layout routine as the
root. Tests compare both layouts with Akita and replay through the first
recursive Stage 2. In the second recursion Metal consumes the point and
scalar from Stage 2, commits the folded evaluation rows, derives the sparse
challenges and constructs the next signed witness. It commits this witness
and proves its digit range and evaluation relation. The independent verifier
checks both and derives one evaluation of the new witness. The third fold
uses that point on Metal, applies the scheduled response bound, and commits
the next witness as two uncompressed ring elements. Tests independently
derive its folded response and recompute both commitment elements. Metal proves the remaining digit ranges and evaluation relations and emits the
terminal opening. The independent CPU verifier replays all six folds and checks
the terminal commitment against the final evaluation. The independent verifier derives its
public matrix from the setup seed.

`Qwen3::trace_and_commit` loads the GPU proof pipeline with the public Q14
weights and the supplied tokens and output positions. The Metal reverse pass
follows the greedy output claim through all 28 blocks to the public input
embeddings. At the MLP fork, the down projection supplies a residual claim.
The post-attention RMSNorm combines it with the weighted input and squared
norm in one Sumcheck. Its single evaluation of the post-attention residual
feeds the attention output projection. This fork adds no PCS commitment.
At each selected position in the final block the greedy digit groups also
authenticate the post-attention RMSNorm quotient and signed remainder at the
MLP's channel point. The verifier derives the divisor from the row's proven
sum of squares. The digit inequalities enforce nearest rounding, including
the sign-dependent tie at an even divisor.

`Qwen3::prove` writes the model proof and its Akita openings to the supplied
writer. It returns the greedy token IDs and elapsed times for model execution
and commitments, greedy openings, and lookup openings. Metal reports GPU
time separately for forward witness generation, lookup commitments, and
the reverse proof including the output head. The two dependent command
buffers for commitment and reduction use the same queue. The proof carries one
winning score per requested position. `VerifierKey::verify_model_bytes` takes
the public weights, checkpoint digest, input tokens, positions, selected IDs and proof
bytes, and checks the scores, model equations and openings independently.
Use the same trusted 32-byte checkpoint digest when proving and verifying. The
checkpoint benchmark computes SHA-256 over the safetensors file.
Each completed opening is written before the next is generated. Passing a
file writer bounds the prover’s memory for serialized openings to one group.
The prover checks the device’s maximum buffer length and recommended working
set before allocating. For proving, it also checks the combined size of the
main archives, residuals, scores and logits before the forward pass.

Run the checkpoint benchmark from this crate with a whitespace-delimited file
of token IDs. The default output position is the last token. Set
`QWEN3_POSITIONS` to comma-separated zero-based positions to certify more
than one selection.

```sh
QWEN3_CHECKPOINT=/path/to/model.safetensors QWEN3_TOKENS=tokens.txt \
QWEN3_PROOF_FILE=qwen.proof cargo test --test product checkpoint_proof -- --ignored --exact --nocapture
```

To verify the saved file in a fresh process, use the same checkpoint, tokens
and positions, set `QWEN3_VERIFY_FILE=qwen.proof` and supply the claimed IDs in
`QWEN3_EXPECTED_IDS` (comma-separated). This invocation uses CPU verification
only and also checks rejection of a truncated file, trailing bytes and a
modified winning score.

At the embedding boundary, the verifier uses public input rows and the first
layer’s public RMSNorm weights to check the divisor, inverse, signed rounding
remainder and both square-root bounds. No witness commitment is needed there.

For the other residual and head RMSNorms, the trace records one 64-bit sum of
squares per row wherever the division proof mixes rows. The GPU hashes the
rows before deriving any model challenge. The verifier reconstructs the
integer divisor, its reciprocal and both square-root bounds and checks their
evaluations along with the squared norm. The existing square Sumcheck ties
the row sums to the activation. The tables are shared across selected
positions and disclose 710 sums per token through the last selected position.
For both 1,024-channel residual normalizations the verifier checks the
quotient and remainder digits at the channel point supplied by the next
projection and combines rows with their respective divisors. At each selected
output position, the final layer's 16 query heads bind the quotient and signed
remainder for the Q projection, RMSNorm and RoPE in the greedy commitments.
Each check uses the channel point from the operation that consumes its output.
For each inner head RMSNorm the prover supplies eight head evaluations at
one channel point. The verifier binds them to the same Akita commitment and
uses each head’s own divisor to check its quotient and remainder.

The inner 27 attention blocks also bind one exponential sum, one causal key
index and one signed QK dot product per head and row before challenges. The
verifier reconstructs the two Q14 rounding steps at that key. The existing QK
Sumcheck batches the selected dot with the sum over causal scores, and its
key reduction includes the sparse contribution from the selected indices.
This proves the score is attained conditional on the Q and K input claims.
The exponential lookup proves the gap from each causal score to this maximum
lies inside the selected table interval. The verifier checks each exponential
sum's bounds and uses the same sums for the division and weighted-value
reductions.

For each causal query/key pair in all 28 blocks, the QK reduction checks both
Q14 divisions. If the rounded score is b and the second remainder is r2, the
first quotient must equal (16384 b + r2) / 1448. Its signed interval witnesses
force this field value to be an integer. Both remainders are bounded according
to the sign of their own quotient, including ties away from zero.
Metal supplies the digit witnesses through the existing Softmax range groups
for inner layers and the greedy groups for the final layer. The first
quotient can exceed the signed 32-bit range even when b fits in 28 bits.

The gate reduction uses the public SiLU table. In each inner block Metal
reduces the four address digits to evaluations at the same row and digit
point in four quadratic Sumcheck rounds. The verifier checks the transcript
and derives the same point. The forward pass packs the actual gate indices and
commits their four nibbles in columns indexed by token and digit. The root
payloads enter the transcript before any model challenge. The Metal prover
evaluates each group's columns at the model query. Sixteen cubic Sumcheck
rounds bind these evaluations to one active address per live channel, all-zero
padding and a two-bit most significant digit. The verifier checks the final
column evaluations with one Akita opening per group and combines the original
evaluations using the token weights. Each group holds 47 columns of 4,096 channels, including
channel padding. The final group can span the end of a requested prefix.

For every inner SiLU the file also proves that the gate falls inside the
selected table interval. Four unsigned 28-bit distances encode the regular
interval and its two saturation tails. During trace generation Metal marks
the hexadecimal digits used anywhere in each layer. The host reads 27 masks
once to size the commitment groups. The masks and roots enter the model
transcript before its challenges. The verifier treats omitted digits as zero
and reconstructs all four distances at the gate evaluation point using the
opened digit columns. Thus an incorrect mask cannot excuse a negative distance.

For the 27 inner attention blocks the same opening protocol checks the four
hexadecimal digits of each exponential table index and the unsigned distances
to the interval endpoints. The model Sumcheck folds the 16 heads directly from
integer score gaps before allocating a field array over query/key pairs. The
prover retains the rotated queries, keys and row maxima and rebuilds each
layer's gaps on Metal. Multiple output positions share these commitments.
Each output uses its own causal prefix, even when its last tile also contains
rows belonging to a later output.

The inner 27 blocks also check the rounded Attention output projection and
MLP down projection against the two sides of each residual addition. Their
quotient is the outgoing residual minus the skip input at the existing
Sumcheck point. The opening authenticates its integer range and signed rounding
remainder with divisor 16,384. The same check covers the Q, K and V projections, both rotary embeddings,
the two MLP input projections and the gated product in each inner layer.
The prover records the integer results and signed remainders on Metal. Wider
outputs are split into 1,024-channel sections and reconstructed at the
consumer’s evaluation point. The fourth section of the 3,072-channel MLP is
zero padding. K uses the time, head and channel point from key RMSNorm.
For V the time and grouped head come from the attention weighted sum and the
seven within-head coordinates come from the output projection.

The weighted-value divisions use the exponential sum of the corresponding
row and head. Their signed remainder bounds use three 16-bit limbs. The
last layer shares four groups of commitments across its query heads for K
projection, V projection, key RMSNorm and key RoPE. All 16 query heads use the same channel point for
V. A single batch authenticates the eight KV-head evaluations per token,
and each query head uses its own time weights. K, key RMSNorm and key RoPE
retain their per-head queries. See
[BENCHMARKS.md](BENCHMARKS.md) for the coverage of each measured build.
