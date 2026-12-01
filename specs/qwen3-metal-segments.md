# Qwen3 Metal segments with Akita

## Statement

Bind the public fixed-point checkpoint, token sequence, prediction positions
and greedy token IDs. Use Q14 weights and activations, integer RMS division,
public rotary coefficients and integer SiLU and exponential tables. Ties in
Q14 division round away from zero, and equal final scores select the lower
token ID. Model shapes, integer bounds and table definitions are verifier
inputs. The proof is clear.

## Segment execution

Each segment owns its trace and takes the previous boundary residual on
Metal. A feature is a contiguous run over tokens. Projections tile tokens,
input features and output features. The arithmetic kernel is the owner of
the quotient and rounding remainder, so that the proof does not have to
reconstruct the wide dot product from a serialized trace. Attention limits
its sums to the causal prefix and shares keys and values across query heads.
The output head keeps the best candidate in each vocabulary tile.

Within a proof segment, collect the remainders and table addresses as
bounded integer columns before expanding any working field values. Use
shared token-axis contractions to reduce the projection and elementwise
equations. Prove the lookup and tight range constraints together using
their table and multiplicity identities. A loose bound on a combined
linear form does not prove the sign conditions of an individual rounding
site. Those sites must retain their exact inequalities.

The reduction receives a residual evaluation from the adjacent segment
and returns evaluations on this segment's input residual. Each commitment
is bound before deriving the coefficients that query it. Authenticate all
the claims of a physical Akita group through one evaluation reduction and
one opening. Plan group shapes from the verifier's catalog and the logical
witness layout, including compact tiles and implicit padding. Size physical
groups using both commit and opening costs. Include the costs of public
point and layout conversion at the PCS boundary.

## Public first query projection

The first Q projection has a public input derived from the token embeddings
and first RMS weight. Commit the quotient and remainder together, bind the
commitment, then sample a point with feature and token coordinates. Metal
evaluates both trace columns at that point. The verifier contracts the
public weight matrix over feature coordinates and the normalized embeddings
over token coordinates. Their inner product equals the evaluation of the
raw projection. A single Akita batch authenticates both column evaluations
used in the rescaling identity. The tight integer rounding constraints
need their own range and tie proof.

## Implementation and acceptance

The Metal model uses an explicit layer boundary as the unit of transfer.
The prover proof graph must use the same integer trace format. Completion
requires an independently verified proof of a real checkpoint and the
requested outputs, including the table, rounding and residual identities.
Compare end-to-end proof generation and writing against BitZ for the same
checkpoint, token sequence and public statement. Record scope and GPU
time separately for trace, model reductions and PCS. Keep Rust and Metal
production sources together under 6,500 lines.
