# Akita fp64 CUDA sumcheck

The Stage 1 direct range leaf supports coefficient-bound bases 4 and 8. It consumes
Akita's packed digits and the equality point in physical address order. Its output
contains the nonconstant coefficients (two or four per round), all sampled
coordinates, the range-image evaluation, the final normalized claim, and the
duplex state before the enclosing protocol absorbs the range-image evaluation.

The large-input path builds class weights for pairs of octets, derives the
four-digit class weights, and serves the first three rounds without a full
extension table. The fourth round uses the octet values and recovers its linear
coefficient from the aggregated difference. The range-image table is then
written at one sixteenth of the original length. Small inputs use the packed
digits directly, without allocating histograms. Stage 1 round grinding is
omitted.

Stage 2 accepts prepared weights over Akita's `Ext2<Prime64Offset59>`. The
primary relation may use a dense weight or the product of its coefficient and
lane factors. The graph folds both factors independently. On the path without
dense opening weights, it sums coefficient moments with a shared lane weight
before applying that weight. It assembles the relation table only for the final block. Compression
adds a linear weight and a negative-binary weight on sparse support. The sorted
support is public and is grouped into parent pairs at graph construction. Only
the weights on that support are folded on the GPU.

The sumcheck starts with the claim for

```text
sum_x (gamma * eq(r1, x) + binary_weight(x)) * w(x) * (w(x) + 1)
      + w(x) * linear_weight(x)
```

The flat witness uses Akita's packed signed-digit encoding. The caller supplies its physical order, the linear-weight components, and the equality point in the same variable order. The input transcript is the word-aligned Spongefish 0.8 Keccak duplex just before the public Stage 2 claim is absorbed. Output includes the compressed records, sampled point, final claim, witness evaluation, and the transcript state before the enclosing protocol absorbs that evaluation. `success` covers challenge decoding and the final algebraic claim check.

The graph reads packed digits directly. Large rounds fuse folding with the next polynomial's partial sums. The two parts of the equality weight are kept in separate tables and the outer factor is applied after block reduction. Two reusable buffers hold the folded prefixes. The final block handles the small rounds and the device transcript. Stage 2 round grinding is omitted.

Build with `make CUDA_ARCH=sm_103`. On a CUDA machine, `build/sm_103/sumcheck-check` compares the graph's rounds at four points against a direct CPU sum, checks all challenges against a scalar duplex, and covers compact and direct range inputs, the transition to the final block, and graph replay. `make host-check` checks the field arithmetic and round identities on the host.

The CUDA API takes prepared weights and a duplex state. Akita opening integration
still needs the enclosing prover to prepare those buffers, submit the CUDA
graphs, and insert the stage outputs into the proof channel. The Stage 2
opening contribution currently accepts a prepared dense weight. Akita's
structured opening weights need a device path before these stages can be
connected without expanding that weight. Higher-basis Stage 1 product
substages and the Stage 1/2 physical norm route are also pending.

The official `2^29`-entry `fp64::Dense` catalog row has four coefficient-bound
nonterminal folds using basis 8 and compressed, quotient-lift relations. It
then has three physical-norm folds using basis 32 or 64 and reduced relations.
The implemented kernels cover the range leaf, ordinary relation, and
compression terms of the first four folds. Full proof generation requires
the opening contributions and all seven folds.

The patches target Akita revision `b2a2506e0f3b4f86321106d253c4a8521c434e99`
and Spongefish 0.8.0.

- `upstream-sumcheck-no-pow.patch` adds the opt-in Akita feature
  `cuda-sumcheck-no-pow`. For `fp64::Dense`, the prover and verifier bind the
  same grinding plan with zero targets for sumcheck rounds.
- `upstream-keccak-checkpoint.patch` adds the optional `cuda-checkpoint` feature
  to Akita's transcript crate. It exports the word-aligned public Keccak state.
  Apply `upstream-spongefish-checkpoint.patch` in a local Spongefish 0.8.0 copy
  and use Cargo's `patch.crates-io.spongefish.path` to select that copy.


The direct range kernel follows the [Akita low-basis range leaf](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/opaque/sumcheck/digit_range/direct_range_leaf/octet_prefix.rs). Its message and claim update follow [the equality-factored driver](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-sumcheck/src/proof_stream.rs#L256).
