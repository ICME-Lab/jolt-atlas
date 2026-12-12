# What remains after removing public replay

This review uses the [eight-layer replay](../bench/akita-opening-chain/integer-replay.md)
and FlashProve [9e2bdd8](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c).
The comparison concerns verifier inputs and work, independently of hiding.

## Reference boundary

For the [published example](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/accepted-proof),
the request and answer occupy 264 and 4 bytes. The proof is 4,145,300
bytes. The reusable key and leaf are 1,096,408 and 536,952 bytes.
These are file lengths, without a new run of the reference verifier.
The request-specific proof covers token policy and the model's ranges
against a bound weight table. See [section 10](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/10-proof-file.md#L13).
The experimental verifier should eventually run from fixed public materials,
a request, its answer and a proof. It should need neither full weight access
per request nor an inference engine. Count all proof messages, any auxiliary
request-specific data, verifier time and peak memory separately from setup.

## Dependency audit

| Current operation | What the verifier still knows or computes | Required replacement |
|---|---|---|
| [Replay](../bench/akita-opening-chain/research/integer-replay.py#L78) | Reads 2,655,232 raw products and runs the remaining integer model | Prove constraints on committed cells and bind the acceptance decision |
| [Fiat-Shamir](../bench/akita-opening-chain/src/bin/flashprove-ga/replay.rs#L209) | Hashes local products, operands, keys, tables and counts | Derive challenges from public statements, commitments and preceding messages in protocol order |
| [Application lookup](../bench/akita-opening-chain/src/bin/flashprove-ga/replay.rs#L143) | Scans 9,613,568 active keys and the tables, after Python already checked membership | Reduce products, bitness, count and the join to the actual segment equations |
| [Opening](../bench/akita-opening-chain/src/bin/flashprove-ga/replay.rs#L273) | Evaluates the full packed array and removes the known count contribution | Authenticate the required linear forms, including the counts, from commitments |
| [Inner products](../bench/akita-opening-chain/src/bin/flashprove-ga/replay.rs#L28) | Reconstructs both projected vectors from all activations and weights | Reduce terminal factors to claims on the original committed inputs and the model table |

The 21,241,856-byte public product array alone is 5.12 times the reference
proof's length. This ratio compares different obligations and encodings.
The 69,302-byte PCS proof authenticates a value already computable by the
replay verifier. Removing that proof leaves the direct public product test
available. The present script tests Akita integration and arithmetic.
It does not measure the cost of replacing FlashProve's full commitment
protocol. Local scratch records are never an acceptable prover interface.

## What survives mathematically

For aligned product blocks, splitting the global output point into row and
column weights factors the output evaluation. The inner dimension can then
be reduced in ten rounds for the fixture. At the final challenge z the
verifier needs a sum of products of the form

    sum_j <b_j, X_j eq(z)> <c_j, W_j eq(z)>.

Shorter inner dimensions use the corresponding zero-padded evaluation.
The output opening supplies neither factor. In particular, an expert's
selected row set and dimensions depend on routing. If that routing leaves
the public replay, the selector and its indexing must be constrained.
A single output opening currently says nothing about the number of
openings required for these factors. The common-point identity remains
useful where the actual segment weights admit it.

## Provisional integration boundary

The [G protocol](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L55)
commits the matrices first, then U3 after the application reductions, then
ZZ and BZ after the ternary challenge. The [lookup join](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L713)
combines the key equation and token reduction into the batched inner
products. For QK, rotation enters that relation with the quotient and
remainder constraints. There is no need to introduce a public raw QK
tensor and later compress it. The [weight claims](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-5-weights-in-the-table.md)
must end at a table fixed before the request. Preserve qa across G and A
and xbO across groups and the head.

A useful next experiment would close one such dependency chain from
lookup key through both terminal factors to Akita, with an independent
verifier given only the substatement's public data and commitments.
Explicitly list remaining external claims. A substatement can establish
this interface without establishing full inference. Compare B and C on
identical obligations only. Recheck field-dependent bounds and sampling
before assigning security levels to Ext2.
