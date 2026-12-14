---
id: I0127
from: [I0001, I0079, I0084, I0089, I0090, I0094, I0098, I0123, I0124, I0125, I0126]
keywords: [Qwen3-0.6B, fixed-length prefix, greedy decoding, vocabulary tiling, KV cache, FlashProve, long response]
---

# What changes when verifying 1,001 predictions among 1,024 positions?

The [public FlashProve exact-match example](https://github.com/anthropics/FlashProve/blob/main/examples/full-size/README.md) checks 1,000 tokens within the sequence and 1 following token after the first 24 tokens. It uses generated weights shaped like Maverick. [Real-model throughput](https://github.com/anthropics/FlashProve/blob/main/guide/performance.md) uses different conditions. Even the full-response setting includes padding with 524 prompt tokens and 31 to 500 outputs and uses different acceptance rules.

The long experiment in [I0124](I0124-prefill.md) computes 1,024 positions and includes 8 predictions. Extend this to 1,001 predictions, comparing all 151,936 Qwen3-0.6B vocabulary entries each time. Distinguish matching processed positions and prediction count from a performance comparison also matching model, arithmetic, hardware, batch size and hiding.

## Scope of the claim

Public inputs are a token ID sequence and length. Causal input rows run from 0 through 1,023, prediction rows from 23 through 1,023 and target IDs from 24 through 1,024. The final token is a label. Check a fixed-length prefix and require no termination within the prediction sequence. The claim does not require termination at the end. Use separate plans, domains and fingerprints to distinguish the existing claim checking through the first termination.

## Vocabulary checks

Let a be the raw integer inner product of winner w, z=⌊(a+512)/1024⌋ its rounded value and y the raw inner product of candidate i. With ties favoring the smallest ID, winning requires

    1024 z + 511 − 1024 [i < w] − y ≥ 0

Represent every difference with 9 digits of 3 bits. Give even the winner’s own difference an independent coefficient and bind the claimed inner product in the same proof. Can we add 1,001 predictions without changing the number of weight openings? How do table layout, partial evaluation volume and prerequisite trace volume change?

Process the vocabulary only for the suffix of the 1,024 rows requiring predictions. Holding full vocabulary products and differences simultaneously would take 1,216,703,488 B for just one 1,001×151,936 array of 64-bit values. Process one vocabulary tile at a time without adding fictitious candidates in final tile padding. Check winner and smallest-ID selection, full vocabulary comparisons and digit order against original batched computation.

## Sequence actually proved

We used a 28-layer Qwen3-0.6B model converted to the existing Q10 format. The chat-formatted input was “Write a long original mystery novel set in a coastal village.” with no additional whitespace padding. The 1,001 outputs contained 117 distinct IDs and ended with 3685. This sample was not intended to evaluate long-form content or accuracy.

The [causality, winner binding and tile boundary analysis](../Akita/LongReply.lean) assumes 28 layers of causal operations, a fixed first 24 tokens and an identical selection function. Satisfaction of the 1,001 equalities is equivalent to sequential generation matching all 1,025 IDs. F0500 gives an example where this equivalence alone cannot establish termination. F0502 assumes binding of the winner’s inner product. Exclude the 640 padding entries in the final tile from comparison.

See the [execution log](../../bench/akita-opening-chain/results/qwen3-fold/prefix-trace.log) and [public inputs, plan, proof and reference hashes](../../bench/akita-opening-chain/results/qwen3-fold/prefix.tar.xz). An independent sequential MLX generator used a KV cache and fed rounded full vocabulary scores at each step to SHA-256 in 149 tiles ordered by ID. We compared the corresponding 149 hashes from a single causal trace generated via a separate path. This covered 152,087,936 scores. Actual comparison of all candidates in the sequence gave a maximum difference of 67,223,533, exceeding 26 bits. In the log cached denotes the additional sequential Python integer control and mlx the sequential MLX control.

## Changes in cost

See the [registered dimensions](../../bench/akita-opening-chain/results/qwen3-fold/prefix-plan.csv). Every table has 2²⁴ cells. Reduce the endpoints of 36 weight polynomials to one point and those of 270 D and H polynomials combined to another. Open both groups once in Akita. Extra vocabulary processing changes the D count. The H count across 28 layers and number of weight Folds stay fixed. Padding depends on planned capacity.

|Item|P=1,017, R=8|P=24, R=1,001|
|---|---:|---:|
|Predicted vocabulary scores|1,215,488|152,087,936|
|D tables|84|156|
|H tables|114|114|
|3-bit witness B|1,245,708,288|1,698,693,120|
|Extension-field elements in partial evaluations|87,552|105,984|
|Commitment, reduction and opening B|197,401|198,576|
|Public intermediates B|356,882,372|356,594,416|
|Total proof data per request B|357,079,773|356,792,992|

The long response used 4,457,370,624 active cells and 72,477,696 padding cells. Flat 32-bit indices collide beyond the 256th table. Separating table and within-table coordinates accommodates this scale, including packed byte indices. See F0504–F0509 for conditions ensuring that bounds on signed response accumulation including top digits and nonnegativity checks on padding fit.

The proof comprises a 256 B commitment, 123,104 B reduction and 75,216 B opening. These alone are insufficient for verification. Beyond public intermediates, the verifier uses 4,108 B of input and output, 398,338 B of registered model constants, a 15,204 B plan and a 256 B weight commitment. The archive includes only the fingerprint for public intermediates. Distinguish reconstructing large files during reproduction from actual verifier data requirements.

We checked GPU reduction, partial evaluations and Fold responses for both groups against the original computation. In a separate directory containing only those 8 files and neither weights nor digit witnesses, we verified with both Metal and GPU-independent executables. They rejected two types of column swap and two types of point mismatch. We also [test](../../bench/akita-opening-chain/research/qwen-fold/test-prefix.py) changes to claim type, boundaries, early termination, initial, middle and final IDs, winner values, reduction, opening and more. Finite comparisons cannot prove soundness of the entire implementation.

See [timing and memory under identical conditions](I0126-square-charts.md). Separately measuring long-response preprocessing gave 37.34 seconds for trace generation and a peak of 2,940,693,120 B. This single measurement included checking MLX reference hashes and writing files. To include this cost we investigate [direct trace generation](I0129-trace.md).

## Additional comparison with sequential execution

Starting from the first 24 tokens without supplying response IDs as inputs, we ran to the end using an integer KV cache and recovered all 1,001 predictions. For each of 28 layers we checked SHA-256 hashes of prerounding matrix products and hidden states against batched processing. For each vocabulary tile we also checked SHA-256 hashes of signed 64-bit inner products before rounding. The separate MLX comparison used rounded 32-bit values. All matched, and the 2,055,287,536 B output matched the original input stream exactly. Every prediction had a unique maximal candidate. F0502 covers ties.

See the [Attention breakdown](../../bench/akita-opening-chain/results/qwen3-fold/prefix-attention.csv). Of 235,110,400 causal pairs only 25,436,290 had nonzero integer weights. This allows skipping 26,838,286,080 products over 128 components of V. It does not justify skipping QK comparisons. Uniform head-wide bounds sometimes reached or exceeded 2³¹, while all 458,752 queries met the 32-bit bound individually.
