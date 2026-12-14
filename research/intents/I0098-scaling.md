---
id: I0098
from: [I0038, I0077, I0083, I0089, I0090, I0091, I0094, I0096, I0097]
keywords: [Qwen3, scaling laws, causal attention, vocabulary projection, witness storage, operation counts, long context]
---

# Which costs dominate at different input lengths, response lengths and model dimensions?

Separate products for the post-generation batch trace, proof preparation and opening, verifier arithmetic and actual transmission. Distinguish comparisons of scans and operations on the model used from estimates for other lengths and shapes. Runtime depends on arithmetic type, device, cache and parallelism. Leave it undetermined without comparable measurements in the same units. Use the remaining large terms to guide the next search.

## Formulas and crossover points

See [counts in Lean](../Akita/Scaling.lean) and the [table of 51 shapes](../../bench/akita-opening-chain/results/qwen3-fold/scaling.csv). P counts input tokens including the template, and R counts response tokens including the first EOS. Inference covers T=P+R−1 rows. The R rows from the last input row through row T produce predictions. Account separately for the initial cost of generating text. Batch processing finalized IDs preserves causality for every response row.

Let L count layers, h denote residual width, V vocabulary size and b=⌈V/h⌉ the number of vocabulary tiles. Assume Q width 2h, K,V width h and MLP width 3h. Distinguish vocabulary V from the Value in attention. We do not assume every digit count or channel width transfers directly to other models.

|Operation|Counted term|Adding one input or response token|
|---|---:|---|
|Body projections|15Lh²T multiply-adds|15Lh² for either|
|Full vocabulary decision|VhR multiply-adds|Vh for response only|
|Combined causal QK and AV|2LhT(T+1) multiply-adds|4Lh(T+1) for either|
|Weight row contraction|15Lh²+Vh weights|Independent of length. Input ID partial sums are separate|
|Active D cells|54LhT+9bhR|An additional 9bh for a response token|
|Active H cells|57LhT|57Lh for either|
|Public auxiliary values|At least 2h(6L+1)T+4R bytes|A response token adds 4 bytes for the winner|

- The body factor 15 comprises 2+1+1+2 for Q,K,V,O and 3+3+3 for gate,up,down. Triangular QK and AV each take 2h·T(T+1)/2. Counts exclude products executed in masked regions, exponentials, normalization and digit generation. The verifier also recomputes QK and AV across all layers.
- Vocabulary work exceeds body work when VR>15LhT, and QK plus AV when 2(T+1)>15h. With L=28, h=1,024 and V=151,936 here, R≤T keeps vocabulary work below body work. The latter comparison ties at 7,679 rows and reverses at 7,680. Doubling width doubles that boundary. With vocabulary size 524,288 and predictions on every row, vocabulary projection exceeds the body.
- Logical storage packed at three bits is 3h(111LT+9bR)/8 bytes. It first exceeds a single compressed weight input of 598,329,536 bytes at T=501 for R=1 and T=351 for R=T. For original 16-bit weights the thresholds are 999 and 698 respectively. This compares single reads, excluding repetitions and caching.
- Digit counts for vocabulary candidate gaps scale with R. At fixed T, increasing R leaves layer digits and attention products unchanged. Extending the response by one token when T also increases is a separate case.

## Reasons to change the design

|T|R|Body multiply-adds, billions|Vocabulary, billions|QK and AV, billions|Three-bit storage for active digits MiB|Auxiliary lower bound MiB|
|---:|---:|---:|---:|---:|---:|---:|
|26|11|11.45|1.71|0.040|34.99|8.58|
|27|9|11.89|1.40|0.043|35.15|8.91|
|1,024|1|450.97|0.16|60.19|1,165.99|338.00|
|1,024|128|450.97|19.91|60.19|1,228.36|338.00|
|1,024|1,024|450.97|159.32|60.19|1,668.38|338.00|
|4,096|128|1,803.89|19.91|962.31|4,724.86|1,352.00|
|8,192|128|3,607.77|19.91|3,848.76|9,386.86|2,704.00|

Only the first two rows have actual all-layer proofs. Keeping the same schedule limits T≤27 and R≤12 and uses 42 MiB of arrays regardless of length to fill seven tables. Auxiliary values needed 15,035 escapes from i16 for Japanese and 16,529 for English. Add four bytes per escape to the lower bound. The last five rows extrapolate the same plane layout. Positional rotation, digit widths to prove, opening schedule and error budget require fresh validation.

Consider 1,024 rows and 128 response tokens. Storing 3,434,741,760 digits in 16-byte extension field elements after two rounds takes 13,102.5 MiB. After seven rounds it takes 409.45 MiB. Unused space, inputs, lookup tables and opening workspace are separate. Splitting into tables sized as in the short examples raises questions of when challenges can be drawn and where to keep intervals that need revisiting.

Even after accelerating [weight row contraction](I0100-limbs.md), [rounds 3–10 of D](I0102-moments.md) alone used comparable or greater GPU time per table. The former runs once, the latter for four tables, with H arithmetic, Akita opening and downstream witnesses still to process. We lack measurements of all kernels on the same GPU, so their shares of proving time remain unknown. To reduce fixed costs for short inputs in particular, examine [sharing between opening and reduction](I0103-aligned.md). For long inputs, repeated digit scans, the public boundary and attention impose separate constraints.
