---
id: I0119
from: [I0001, I0086, I0099, I0103, I0104, I0111, I0116, I0117, I0118, F0180, F0202, F0406, F0407, F0410]
keywords: [weight projection, shared QKV inputs, sparse factorization, quadratic sumcheck, down projection, verifier memory]
---

# How often should weight checks project onto the same input?

[Sable](https://arxiv.org/pdf/2611.14083#page=14) shares inputs across QKV matrices. [FlashProve’s checks](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/protocol.md#L157-L179) also combine many weight equations and distinguish within-request reduction from batching equations. [F0180](../Akita/Tiled.lean) gives the expression after fixing rows first. We investigate when we can reduce computation and storage in the first 10 rounds while retaining [openings of all weights](I0111-columns.md) and down coefficients that change later.

## Avoid expanding coefficients

Write W[t,k] for tile t of the row-fixed weights and X[t,k] for its coefficients. There are 1,024 columns k. Use this sparse factorization.

```
X[t,k] = Σb U[t,b] V[b,k]
Y[b,k] = Σt U[t,b] W[t,k]
Σt W[t,k] X[t,k] = Σb Y[b,k] V[b,k]
```

Both sides agree at any intermediate point while folding column k if U is independent of the column. V uses one vector shared by QKV in each layer, two for the first and second halves of O and one shared by gate and up. Add one for the entire vocabulary and one for embedding column selection. The total is 28×4+2=114. Additional terms for rows addressed by input IDs may overlap the 149 vocabulary tiles. Sum all contributions from repeated IDs or tiles. We do not assume exactly 114 independent input vectors.

After round 10 recover each tile’s X coefficients from V evaluations and remove empty tiles. The original W is needed for [Akita partial evaluations](I0103-aligned.md) in round 4. The 84 down coefficients become fixed after round 10 and subsequent rounds also mix tiles. Keeping only Y prevents recovery of these values. We test the hypothesis of discarding every tile with counterexamples as well.

## Comparisons

Alongside the original method computing 9 points independently, use a control forming just 3 coefficients with the existing quadratic in [F0202](../Akita/WordFold.lean). For the 114-vector method include initial Y construction, each update of Y and V and final reconstruction. Consider memory for a verifier reading only V separately from a prover reading all weights.

## What to retain and discard

[Lean F0431–F0440](../Akita/WeightBasis.lean) verify the identity and its limits. If later coefficients are linear combinations of columns of U, differences in the map’s kernel are invisible. If down rows initially vanish, two W arrays differing only there are indistinguishable. A simple sum also fails to determine the later Fold along the tile axis. This motivates switching after 10 rounds.

For main arrays with 16 bytes per component, the prover replaces a 608×1024 X with V and Y of size 114×1024 each, saving 6,225,920 bytes. The verifier also omits Y, saving 8,093,696 bytes. Process peaks additionally include sparse coefficient lists and allocator costs. Actual data had 497 sparse terms for Japanese and 489 for English. Embeddings overlapped 12 and 4 tiles respectively.

## Experimental checks

On an M3 Pro using [I0118](I0118-small-grid.md) gates and [I0117](I0117-low-projection.md) low digits, we ran all 6 permutations of 3 methods, each process proving Japanese then English. We report median weight intervals across 12 cases per method and median request times across 6 per input. Requests run from post-registration digit loading to file output. All methods enabled [detailed opening logs](I0120-opening.md). Times are in ms.

|Method|Total weight rounds|Japanese|English|Median process peak B|
|---|---:|---:|---:|---:|
|Evaluate 9 points separately|100.726|1674.368|1571.424|1,600,123,840|
|3 coefficients, expanded inputs|7.006|1575.683|1475.928|1,608,143,872|
|3 coefficients, shared inputs|3.479|1564.956|1464.127|1,605,497,760|

Most of the reduction in weight time came from the known quadratic. Round timings exclude input generation and updates, so this column cannot give the overall proof speedup attributable to sharing alone. We also cannot conclude that overall prover peak memory decreased. In a separate process receiving only 8 verification files, moving from the original method to sharing reduced median peak memory from 44,385,504 to 34,587,840 bytes for Japanese and from 44,516,544 to 36,357,248 bytes for English, each over 6 runs.

We saved [phase](../../bench/akita-opening-chain/results/qwen3-fold/basis-phases.csv), [round](../../bench/akita-opening-chain/results/qwen3-fold/basis-rounds.csv) and [verifier measurements](../../bench/akita-opening-chain/results/qwen3-fold/basis-verifier.csv). We checked all 9 points across 14 rounds and 608 recovered values against the control for standalone and joint runs. The original verifier accepted all 4 verification packets and proofs matched the originals byte for byte in all 36 measurements.

## Control with the same executable

Use the application entries in the [comparison without detailed opening logs](../../bench/akita-opening-chain/results/qwen3-fold/width-times.csv). Resident weights, narrow shift-and-add, digit pairing, depth 7 and 3-bit openings were identical throughout. We varied order and processed Japanese then English 4 times per method. All 32 proofs matched every original byte.

|Method|Post-registration Japanese ms|English ms|Peak B|
|---|---:|---:|---:|
|initial, 6 tables from I0116|6634.346|6542.291|1,579,357,056|
|stock, D and H on GPU|1659.955|1544.834|1,603,818,560|
|quadratic, also evaluate weights with 3 coefficients|1558.965|1467.897|1,602,745,216|
|shared, also share inputs|1552.170|1448.071|1,606,554,496|

Each column reports medians. Combined improvements gave 4.27× and 4.52× speedups and raised median peak memory by 1.72%. Most gains came from D and H processing. The small incremental difference from sharing weight inputs alone provides no basis for a universal speedup claim. Measurement conditions match [I0122](I0122-new-registration.md).
