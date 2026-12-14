---
id: I0100
from: [I0053, I0055, I0056, I0096, I0097, I0098, I0099, F0249, F0252]
keywords: [centered limbs, modular reduction, Q10, Metal, weight contraction]
---

# Can short integer products replace large challenges and weight bounds defer modular reduction to the end of each column?

A canonical prime field representative a satisfies 0≤a<2⁶⁴−59. Set C=0x8000800080008000 and subtract p=2⁶⁴−59 from a+C only when a+C reaches or exceeds 2⁶⁴. Subtracting 32,768 from each 16-bit limb gives four limbs representing the same prime field element as a. The two components of the quadratic extension field give eight limbs in total. Multiply the same limbs by the weights kept as integers.

When the sum of absolute Q10 values in each column is at most 65,535, dot products with any limb can accumulate in signed 32-bit integers. Split columns exceeding the bound without changing the weights. Reconstruct only after completing each limb’s multiply-adds. The condition checked at registration holds for any fresh challenges selected per proof.

Compare reduction after each product, eight-row partial sums, signed 16-bit limbs and low eight-bit weights with sparse exceptions on the same projection. Measure only weight reads, separately from opening and inference times.

## GPU verification

See the [proved identities and bounds](../Akita/Limbs.lean) and [counts for 569 tiles](../../bench/akita-opening-chain/results/qwen3-fold/limbs.csv). Across full columns, 209 exceeded 65,535. Splitting into 512-row chunks gave a maximum of 50,029, or 49,373 for low digits alone. We computed partial sums for every column in 32 bits and combined them and corrected exceptions in 64 bits. No rounding approximation was introduced.

The [Metal implementation](../../bench/akita-opening-chain/research/qwen-fold/projection.metal) checked all 582,656 outputs across 569 tiles with the vocabulary tail padded, using actual challenges from the row-first prover. Low eight-bit values are always signed. Access exceptions using a starting offset per column and a two-byte entry packing a 10-bit row and correction. Index storage accounts for the size difference from the [registration mask file](I0097-fixed-keys.md).

Apple M3 Pro GPU events give medians over 12 runs with rotated order, excluding one warm-up per method. Measurements include challenge-dependent conversions and cover only computation on resident data. They exclude registration conversion, storage, selected ID preprocessing, inference and opening. This experiment does not report individual input shards separately.

|Method|Japanese ms|English ms|
|---|---:|---:|
|16-bit input, reduction per term|28.73|28.87|
|16-bit input, 64-bit accumulation|14.53|14.98|
|8 bits and exceptions, 64-bit accumulation|14.10|15.07|
|16-bit input, centered limbs|14.39|14.27|
|8 bits and exceptions, centered limbs|12.47|12.03|
|Eight-row partial sum lookups|15.63|16.26|

See [six methods for Japanese](../../bench/akita-opening-chain/results/qwen3-fold/projection-six-jp.csv) and [six for English](../../bench/akita-opening-chain/results/qwen3-fold/projection-six-en.csv). As a baseline, accumulating each 32-bit part in signed 64-bit integers allows deferred reduction without per-column checks because 2¹⁰·2¹¹·(2³²−1)<2⁵³. When this strong baseline also uses eight bits and exceptions, centering saves about 12% for Japanese and 20% for English. The difference is small with 16-bit inputs.

The earlier four-method runs for [Japanese](../../bench/akita-opening-chain/results/qwen3-fold/projection-jp.csv) and [English](../../bench/akita-opening-chain/results/qwen3-fold/projection-en.csv) gave 9.13 and 9.18 ms with eight bits and centering. Absolute times vary between runs at different times. Evaluate speed ratios within the same set of trials. Actual Rust weight accesses use integer sequences or masks. The GPU kernels compared here were measured independently.
