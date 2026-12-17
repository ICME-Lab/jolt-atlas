---
id: O0318
from: [I0554, I0557, I0609, I0612, F3743, F3745, F4111, F4118, F4152, F4153, F4154, F4155, F4156, F4157, F4158, O0259, O0314, E04343, E04345, E04346, E04347]
keywords: [Gated DeltaNet, query radius, activation precision, clock, ablation, innovation, synthetic replay]
---

# A larger read radius exposes different errors in dense and weak heads

Use the same [64 drives, clocks and gains](O0314-post-write.md). Change the query radius R from 128 through 256, 512 and 1024. Keep the key grid H, innovation U and gate policy fixed. The old 64 hashes of U and Y and the 64 normalized direction hashes match at 128. Recomputing the post-write result with a separate floating bank forced to use U/g and H gave exactly the raw scaled read in all 256 cases. Across the [fixed drives](../../bench/akita-opening-chain/results/qwen35-transfer/ablation.csv) the largest exponent was 17, the largest absolute output was 9166 and a predecessor changed all 128 coordinates at once.

## Where the discrepancy enters

In the [paired replay](../../bench/akita-opening-chain/research/qwen35-transfer/ablation.py) take the unit-direction floating reference at gate j/256. Next change only the gate to 512ah²/p, then substitute H/h with zero for h=0. Next force the integer updates with an unrounded query. Finally change the query to Q/R and apply the Q11 read. All comparisons are RMS in normalized units before the learned weight and SiLU. Each column except total compares the consecutive named change against its predecessor. Total compares the delivered result with the original reference. Shared directions and cancellation make the columns dependent.

| Drive, gain, R | Gate | Key | Innovation | Query | Q11 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Independent 8, 128 | 0.0000267 | 0.028947 | 0.0000173 | 0.036132 | 0.0001414 | 0.046457 |
| Independent 8, 1024 | 0.0000267 | 0.028947 | 0.0000173 | 0.004935 | 0.0001414 | 0.029363 |
| Aligned 8, 128 | 0.0000235 | 0.009954 | 0.0000231 | 0.015251 | 0.0001415 | 0.018195 |
| Aligned 8, 1024 | 0.0000235 | 0.009954 | 0.0000231 | 0.001911 | 0.0001415 | 0.010132 |
| Low 8, 1024 | 0.0000789 | 0.034795 | 0.0000730 | 0.001728 | 0.0001416 | 0.034832 |
| Weak 8, 1024 | 0.0000035 | 0 | 0.037877 | 0 | 0.0001262 | 0.037851 |
| Weak 16, 1024 | 0.0000035 | 0 | 0.018430 | 0 | 0.0001558 | 0.018358 |

See the [four-clock summary](../../bench/akita-opening-chain/results/qwen35-transfer/ablation-summary.csv). Raising the key resolution is attractive for the first three dense cases. Changing innovation scale is more relevant on the last two. Key and innovation are coupled through the denominator, unlike the separate read radius.

## How much room is available?

For a supported prefix length T ≤ c² with 1 ≤ c ≤ 64, take 1 ≤ g ≤ 16 and 257 ≤ s ≤ 511. The [radius rule](../Akita/QueryRadius.lean) is

    R = min(32767, floor(1024²·511/(s c g)))
    M = 512sR
    E = RN((128·1024gM/1000)²).

It suffices that the same interpreted state used for the post-write query has per-column squared norm at most T(4096g+1/2)² and that Q/R is contractive. The direct numerator has absolute value less than 2⁵⁴, with an internal divisor through 2³⁹. The 512 innovation slots can share an address of at most 65536 labels with the excess upper digit, retaining a separate bounded low part of the upper digit. The old 8192-label limit of F4118 need not suffice at this precision. The pointwise residual bounds still apply.

| c | g | R at s=511 | R at s=257 |
|---:|---:|---:|---:|
| 64 | 16 | 1024 | 2036 |
| 64 | 8 | 2048 | 4072 |
| 32 | 16 | 2048 | 4072 |
| 32 | 8 | 4096 | 8144 |

The replay uses constant radii, so this table gives arithmetic capacity only. It is conditional on the state bound and the interpretation of Q. A protocol must still bind how the direction was computed and the adaptive schedule, including any sharing across clocks. These tests use synthetic inputs and give neither model quality nor proof timings.
