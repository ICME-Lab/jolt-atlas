---
id: I0074
from: [I0072, I0073, F0125, F0131, F0135]
keywords: [bit packing, Fold accumulation, negacyclic shifts, CUDA, shared correction, partial evaluation]
---

# How can one 32-bit addition advance Fold for 4 bits?

Let D = 1,024 and use subring variable U = X⁸. Four consecutive coefficients always move together with the same sign. Among terms reaching an output position, let p count positive terms and n negative ones. Each column sum a for entries 0,1 lies in [−n,p]. The number of integers in this interval matters more than their absolute values.

```
w(a,b,c,d) = a + 256 b + 65536 c + 16777216 d
v = (Σ sign × w(4 bits) + n × 0x01010101) mod 2³²
```

If p+n ≤ 255, subtracting n from each of the 4 bytes of v recovers the four responses. Intermediate signs and overflow do not matter. Only the challenges and output position determine n, so all polynomial positions can share it. When committing to a table of −1,0, reverse the sign at the end. [Lean](../Akita/BitFold.lean) establishes this decoding and a boundary collision. With 256 positive terms, w(256,0,0,0) = w(0,1,0,0), indistinguishable under the same correction. The encoding preserves 4 responses and cannot recover pre-Fold blocks.

- For s = 128, 31 terms per block allow processing 8 blocks at a time. When saving to a 4-digit response, we bounded the overflow probability for valid inputs by 2⁻¹⁰⁰ under independent signs, energy at most 256 × 31, and at most 2²⁶ outputs.
- For s = 64, count 31 unit terms and 10 doubled terms by weight. The total of 51 allows up to 5 blocks, or 4 for alignment. The shift X¹⁶ also preserves groups of 4 cells. A doubled term cannot count as two independent signs.

## Where the computation moves

The existing CUDA fold_response.cu already packs 4 lanes of 16 bits into a single 64-bit word even for one-hot inputs. Compare its additions, expansion, and corrections with the 32-bit additions, shared correction, and periodic decoding required here. The commitment routine onehot_products transforms all ring coefficients from sparse input. Reducing logical coefficients per numeric digit from 16 to 4 also reduces the number of rings at fixed degree. Assume no shortness for products with random matrices.

For partial evaluation, one option precomputes all 256 subset sums of the 8 extension field coefficients corresponding to 8 consecutive bits at each position p. With P = 2,048 this takes 2,048 × 256 × 16 = 8 MiB. A layout reusing each table B × 128 times allows 1 table access and addition per 2 digits. Two 16-entry tables may fit better in cache. Randomness changes at the read stage, so include table construction costs every time.

The [integer checks](../../bench/akita-opening-chain/results/qwen3-bit-fold.csv) arranged the 2²⁶ digits from [I0066](I0066-merged.md) by block, position, then the 256 digits in each ring. q14_128 used 128 blocks and 2,048 positions. q14_256 used 256 blocks and 1,024 positions. q14_repeated repeated the same digit sequence twice. Uniform synthetic tests used the top 4 bits of the 64-bit recurrence u ← 6364136223846793005 u + 1 starting at 83952833. Constant 0 and repeated 0,0,15,15 gave identical positions, so we used 1 position.

Across 31,473,664 coefficients in 36 tests, final correction wrapped around in 94,466,511 words in total. For all 303,104 coefficients at positions indexed by multiples of 127 or the last position, negacyclic products computed from the output side agreed with signed responses after correction. We have yet to measure speed.
