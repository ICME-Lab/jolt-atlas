---
id: I0101
from: [I0068, I0069, I0088, I0095, I0096, I0098, F0166, F0206, F0235, F0241]
keywords: [range polynomial, ZeroCheck, finite differences, equality weights, sumcheck]
---

# Can we reduce the cost of the three-bit range check itself without changing challenges?

For the eight signed digit values, set s=x(x+1), q=s(s−12). The product of the middle two factors is q+4s+12. Thus the whole check simplifies to q(q+4s+12). Both degree 8 and preservation of the output value are essential.

Let F(t) be the sum of range checks alone after removing the equality weight for the current coordinate. F has degree at most 8. The preceding round yielded (1−τ)F(0)+τF(1), so if τ≠0 we can recover F(1) from F(0). If τ=0, compute F(1) and use F(0) directly. Computing F(2)…F(8) also gives F(9) because the ninth finite difference vanishes. This does not apply to the numerical part with different coefficients. The transmitted mixture retains degree 9.

Consider where the initial value comes from, whether the method permits adaptation to challenges and how the cost of reconstructing intermediate tables differs from the arithmetic itself.

## Conditions and results

See [Gruen’s ZeroCheck](https://eprint.iacr.org/2024/108) and [Dao et al. on splitting equality polynomials](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf#page=9). [F0267–F0273](../Akita/RangeCost.lean) check the factorization, recovery from the preceding sum and ninth finite difference of a weighted sum. They also include a counterexample to applying the same formula after multiplying by the equality factor.

For each D, keep the round-two four-digit distribution and compute the initial value from 2,048 patterns after receiving the second challenge. Thereafter interpolate the separated F samples at the next challenge. For rounds 3–10 across four D tables, this costs 8,192 extra evaluations. Saving one sample per group removes 16,711,680 evaluations. Total D evaluations drop from 151,013,628 to 134,310,140. This comparison predates [a different calculation of round three](I0102-moments.md). Avoid counting both savings twice.

Isolated Apple M3 Pro tests used the first D table for [Japanese](../../bench/akita-opening-chain/results/qwen3-fold/range-jp.csv) and [English](../../bench/akita-opening-chain/results/qwen3-fold/range-en.csv). The table gives medians over seven runs of range checks and table generation in rounds 3–10. Actual points were supplied in advance. Measurements exclude initial value generation, a few host interpolations, numerical constraints and waits for challenges.

|Products per sample, fresh samples per group|Materialization depth|Japanese ms|English ms|
|---|---:|---:|---:|
|4 products, 9 points|2|37.29|36.82|
|3 products, 9 points|2|32.49|32.58|
|3 products, 8 points|2|29.76|29.38|
|3 products, 8 points|7|28.42|28.19|

The [actual prover](../../bench/akita-opening-chain/research/qwen-fold/response.rs) combines this with numerical constraints. Both requests produced proofs identical byte for byte to those before the change.
