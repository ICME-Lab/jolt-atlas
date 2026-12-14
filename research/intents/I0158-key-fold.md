---
id: I0158
from: [I0001, I0117, I0128, I0149, I0150, I0152, I0154, I0156, F0406, F0518, F0702, F0721, F0726, F0735, F0759, O0016, O0020]
keywords: [causal attention, paired fractions, split-eq, key projection, delayed modular reduction, signed accumulation, sumcheck]
---

# Can the first lookup fold act on projected values before expanding the pair table?

[O0020](../observations/O0020-paired-trees.md) found a longer fraction phase at height 1,024. The paired schedule visits every implicit numerator once to form its parent, twice more for the first quadratic and the ensuing fold. Can the last two visits avoid rebuilding the whole value of both endpoints? Keep exactly the same protocol, challenges and Akita verifier.

## Reuse the established coefficient split

[FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L423-L457) already uses a two-sided check for output rounding. In the Q10 reduction the two slacks give each exponential the coefficient Nᵢⱼ = sᵢ(Vⱼ−oᵢ)+rᵢ. Here V and o have been projected on the same channel weights. The pole denominator is Dᵢⱼ = z−Uᵢⱼ for a 16-bit quotient U. [F0702](../Akita/Winner.lean) handles the selected key. Apply the equality split of [Dao and Thaler](https://eprint.iacr.org/2024/1210) and [Jolt](https://jolt.a16zcrypto.com/how/optimizations/eq.html) with a boundary chosen by the causal layout. Use the small-value principle from [Speeding Up Sum-Check Proving](https://eprint.iacr.org/2025/1117) and the existing [I0128](I0128-shared-bins.md) delayed reduction. The additional issue is the nonuniform row and winner permutation.

## Only the leading coefficient is missing

Adjacent layers A and B alternate on the low axis. For two consecutive rectangle columns in one query row, let ΔV denote right minus left, and d = U₀−U₁. At any common pole ΔD=d. By [F0759](../Akita/PairedTrees.lean), with projection challenge ρ, the needed coefficient for this pair of columns is

    sᴬᵢ ΔVᴬ dᴮ + sᴮᵢ ΔVᴮ dᴬ + ρ dᴬ dᴮ.

The output and offset cancel. Split the equality weight into the row factor and the factor wⱼ for this key pair. For each KV head and orientation precompute wⱼΔVⱼ. Sum coordinates times signed integers d over the row. The last term needs only wⱼ and the integer dᴬdᴮ. Multiply the row sums by sᴬ, sᴮ and ρ afterwards. There is no extension-by-extension product left per ordinary cell in the inner scan. At most 512 summands, each smaller in magnitude than 2⁶⁴·2³² per coordinate, fit a signed 128-bit accumulator. Check that reducing its magnitude and restoring the sign is exact over the Akita prime.

## The actual key layout

For even rectangle columns 2j and their neighbors 2j+1, both endpoints use the low query r if 2j+1≤r. They use the high query i=T−1−r with reversed keys if 2j>r. At 2j=r the two queries differ and need the original formula. In the reversed half each layer can relocate one selected key to the omitted diagonal. For an affected pair, use the actual source map. The exception in one layer need not coincide with the exception in its neighbor. The equation for d refers to stored positions, including the permutation.

After receiving the fold challenge α, precompute V₀+αΔV in both orders per KV head. On regular pairs the folded numerator is sᵢ(V₀+αΔV−oᵢ)+rᵢ. The folded denominator is z−U₀+αd. This leaves one numerator per folded cell. Use the ordinary expansion at exceptional pairs. The tree construction above the leaves, all later levels, the gap argument and the verifier stay unchanged.

## What to check

Compare the projected coefficient and every first-fold output with the actual materialized expressions, including singleton halves, different winners, signed extreme words and non-base challenges. A valid prover change should reproduce every packet byte and use only linear extra lookup tables. Time the fraction phase and the full prover separately. Count extra products, data movement and the cost of building the factors. A faster inner loop alone cannot establish end-to-end parity.

## Result

[The eleven lemmas](../Akita/KeyFold.lean) establish the common-row formulas, layout cases, cardinality bound and signed reductions. [The implementation](../../bench/akita-opening-chain/research/qwen-fold/qa_pairs.inc) uses the original per-key expression at every exceptional pair. [The dense tests](../../bench/akita-opening-chain/results/pushed/tests.log) cover both extrema, distinct maxima, zero and unit challenges and a genuine extension challenge. [O0022](../observations/O0022-key-fold.md) reports the counts and the eight full-request comparisons. The fraction stage improved in isolation. The full processes varied in both directions.
