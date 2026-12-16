---
id: I0492
from: [I0001, I0146, I0147, I0161, I0162, I0460, I0471, I0491, F0058, F0669, F0670, F0671, F0672, F0673, F0674, F0675, F0676, F3323, F3335, F3337, O0005, O0007, O0182, O0203, E03488, E03492, E03494, E03495]
keywords: [residual stream, low energy, RMSNorm, sparse correction, short rectangle, integer lift, precise rounding, signed increment]
---

# When does a loose filter recover the original Q10 inference?

The [old product](I0147-residual-product.md) checks X low, Y low and two words for the normalization remainder. Keep the latter two. Seek to absorb both dense low-word range tests into [short projections](I0491-short-rectangle.md) and one relation on sparse addresses. Neither low representation has to be canonical. Every use of X and Y in the rest of the proof must consume the actual recomposed value. Keep the same integer outputs, trajectory, vocabulary checks and response.

## Lift the small square first

Let B=65536, P=2⁶⁴−59, K=31473663. Fix the low plane and a public directory H with |H|≤127. The filter argument gives an integer representative L with |L|≤4K except for its failure probability. A direct exact fallback supplies the same conclusion. Then X=L+BH has magnitude below 2²⁷. The same preliminary bound applies to Y. In width 1024, 1024(4K)²<P. Authenticate

    T = Σ L²,     S = T + 2B Σ HL + B² Σ H²,
    0 ≤ T ≤ 2⁴⁰,  0 ≤ S ≤ 2⁵⁶.

The first equation lifts to the integers since the nonnegative sum is below P. Every |L| is then at most 2²⁰. The second equation adds one sparse linear form on L and public arithmetic. Use the same row direction for both equations with a fresh combination after the claims are bound. If H vanishes on a row then T=S, so only one energy need be reported there.

## Preserve the old integer limits

At |H|≥112 require −32768≤L<32768. At every adjacent pair require |ΔH|≤127. If |ΔH|≥96 require both true low intervals. These conditions use only the already public directory to decide where a bound is needed. For example reveal those low integers, then authenticate them on the same committed plane. A global sparse equality proof or dedicated short ranges are other options.

The ordinary bounds are |X|≤(111+16)B and |ΔX|≤(95+16+16)B. The remaining coordinates satisfy the previous signed bounds by the exact low checks. Thus |X|≤2²³ and |ΔX|≤2²³−1. The second energy equation recovers the true S.

## Recover Y without an energy test

Let h=floor√(4S+4295) and q=floor((2³¹+h)/(2h)). Then 2|X|≤h≤2²⁹ and |Xq|≤5·2²⁷. For the inspected |g|≤196608 and A,v in [0,B), check

    v = 256 (Xqg + 2²³ − 2²⁴Y − 256A)   in the field.

The provisional magnitude bound below 2²⁷ on Y gives an integer expression bounded by 2⁶⁰ in magnitude. Lifting it recovers the exact Q10 rounding, remainder and |Y|≤7864320. The proof uses no bound on the output from an unverified computation.

[F3338–F3344](../Akita/LowEnergy.lean) and the [axiom audit](../../bench/akita-opening-chain/results/low-energy/axioms.log) establish these conditional arithmetic implications. [O0204](../observations/O0204-low-energy.md) counts exceptions and the extra communication. Pay for challenge sampling, the response proof, sparse reads, reuse of the two residual checks, terminal reductions and opening chronology. A changed arithmetic such as [the small normalizer](I0471-small-norm.md) reads the low part separately and needs its own solution.
