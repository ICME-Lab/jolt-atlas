---
id: I0491
from: [I0001, I0146, I0147, I0161, I0377, I0460, I0461, I0462, I0468, I0470, I0471, I0489, F0674, F2588, F2589, F2590, F3152, F3153, F3159, F3167, F3168, F3169, O0182, E03486, E03487, E03488, E03489]
keywords: [Akita, loose range proof, convolution, binary challenge, four-cycle, signed representative, sparse filters]
---

# Can the whole matrix have a short integer representative without a known numerator?

[Row divisibility](I0460-row-divisibility.md) used a known numerator and a divisibility witness to diagnose a single wrong quotient. It does not directly handle an arbitrary field input to a norm. The older [rectangle argument](I0377-fork-rectangle.md) can replace that diagnosis.

Bind R in the base field, including all sparse corrections to which the claim refers. Draw independent binary polynomial words Fᵢ for the rows and Gⱼ for the columns. The row alphabet has M distinct words, the column alphabet N. Use ordinary polynomial multiplication. Require a polynomial A of degree at most m with signed integer coefficients in [−K,K] satisfying

    A = Σᵢ Fᵢ Σⱼ Rᵢⱼ Gⱼ      over the base field.

For lengths b,c use m=b+c−2. [F3337](../Akita/ShortRectangle.lean) uses the safe common length max(b,c), zero padding and m=2 max(b,c)−2. At a fresh point z after A is fixed, [F3168](../Akita/FilterEval.lean) gives a separable evaluation. Allow any prover strategy for the answer. The signs of rows and columns can be randomized independently in advance. Conditioning on them simply replaces the bound matrix by a signed version.

## Four short answers recover one entry

Suppose some fixed Rᵢⱼ has no integer representative of magnitude at most 4K. Fix every word except Fᵢ and Gⱼ. If distinct choices f,h for that row and g,l for that column yield four passing pairs, subtract their four polynomials with signs +,−,−,+. Every other entry cancels. The result is Rᵢⱼ(f−h)(g−l). At the degree of the product the integer coefficient of (f−h)(g−l) is ±1 by [F3333](../Akita/ShortRectangle.lean), and the four witnesses give a representative of magnitude at most 4K. This contradicts the hypothesis, even when the answers depend on every challenge. No cancellation among lower coefficients can affect the leading one.

Each distinct column pair can therefore have at most one common accepting row. [F2590](../Akita/ForkRectangle.lean) with t=1 gives density below 1/D whenever M>2D² and N≥2D. Average the conditional bound over all other choices. With 258 outer and 129 inner bits take D=2¹²⁸. A single fresh uniform evaluation in a field E gives total ideal error below 1/D + m/|E|. F3334–F3337 give the conditional proof and [the axiom check](../../bench/akita-opening-chain/results/short-rectangle/axioms.log). If the evaluation term dominates, two independent points on the same fixed polynomials give an additional probability at most (m/|E|)² at the price of two projections. Charge the actual transcript, binding, retries, padding and implementation separately.

## Honest acceptance and possible uses

An honest author can convolve the actual signed integers. Even a genuinely short matrix might produce a coefficient outside the required range. Permit a direct exact proof instead on any such fixed block. Every block must be checked on every path. With the matrix and block partition fixed before the random words, a block containing a bad entry cannot use a sound exact fallback, and its projection test still has the same bound. New challenges or a choice among partitions would need their own loss analysis.

[O0203](../observations/O0203-short-rectangle.md) examines the threshold for Q10 residual and normalization planes. The individual bound is deliberately loose. For a subsequent integer division, a field equation might need only a weak bound on the quotient to lift. For a row norm the nonnegative sum may still fit below the characteristic. A lookup digest for the precise signed alphabet or a normalized representation using a canonical low word needs a different argument. Consider additional energy constraints on sparse exceptions. Compare the number of dense range reductions removed with all integer additions, response authentication and new projections. A short filter does not by itself reduce the number of early sources.
