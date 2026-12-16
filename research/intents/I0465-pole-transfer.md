---
id: I0465
from: [I0068, I0152, I0154, I0186, I0187, I0194, I0216, I0437, I0443, I0451, I0464, F0735, F0738, F1220, F1232, F1468, F1479, F2003, O0168, O0175, O0184, E03297, E03298, E03299, E03301, E03302, E03303]
keywords: [LogUp, GKR, polynomial interpolation, pole transfer, fraction tree, low-bit keys, shared evaluation, weighted lookup]
---

# Can the two pole trees meet above the last level?

The [earlier comparison](I0216-two-points.md) samples two independent poles a,b after binding the same data. The false-address bound applies to these original tests. At a pair of leaves the denominator is a monic quadratic and the numerator is affine in the pole. The known correction merges both copies at that point with no new messages. On the [current workload](../observations/O0184-program-review.md) much of the cost remains in the preceding levels. Try to merge the copies earlier. Keep every lookup and all integer equations.

## A cut at four leaves

An entry with weight w and signed shift x is (w,z+x). Merge as (N₁D₂+D₁N₂,D₁D₂). Two sibling quartets at any common suffix therefore provide four polynomials. Use all positions in that suffix, including padding. The leading z⁴ term in a denominator has coefficient equal to the sum of the projection weights, one for a complete multilinear evaluation. In a numerator it is zero. For S=Σxᵢ the next two coefficients are

    D₃ = S,     D₂ = Σᵢ<ⱼ xᵢxⱼ,
    N₃ = Σwᵢ,   N₂ = Σwᵢ(S−xᵢ).

Project these quantities with the same suffix as the old claims. F3180 and F3181 justify the local and projected formulas. The low coefficients can be more costly. The two old evaluations already carry this information.

1. Leave the pole bit last in each upper sumcheck. In the transition from groups of eight to four, stop after all other bits have been sampled. The buffer now contains the projected left and right quartet at each old pole. Transmit all eight scalars instead of the last quadratic and its terminal edge. At the old pole coordinate t, check that the incoming sum equals (1−t) times the projected merge at a plus t times the projected merge at b. This is a weighted sum of two merges. Interpolating the inputs before merging would change it.
2. Bind all eight projected high coefficients. For a component with leading coefficient m and the next two h,k, subtract m z⁴+h z³+k z² from each old value. Interpolate the resulting affine part at a,b. Abort on a=b, which may happen with probability 1/|E| for independent uniform draws. F3182–F3185 enforce both endpoints and show honest recovery.
3. Only now draw a fresh uniform c. Continue with two complete sibling pairs at c. Keep them through the next [weighted first round](I0154-weighted-rounds.md). Run one ordinary tree reduction on the pairs at c and then the original leaves at c. Query the keys and weights once at the final point. There is no inversion at c and no new materialized source to commit. The old two root divisions still require nonzero denominators.

## Soundness and cost

Condition on the transcript up to the draw of c. The old weighted test may be any function of the projected endpoint tuples, including a nonlinear merge. If it differs from the true test, at least one residual cubic is false before the draw. The common zero set is contained in the roots of that one difference. F3186 and F3187 give at most three bad values for the whole transfer, with no independence assumption between components. The [proofs](../Akita/PoleTransfer.lean) have [axiom checks](../../bench/akita-opening-chain/results/pole-transfer/axioms.log). The argument also handles a zero or one inherited coordinate. It requires the old functional and the lower true polynomials to be fixed before c. This says nothing about a maliciously chosen later witness.

In the [line schedule](../../bench/akita-opening-chain/research/attention/endpoints.inc) both removed pole rounds cost at most two roots apiece. Replacing those four units by three saves one unit of local conditional error, keeping the same fresh sibling and component draws. This comparison uses the [retained endpoints](I0194-endpoint-risk.md) in both schedules. The independent lookup comparison, other sumchecks, commitment assumptions and Fiat–Shamir security remain separate. A coordinate-dependent leading coefficient, address or prior weight must be rechecked before reuse with another protocol.

With at least one preceding bit, 16 extension words replace the last two-word quadratic and four-word edge, then the next descent saves two more words. For 84 virtual FFN trees this costs 10,752 additional bytes before any framing. To pay for itself the extra projection of the high coefficients and the refresh of the pair level must cost less than a duplicate pair descent. Benchmark these against the compact tree and against cheaper changes to the original arithmetic. A degree reduction alone establishes no speedup.
