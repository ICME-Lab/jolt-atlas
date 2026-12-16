---
id: I0366
from: [I0001, I0149, I0150, I0254, I0266, I0279, I0284, I0285, I0327, I0338, I0363, I0364, I0365, F0690, F1891, F1950, F2517, F2521, F2523, O0111, E02187, E02297, E02670, E02671, E02672, E02673, E02674]
keywords: [causal attention, mirror pairing, off-diagonal rank, common point, symmetric block, linear observation, quartic, Akita]
---

# Which ordered pairings warrant a shared time reduction?

## Mirrored layout

Reverse both physical operands within the upper half of the [paired layout](I0149-causal-reads.md). Use the original separable rectangle weights. Let M be the inclusive triangle on low logical coordinates, L the weighted row sum, R the corresponding weighted column sum and R′ the column sum for the high-to-low rectangle. R′ has the column weights from the other half in reverse order. Then the two triangles, rectangle and tail sum to

    M(X₀,Y₀) − M(X₁,Y₁) + L(X₁) [ R(Y₁) + R′(Y₀) ] + tail(X₁,Y₁).

Expose only L(X₁) before the fresh mix. It accounts for both rectangular terms. Use the common quadratic of [I0365](I0365-common-triangle.md) with decoder weights (1,−1) when the tail is absent. A pending linear coefficient vector can be divided by the corresponding weight and interpolated, exactly as for the two scalar registers. An independent product mask on a diagonal tail can use the same common fold with a linear multiplier on the quadratic gate, hence a cubic. A [winner exchange](I0150-shared-attention.md) still needs its own correction. This layout changes the interpretation of all time reads including boundaries. The shared point in mirrored coordinates is generally not an ordinary point in the previous physical order.

## Why the number of independent rectangles matters

Consider an arbitrary block matrix A,B,C,D in row-major order. A residual made of common scalar folds of both operands followed by a linear functional necessarily has identical off-diagonal blocks. Allow linear observations of the left operand before such a reduction, with an adaptive residual and affine terms. On the fiber of all-zero observations, subtract the values on the axes and add back the origin to cancel the affine terms. If (0,x) and (x,0) both have zero observations, evaluating against (y,0) and (0,y) respectively implies C(x,y)=B(x,y) for every y. On a subspace of dimension r equal to the rank of C−B this forces x=0. Hence the two observation vectors together must have dimension at least r.

This requires at least ceil(r/2) scalars and that many suffice in this model. Pair rank-one terms u vᵀ and w zᵀ in C−B, padding a final pair by zero. Subtract

    (uᵀX₁ + wᵀX₀) (vᵀY₀ − zᵀY₁).

Its first factor is one observation. Its two off-diagonal blocks have the required difference. Bind all observations together. Linearize the subtracted products with those claims, adding independently weighted tests of the observations. For a false observation vector, fixing all but a coefficient on one wrong coordinate leaves at most one accepting value. For true observations a false original target remains false. The residual has new diagonal blocks A′,D′ and common off-diagonal B′.

Use X(t)=(1−t)X₀+tX₁ and similarly Y(t). Form

    H(t) = X(t)ᵀ [ t²A′ + t(1−t)B′ + (1−t)²D′ ] Y(t).

The coefficient of t²(1−t)² in the basis tⁱ(1−t)^(4−i) is the desired residual. This basis is triangular with diagonal ones in ordinary monomials. A pending linear term L(X₀)+R(X₁) uses t²(1−t)L(X(t))+t(1−t)²R(X(t)). Send four coefficients before the time draw. The conditional loss from a false polynomial is at most 4/Q for field size Q. This result prices linear observations on one input, with otherwise free changes of the remaining kernel. It gives no guarantee that later ranks stay small.

## Decision boundary

For a standalone projected pair at length 2ⁿ with one active rectangle per bit, charge the following field elements before authenticating the last operand values.

| Reduction | Scalars | Endpoint |
|---|---:|---|
| Direct opposite powers | 3n, or 3n−1 for a uniform last tie | Two generally different points or masks |
| Shared time | 3n plus up to n for fallback degrees | One point |
| Physical transpose and a separate linear reduction | 2n+1+2n | One point |

For the third row, bind one terminal operand and put both resulting linear terms in the second sumcheck. The verifier can evaluate the transposed ordered mask in logarithmic work if both masks factor. At each bit with paired factors x₀,x₁ and y₀,y₁ update the masses E,G of equal and strictly greater prefixes from (1,0) by

    E′ = E(x₀y₀+x₁y₁),    G′ = G(x₀+x₁)(y₀+y₁)+E x₁ y₀.

Take G+E or G as required. If a trace reduction already accepts the two reads, remove the second 2n from the incremental cost. If the common time is drawn as part of a larger round, charge just the observed totals and any increase in the existing degree there too. Earlier channel work, the ability to reorder the challenge schedule, mask construction, final linear combinations and proof of the row semantics are separate costs.

At T=1024 the standalone shared method takes 30 to 40 symbols versus 41 for that standalone transpose. The [measured score interval](I0285-attention-rows.md) was only 0.81 s in the [649.008 s workload](../observations/O0111-causal-maverick.md). These new reductions have no measured timing. Reconsider them if they remove a separate trace pass, enable a common Akita opening or eliminate a material verifier cost. Prioritize the repeated low-word and nonlinear checks in the meantime.

See [F2526–F2530](../Akita/BlockAsymmetry.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/block-asymmetry/axioms.log).
