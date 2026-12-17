---
id: I0569
from: [I0001, I0170, I0394, I0503, I0529, I0559, I0565, I0568, F0946, F3830, F3831, F3832, F3833, O0266, O0268, E04004]
keywords: [minimum rank, sparse support, triangular minor, vertex cover, rank-one test, endpoint tags, bilinear form, tied embeddings]
---

# Does a matching still set the cost when the tags can change?

The [mixed cover](I0568-star-opening.md) is minimal among stars. Ask a wider question for the same exact scores. Allow S pairs of linear combinations of all W rows and all y columns. Their coefficient matrix has the form AB with inner dimension S. Each tag matrix must be handled exactly. This assumes independently variable sources, the same coefficients at each channel, and a fixed row budget. There can be other algorithms for the actual registered W or for special y.

## First change the test

Independent edge tags allow the identity on any matching by giving tag one to its edges and zero elsewhere. Restricting to the two matched endpoint lists proves the worst-case row lower bound S ≥ matching size. It says nothing about how frequent that specialization is.

Now fix a coefficient matrix C with nonzero entries exactly on the authenticated support. For fresh, independent vectors a and b use

    zᵢₜ = aᵢ Cᵢₜ bₜ.

A discrepancy on any edge survives the fixed nonzero scale. The [old rank-one test](I0170-reciprocals.md) bounds a collision even in the presence of a fixed offset by 2/q, for field size q. This replaces the 1/q argument for fully independent tags. All scores, selected pairs, scales, input and output sources, and any other discrepancy entering the test must already be bound. For the tied input, first fix its point and claimed value, then draw an independent scalar as in I0568. Condition on this scalar when an output error exists. With correct outputs and an incorrect input scalar, use the one-scalar test. This statement covers the interactive combination step only.

## Then minimize the fixed rank

If C = AB, absorb a and b into the two factors before forming the S rows. After folding those rows move the interpolation vector back through both factors. Every off-grid cross term is still present. Equal-neighbor sets on one side can use a single row of C. A triangular subpattern with nonzero diagonal forces its order as a lower bound under every admissible choice of C. A degree-one vertex and its unique neighbor give a forced pivot, which can be removed at one row of cost. Look for such lower and upper certificates on the exact graphs. Report changes in padded rows and support traffic as well as raw count. Keep a distinct extra rank-one term for the chronological input. A joined proof still needs the upstream scalar at the same point and the registered model terminal.

If the certificates meet for most requests, further optimization of these rows alone will have limited reach. If there is a gap, consider nonconstant C, sparse factorizations and the cost of recovering their factors. Moving the screen or the proof boundary changes the support and reopens the question.

This uses the [classical triangle bound](https://www.sciencedirect.com/science/article/pii/S0166218X07003708) for the minimum rank of a zero–nonzero pattern. Such a bound [can have a gap](https://arxiv.org/abs/2511.02935). The finite-field application needs a concrete factorization and an independently checked triangular submatrix.

A residual subgraph of minimum degree at least two offers another reduction. Let a minimum cover consist of ID centers L and time centers R. Assign all double-covered edges to R. Every nonempty column outside R now meets d ≥ 2 rows of L. Set its C values to d−1 copies of 1 and one copy of 1−d. The field characteristic must exceed d−1. Each such column sums to zero. For any pivot r in L, use the |L|−1 sources aᵢWᵢ − aᵣWᵣ with the corresponding nonpivot coefficient rows. Keep each time in R as a star. One can also exchange the two sides. Price the resulting sparse factors, including both appearances of the pivot.

[F3836–F3842](../Akita/SupportRank.lean) and the [axiom audit](../../bench/akita-opening-chain/results/support-rank/axioms.log) check the two lower bounds, the contraction and terminal identities, the conditional collision count via F0946, twin removal and the pivot difference. The worst-case statement requires all supported assignments, including zeros on live edges. The fixed-pattern statement needs nonzero coefficients on the diagonal of the witness.

[O0270](../observations/O0270-support-rank.md) determines the padded rank on every fixed output graph at both scales. The raw gap is at most two per request. With the extra input the same approach settles the uniform padded capacity. Only two of 128 cases improve over the independent mixed cover. This leaves a narrow optimization for [the present chain](I0559-connected-claim.md). Revisit if another support has many repeated neighborhoods, a denser residual graph, or a proof whose cost changes with the raw dimension.
