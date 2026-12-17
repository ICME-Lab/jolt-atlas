---
id: I0551
from: [I0001, I0111, I0114, I0115, I0177, I0216, I0472, I0475, I0527, I0531, I0535, I0545, I0546, I0548, I0549, I0550, F0381, F3257, F3548, F3594, F3596, F3597, F3698, F3700, F3702, F3703, F3708, F3711, O0170, O0240, O0250, O0252, E03854, E03855, E03866, E03867, E03869]
keywords: [Akita, coefficient packing, stationary position, triple transpose, common point, prime radix, two multipliers, scalar functional, degree two, projection]
---

# Can a three-plane key occupy three full columns even with only two stationary residues?

[Prime keys](I0549-prime-keys.md) permit separate weak multipliers, subject to the total integer lift. At height 18 the tested six-bit profile can afford two of them. A naive triple on a single block must contend with a power-of-two capacity. The objective is to keep three full columns, all individual digit reads and a single Akita point without allocating a fourth column.

## Transpose one bit

In the [direct coefficient layout](I0114-packed-response.md) the logical source order is block, carrier index, position, embedding residue. Multiplication by a subring element preserves the last two indices. In the [pinned fold](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/sources/poly_helpers/decompose_fold_partitioned.rs#L411-L493) one challenge acts at all positions of a block. Use one preserved bit h on a complete block. Let Xⱼ(h) denote the three planes with all remaining address bits suppressed. Store

    P₀(h)=Xₕ(0),   P₁(h)=Xₕ(1),   P₂(h)=X₂(h).

For a fixed logical h both first coordinates sit in the same Pₕ and have one weak multiplier. The third can have its own. This is a permutation, including at every padding site. It acts on a bit disjoint from the carrier. Adjacent digits of one subring coefficient vector cannot in general serve as that bit.

Apply [F3698 and F3700](../Akita/PrimeKeys.lean) on the same ordered carrier coordinates of all three physical words. Check their actual group parameters. Under two weak certificates with individual mass L and original discrepancy B, each crossed bound is at most LB. Using distinct certificates for all three would charge L²B. If all independent products already fit, leave the columns unchanged. Retain complete triples and establish the exact padding layout either way.

## Project at an arbitrary terminal

Suppose all other address coordinates have already been reduced to one common point, and the requested scalar is Σᵢ(uᵢPᵢ(0)+vᵢPᵢ(1)). This covers a projected mixed key, a different linear combination of its digits, or the sum of such scalar claims with the same remaining point. Bind the coefficients before the final challenge. Put

    A(t)=Σᵢ (vᵢ+t(uᵢ+vᵢ)) ((1−t)Pᵢ(0)+tPᵢ(1)).

The requested scalar is the linear coefficient. Bind the constant and quadratic coefficient. Draw a fresh t, evaluate every polynomial at the same point using t for this axis, and check the equality with the three coefficients. For an incorrect scalar and true endpoint evaluations at most two field elements pass. No ratio or exceptional coordinate is necessary. This adds two extension words to one combined scalar target, even with arbitrary fixed coefficients per plane and layer. Account separately for the actual Akita evaluations. Separate uncombined targets or different remaining points can require additional reductions.

## Price against the original plans

Take 28 layers at height 10+ceil(log₂ T) for padded T over the [64 fixed requests](../observations/O0170-swiglu-quality.md). Compare the following single upper groups under identical planner policy.

* Three six-bit columns per layer for the six- or five-bit direction refinement.
* Four six-bit columns for the original displacement construction with two short index planes.
* Three eight-bit columns to cover wider short digits, subject to the actual alphabet.
* One full word as a storage reference. Reading all three components would need a separate argument.

Verify source reach, carrier width, coefficient order, capped responses and the admissible number of distinct multipliers. These are isolated plans. The lookup, lower words, full input, row choices and the surrounding proof of inference remain separate charges.

## Is one extra scalar enough?

Assume unrestricted endpoint arrays X,Y over a field. The verifier has only the claimed target, one auxiliary linear scalar fixed before a fresh t, and the full common evaluations (1−t)X+tY at that t. Assume perfect completeness for every X,Y. Treat binding separately and supply no other input-dependent information.

When the two weight rows U,V are linearly independent, restrict X and Y to the span of their two dual vectors so the target becomes X₀+Y₁. Write the auxiliary scalar as aX₀+bX₁+cY₀+dY₁ on this span. Consider zero arrays with false target 1 and auxiliary claim a. The received evaluations are zero. For each t, a possible honest input with those same evaluations has X=t(z,w), Y=(t−1)(z,w). The equations asking for target 1 and auxiliary a have determinant

    t(tb+(t−1)d)−(t−1)(ta+(t−1)c).

When this polynomial is nonzero, outside at most two roots there is a solution. When it is identically zero its coefficients give c=b=0 and a=d. Take z=1 and w=−1 for every t. Thus a false input can be consistent with honest messages at all but at most two points. This leaves nonlinear auxiliary data, additional transcript constraints, different points, restrictions on the possible endpoints and dependent weights open. The actual application might have such information.

[F3712–F3717](../Akita/TripleLayout.lean) and the [axiom audit](../../bench/akita-opening-chain/results/triple-layout/axioms.log) establish the permutation and the scalar identities, including the obstruction on the two-coordinate restriction. They assume true evaluations at the specified point. They do not prove that a committed tuple has such evaluations, or that the two linear weights of an application are independent.

[O0254](../observations/O0254-triple-layout.md) needs the transpose only at height 18 for six-bit triples under the current sufficient test. For bytes all three heights require it. Keep the original layout where the independent test succeeds. A four-column control still needs another membership mechanism. Measure the terminal together with the rest of the proof before comparing times.
