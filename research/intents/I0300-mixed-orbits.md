---
id: I0300
from: [I0001, I0010, I0011, I0013, I0018, I0021, I0023, I0038, I0103, I0111, I0230, I0236, I0248, I0253, I0266, I0273, I0296, I0297, I0298, I0299, O0087, O0099, O0113, O0115, F0005, F0288, F1555, F1562, F1563, F1819, F2075, F2083, F2085, F2093, F2097, F2101, F2102, F2103, E02417, E02418, E02427, E02429]
keywords: [mixed orbit, matrix transpose, layer projection, linear commitment, integer weights, partial evaluation, selector repetition, shared rows]
---

# Which matrix axes should enter a short ring projection?

Consider one n by m matrix W with left and right weights for an application. The goal is to replace the later use of W by smaller objects formed before release. Model registration can depend on the integer matrix, but cannot be repeated for every request without charging that work. The [current layer calculation](I0253-early-inputs.md) is a control for reusing an existing contraction.

## The two halves of the test

Write n=ga, m=hb, S=ab. Use the S powers of the ring generator to pack the a by b cells of each block, in a fixed order. Write i for one of g row groups, j for one of h column groups, u for one of a rows, v for one of b inner column coordinates. Suppose the intended column mask is xⱼyᵥ. Form and bind

    Pᵢᵤᵥ = Σⱼ xⱼ Wᵢⱼᵤᵥ.

A scalar claim uses Σᵢᵤᵥ rᵢᵤyᵥ Pᵢᵤᵥ. All masks and claims needed to fix the intended residual precede the selector. With authenticated W and the x fixed, draw cᵢ independently. For each j form

    Zⱼ = Σᵢ cᵢ pack(Wᵢⱼ).
    Σᵢ cᵢ pack(Pᵢ) = Σⱼ xⱼ Zⱼ.

Products with c act on the entire orbit. One cannot change the interpretation of u and v inside a shifted word before applying the inverse permutation. Distinct ring coordinates are needed to deduce equality of all the original cells. For base-field weights and extension-valued partials, embed the base ring in the extension ring. Each c must act through the same embedding on every block.

The [short projection](I0296-orbit-projection.md) checks this ring equation on a fixed discrepancy. If retaining small signed digits, use the [registered decomposition](I0297-adaptive-orbits.md) before applying c and verify reconstruction afterwards. To use the [opposite conditional counts](I0299-selector-energy.md), retain all responses from the repeated tests. No scalar read alone has the stated ring guarantee.

## Changing sides

With b=1 the vector of output rows at the column point can be used directly. Transposing W also interchanges the two masks. If the first left projection is common to all recipients up to individual factors, bind that first projected column vector. The [resident matrix calculation](../../bench/akita-opening-chain/research/early-inputs/early.cu) already forms its 1024-row pieces. In the [slot coefficients](../../bench/akita-opening-chain/research/early-inputs/early.py) the routed gate and up share an input and the role vector at the new point. The first five down roles share a vector but their two input sources require separate terms. Retain the actual routed order and the sum before rounding. Differing tags within a mixed column can require additional vectors. See [F1555](../Akita/ScaleScreen.lean) for a cancellation example.

For b greater than one, leave those positions free in the contraction and charge the extra partials. Do not infer that the same intermediate is already present just because the scalar at the end agrees. If the contracted side has several unconstrained masks, price the rank or test each. In either direction bind each vector before its own fresh draw. Check each projected identity separately or prove the reduction of their complete collection after its last binding cut.

## A storage identity

With 16 bytes per extension element and two bytes per retained projected word, t independent tests and d full digits, the logical lengths are

    P = 16 n b,     Z = 2 t d a m,
    (P+Z)² = 128 t d S n m + (P−Z)².

The first term is fixed under the indicated interleaving for fixed t, d and S. Doubling a while halving b changes the sum from P+Z to P/2+2Z. It helps exactly when P≥2Z, allowing equality. When g=n/a changes, reassess d and the admissible alphabet. The identity assumes full planes before orbit savings. It does not bound every protocol or imply these two lengths are the peak memory.

Let the coordinate cap be H and squared norm bound k. Two independent selector vectors of length S concatenate into one vector of length 2S and squared norm at most 2k. Doubling a while leaving b fixed halves g when integral. Thus two tests can sometimes be replaced by one at the same digit bound, leaving both storage figures unchanged and preserving at least the original index capacity. The ring test must still be valid on the new orbit and the commitment must admit the new geometry. This argument compares sizes and conditional test bounds, without identifying the draws or the resulting signed sums.

[The formal results F2104–F2112](../Akita/MixedOrbits.lean) and [axiom checks](../../bench/akita-opening-chain/results/mixed-orbits/axioms.log) cover packing, the masks, sizes, capacity and concatenation. To turn the proposal into a full proof, include the fixed linear images, the outer map, authentication of the partials and images, complete terminal checks and the security of the interleaving. A reduction in logical retained bytes need not reduce the initial witness or total work.
