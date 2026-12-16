---
id: I0426
from: [I0001, I0236, I0272, I0286, I0327, I0328, I0337, I0338, I0340, I0341, I0342, I0406, I0425, F0534, F0666, F0949, F1591, F1807, F1811, F1812, F1967, F2006, F2311, F2312, F2313, F2314, F2368, O0152, O0153, E02215, E02246, E02971]
keywords: [typed lookup, multiple scales, guarded column, folded histogram, integer Softmax, attention, adaptive prover, Akita]
---

# Can each layer choose its own units while keeping one late Akita table?

A different gain multiplier γ for each layer or KV group can make the most of a common integer alphabet. In [the direct gap experiment](../observations/O0153-grid-scale.md) γ changed the quality and the gap range together. A global choice can be limited by a single outlier. The functions at a given integer gap generally disagree between groups. This rules out using one exponential column with the original weights. It still permits a single committed vector.

## Bind the integer computation

At registration fix the gain and phase codes, group of each position and nonnegative integer tables eₖ. Each function has positive value at zero and an absorbing zero tail from Tₖ>0. At each request bind the source data, row references, domain [0,B) with B>max Tₖ and sparse displacements before testing the lookups. At type k use period B−Tₖ in the [direct encoding](I0327-direct-gaps.md). For a live score define the virtual field key xᵢ=m_row−scoreᵢ−dᵢ. Require membership, nonempty live rows, the same integer lift conditions as there and

    Σᵢ [dᵢ≠0] e_type(i)(xᵢ) = 0
    ∏_rows Σ_{i in row} [xᵢ=0] ≠ 0.

F2903 applies even if every occurrence has its own function. The first equality lifts because the labels are nonnegative with total on the displaced subset below the characteristic. A displaced key cannot attain zero. The product then selects a genuine attaining score per row. The lifted gap equals xᵢ+dᵢ and preserves that position's exponential and all ties. A common plateau onset is unnecessary.

## Fold functions before the histogram

Let wᵢ be the application weight and aᵢ the weight from the product endpoint. After both claims and all inputs are bound, combine the three scalar identities with coefficients 1,t,b, drawing t,b independently. A wrong triple passes this step with probability at most 1/q over a field of q elements. Use the following pairs of weights and functions.

| Column | Weight at i | Function at x |
|---|---|---|
| All-false address | 1 | 0 |
| Type k | [type(i)=k] (wᵢ + t [dᵢ≠0]) | eₖ(x) |
| Row | b aᵢ | [x=0] |

F2901 gives the resulting diagonal sum. Pad the K+2 columns with zero pairs to 2ᵐ. In each round split both lists in half, binding the two off-diagonal sums L=⟨W₀,F₁⟩ and R=⟨W₁,F₀⟩ before a fresh uniform r. Here each inner product includes all positions and F is evaluated at those positions' keys. Replace

    W ← W₀ + r W₁       F ← F₁ + r F₀       v ← L + r v + r² R.

This is a version of the [column reduction](I0272-column-lookup.md) with the two cross terms of an [inner product fold](https://web.stanford.edu/~buenz/pubs/bulletproofs.pdf#page=12). The challenge can be zero. The desired sum is the middle coefficient (F2893). F2902 selects only one type multiplier at an occurrence for the terminal weight. If a public layer or head axis remains, applying this multiplier still requires that axis at the relevant physical terminal. A dynamic hidden type needs a separate argument.

Commit with Akita to C indexed by the B keys after all m rounds. Check v=Σₓ Cₓ F(x) and the two independent [reciprocal comparisons](I0286-affine-lookup.md) against the original keys with the folded weights. The same table must answer both poles. Reject pole hits.

## Risk and resources

F2896–F2900 bound ideal acceptance for a false diagonal or a missing key by

    2m/q + (N+B−1)²/q².

The cross messages are adaptive between rounds. On valid keys a false middle coefficient gives a nonzero quadratic discrepancy regardless of the next two cross messages. On invalid keys track one missing value. Its first column has nonzero aggregate initially when N is below the characteristic. The next first column retains this aggregate at r=0. A collision at the selected missing key is charged without a factor for the number of violations. At the leaf a wrong table must leave a discrepancy at a pole of the rational function. This count assumes exact scalar checks. Add separate costs for the initial mix, any other reductions, transcript conversion, retries and PCS binding.

F2894–F2895 allow the honest prover to scatter weights by type and key and fold those local arrays instead of rereading N occurrences for the cross sums. At most three arrays receive each occurrence. The dense version uses up to 2ᵐB local field elements plus the public functions and fewer than 2·2ᵐB products for the two off-diagonal sums across rounds. Folding the two lists costs extra arithmetic. Only the last B entries of the weight list need the late commitment. With six units, B=131072 and 16-byte field elements, those dense working weights are 16 MiB, the final group has 2 MiB of signed words, and the six cross scalars occupy 96 bytes. The verifier still evaluates the folded function or an authenticated projection. The application weights, quadratic occurrence argument, row proofs, any disclosures and construction of the early commitments remain material. A [reflected alphabet](I0342-paired-product.md) has a separate per-occurrence cost.

See [Lean](../Akita/UnitColumns.lean) and [axiom inspection](../../bench/akita-opening-chain/results/unit-columns/axioms.log). This does not determine which quantizer preserves the reference model. The [universal head bounds](I0425-head-budget.md) and empirical calibration answer different questions.
