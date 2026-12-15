---
id: I0277
from: [I0001, I0144, I0145, I0149, I0150, I0166, I0264, I0266, I0268, I0272, I0274, I0276, F0058, F0136, F0647, F0655, F0656, F1812, F1829, F1830, O0111, E02252, E02253, E02254, E02255, E02256, E02257, E02258, E02259, E02260, E02261, E02262]
keywords: [attained maximum, optional marker, integer softmax, quantization, ties, weighted lookup, one hot, Q10, Akita]
---

# Can two encodings of zero replace a proof of the maximizing address?

The [grouped key check](I0276-grouped-address.md) reduces communication but still requires address bits, comparison and a scatter. Exploit a property of the [gap alphabet](I0274-gap-alphabet.md). It has spare keys and its exponential label is already read with an arbitrary weight. Arrange that one maximum can voluntarily adopt a marked encoding. Keep the original encoding available at every other maximum. An indicator for every zero would instead need to handle ties using a positive count.

## Attainment before integer lifting

For each live query row let zⱼ be the score at allowed key j. Bind a scalar m before projection and form Dⱼ=m−zⱼ in the field. A pair of keys encodes each gap. Let δ identify the marked key, counting both positions when they share an alphabet. Require the following identities for each row.

    Σⱼ (δ(aⱼ)+δ(bⱼ)) = 1
    Σⱼ (δ(aⱼ)+δ(bⱼ)) Dⱼ = 0

If twice the row length is below the characteristic then exactly one occurrence is marked. Its score equals m in the field. Only now use the bound on differences of genuine scores to lift all the gaps. The two constraints are necessary. A row with no mark has a zero marked sum. A mark appearing by itself need not mean a zero gap. These identities precede any random batching in the soundness argument. Fix all their inputs first. [The formalization](../Akita/MarkedMaximum.lean) separates the finite counting step from both integer rules.

For honest representation one can use two offset signed 16-bit words for m−zᵢ where zᵢ is the diagonal score. This requires every true gap below 2³². An arbitrary submitted pair of words still defines one field element, so no extra range check on these words is needed. The diagonal score contributes its row mass to the score reduction. For the clipped comparison model m itself also fits two words.

## Two integer rules

For the comparison workload put H=295296, W=32768, a=Wk and b=2(D−H)−k as in I0274. Add only μ=−590592, with label e(0) and mark 1. Ordinary keys have mark 0. The marked encoding is k=0 with (a,b)=(0,μ). An ordinary zero uses k=1. At a marked pair D=0 has already been proved. Lift a+Wb=Wμ. The possibility a=μ is excluded since W does not divide μ. Thus b=μ and a=0. For every unmarked pair apply F1829. This proves nonnegative gaps and exact exponentials, including on ties, with 35204 scalar keys. The single signed word per pair holds k−32768.

For the earlier Q10 rule use D=65536U+r. Ordinary U and r are unsigned 16-bit values. Permit one extra remainder r=−65536 and count it only on this role. A marked zero has U=1 and U div 16=0, so the exponential is unchanged. A second zero may use U=r=0. Require U to stay in the old alphabet. Retain the earlier 2⁵⁴ absolute bound for lifting actual differences and the D<2³² completeness assumption. Different bin widths, alphabets and score bounds need their own lifting argument.

## Project two functions from the same pair

On a Boolean occurrence (i,j) suppose the row reduction asks for a weighted exponential with coefficient w=χᵢ(J+L Vⱼ) using a common channel projection. Give the marked column coefficient t=χᵢ(λ+νDᵢⱼ) with fresh λ and ν and a fresh row point. The two functions may also have independent row points. Use the [column protocol](I0272-column-lookup.md) with weight 1+xw+x²t and table x e+δ. The target is the coefficient of x². Bind the other three coefficients before x. For the comparison model use the same weight on both keys. Bind the late vector by Akita before both poles. The paired numerator is (1+xw+x²t)(2z−a−b). Use a multilinear extension of the entire weight formed on the Boolean domain, keeping degree two at the paired leaf. It must be authenticated at the reduction endpoint.

For Q10 only U has coefficient w. Give U an independent constant marker weight for the forbidden count and use t on the remainder. On a shared table the weight sum at μ=−65536 is known on a valid input, namely the number of live rows plus x²λΣᵢχᵢ. Include this entry explicitly in both comparisons. The other 65536 entries fill a binary domain without doubling its size. Unequal weights still give a numerator affine in z.

## Recover the diagonal and the adjoint

Use the original [causal rectangle with its high diagonal](I0149-causal-reads.md). With T=2m₀, map a head g's high diagonal i=T−1−r to (G+⌊g/T⌋,r,g mod T), where G counts live heads, including any packed layers. This fits if the padded head count is at least G+⌈G/T⌉. At T=1024 the counts are 40+1≤64 and 448+1≤512. Other shapes must pay for whatever tail or extra domain they require. On the comparison shape this adds 20480 pairs to 20971520. The two row words plus that tail occupy 102400 slots of a freed 2²⁰-word address plane. Include the known dummy contributions or explicitly mask them in the fraction reduction.

At a leaf endpoint a linear combination of D and of the projected weight has one total coefficient on each D. Multiply this coefficient by the row mask on the Boolean coordinates. The resulting score weights are two triangular scans and a diagonal. A single sumcheck over channel, query and head suffices for their QK contraction. The value coefficient has the same scan structure, with no address. Authenticate the linear forms on Q,K,V, the offset and all short words. Keep the coefficients of corrections on actual Boolean rows until after taking their products.

## Scope and decision

[F1861–F1872](../Akita/MarkedMaximum.lean) prove the anchor, label and encoding arguments, two projection identities and counts. The live comparison shape gives at most 4/q in the ideal column and two-pole experiment at q=(2⁶⁴−59)². This excludes the application reduction, PCS, opening and noninteractive conversion. [The axiom audit](../../bench/akita-opening-chain/results/marked-maximum/axioms.log) covers the stated Lean results. Neither the lookup nor the anchor removes the quadratic number of causal pairs. Compare the increased weight work, live tail, storage and extra projection against I0276 on the same proof before drawing any conclusion on proving time.

[The transposed read](../Akita/MarkedRead.lean) applies the earlier F0696 with the identity reference and uᵢQᵢ formed before extending. F1877 combines the offset, values and scores. F1876 reduces the terminal key read to a pointwise diagonal and two suffixes. F1878 proves that the tail map is injective. See the [axiom checks](../../bench/akita-opening-chain/results/marked-read/axioms.log). At T=1024 the new two words per row plus one word per high diagonal replace ten address words per row. The ratio of live cells in just these terms is 1/4. It excludes the full rectangular source, which dominates the count.
