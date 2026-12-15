---
id: I0306
from: [I0001, I0018, I0038, I0111, I0119, I0234, I0253, I0265, I0296, I0297, I0300, I0303, I0304, I0305, F2126, F2128, F2129, F2131, F2145, E02404, E02440, E02448, E02454, E02455, E02457]
keywords: [digit convolution, public input, negacyclic shift, Akita, aligned inner image, output plane, interval coloring, variable radix]
---

# Can one image generate all input digits of a known product?

The [direct factorization](I0303-derived-commitment.md) permits a different image per input digit and occupied block. The radix structure of low-bit products suggests a different factorization. Use the polynomial variable of the actual inner map to advance the digit index. Keep a fixed block layout and the ordinary outer transformation. The signed output must occupy one inner digit, or the new decomposition must itself have a certified linear expression. Changing the log commitment bound alone does not ensure this.

## One stride in the ring

Let W have d weight digits and the known input have e digits in the same radix B. Write wᵢⱼₐ and uⱼᵦ for their signed digits. Let D=sR be the physical ring dimension with Xᴰ=−1 and put Y=Xˢ. In one position place s rows at different residues i in [0,s). Independently in each position p and feature j form

    Vₚⱼ = Σᵢ Xⁱ Σₐ wₚᵢⱼₐ Yᵃ,       Uⱼ = Σᵦ uⱼᵦ Yᵇ.

For d+e−1≤R no term crosses D. The integer coefficient of X^(i+sh) in Σⱼ Vₚⱼ Uⱼ is

    zₚᵢₕ = Σⱼ Σₐ₊ᵦ₌ₕ wₚᵢⱼₐ uⱼᵦ.

Evaluation of z at B along the h axis gives exactly the intended product for the row. The ring multiplication implements many independent short products at the same time. If the evaluation point for this axis is a vector of multilinear challenges, one must still check the fixed radix decoding weights. They factor across the bits as (1,B^(2^k)). A single value at a different point cannot stand in for the radix evaluation.

For the aligned linear inner map A register one image Tⱼ=A(V[:,j]) per occupied feature and block. The full image is Σⱼ Uⱼ Tⱼ. This needs one public polynomial multiplication, or e signed scalar shifts, per image. The [two-state terminal](I0304-carry-mask.md) can contract the multiplication. For a fixed layout in which all e input digits are active in each of the same blocks, this replaces e separately stored images by one. Account for filling the R lanes, all blocks, dynamic image bytes, evaluations of T, computing z and proving statements about it. Compare to a direct opening of W, which may already serve many different products.

A public matrix evaluation can take this form even when actual activations remain hidden. For example a known equality mask has one or more field components per feature. Express a representative of each component in small digits and use the same bases V for all components, recomposing over the field at the end. Their additional length and the time at which the coefficients become known can change the result completely. A true activation whose value the verifier cannot recover needs another argument.

## Assigning a weight across a complete interval

Suppose each input digit has absolute value at most c>0. For a signed output cap M one copy can safely accept N=⌊M/c⌋ signed units. Consider a particular row. Expand each signed weight digit into units with the same sign. One unit beginning at a occupies a slot at each h in [a,a+e). In particular it must stay in the same copy when the input polynomial moves it by different powers of Y.

Sort units by a and let H be the largest overlap at any h. For k,N positive use slot number i modulo kN and take its quotient by N as the copy. Each active set is a contiguous interval of at most H indices. Thus k copies suffice exactly when H≤kN for this unit capacity rule. Every row can choose its own assignment. Across rows take the maximum k, with zeros where needed. The decoder sums all copies. The previous independent per-degree counts could have a lower total storage requirement because they did not preserve this shift relation.

For the [Q10 vocabulary](../../bench/akita-opening-chain/results/head-images/planes.csv) at B=11, d=3 and e=6, all eight degrees fit in one copy under the independent box. The largest overlap is 5638 and the capacity is 6553. In contrast the uniform envelope needs more than one copy. Neither the choice of B nor the selected catalog is implied by the integer function.

## Limits

If d+e−1>R, powers of Y fold with a sign. A product equal to Yᴿ and the constant minus one have identical residues yet distinct integer evaluations for B positive. A different decoder, congruence or interval bound would need an independent argument. A displaced activation, post-decomposition carry, incompatible setup, or a scale that changes within the action can likewise break the identity.

[Theorems F2152–F2160](../Akita/DigitAxis.lean) and [axiom checks](../../bench/akita-opening-chain/results/digit-axis/axioms.log) cover the strided action, interpretation over the integers, capacity of the unit allocation and wrap example. These results do not choose a secure schedule or prove that the combined commitment and its evaluation are binding for a full application.
