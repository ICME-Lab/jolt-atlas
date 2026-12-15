---
id: I0295
from: [I0001, I0069, I0220, I0294, F2047, F2049, F2050, F2051, E02389, E02390, E02393, E02395, E02396]
keywords: [transposed multiplication, Cauchy matrix, public subproduct tree, middle product, remainder, Karatsuba, reciprocal terminal]
---

# How much of the high-axis computation survives between lookups?

In [the Cauchy contraction](I0294-cauchy-terminal.md) the high points are fixed once the integer alphabet and layout are specified. A pole can be moved into the polynomial with one shift. Use a form of the [transposed algorithms of Bostan, Lecerf and Schost](https://cs.uwaterloo.ca/~eschost/publications/p33-bostan.pdf) and [scaled remainders](https://cr.yp.to/arith/scaledmod-20040820.pdf). Prove the decoding by a single functional in the quotient ring. Compare the arithmetic with a batched direct scan on the same rectangles.

## One sequence for the root

Let αᵢ be the m>0 high points, including repeats if useful for padding. Take

    P_T(X) = ∏_{i∈T} (X−αᵢ),     P=P_all,
    Λ(g) = [X^{m−1}](g mod P),    Lⱼ=Λ(Xʲ).

Set L₀ through L_{m−2} to zero and L_{m−1} to one. Subsequent entries satisfy

    L_{m+k} = −Σ_{j<m} Pⱼ L_{j+k}.

These are the coefficients of the inverse of the reversed monic polynomial after the initial zero run. For fast setup use precision doubling of that power series or retain the direct recurrence for small shapes. All constants are in the base field for the integer dictionaries. For each input polynomial f of degree n take

    U(k) = Σ_{j=0}ⁿ fⱼ L_{j+k},    0≤k<m.

The m+n constants and the public product tree are reusable across numerator, denominator, poles and requests with the same public layout. An input of degree m still needs only m root outputs.

## Send the parent array downwards

The invariant on a subset T is

    U_T(k) = Λ(f Xᵏ P_{complement of T}),    0≤k<|T|.

Let B be the sibling in its parent. Sum (P_B)ⱼ times the parent entry k+j. Always k+j<|T|+|B|. The leading coefficient of P_B is one. At a singleton i the product f P_{all except i} differs from f(αᵢ) P_{all except i} by a multiple of P. The latter polynomial has degree at most m−1 with coefficient f(αᵢ) in degree m−1. This is valid at zero, on repeated points and when f vanishes. No interpolation divided by a derivative is needed.

## Price both algorithms

A transposed product computes Σⱼ aⱼv_{k+j}. For 2h terms take a,b to be the two coefficient halves and x,y,z the overlapping input slices of length 2h−1 at offsets 0,h,2h. Compute a(x+y), b(y+z) and (b−a)y as smaller transposed products. Adding the third result to the first and subtracting it from the second gives both output halves. The same three-way recurrence as ordinary Karatsuba counts multiplications. A crossover to direct small products can reduce additions.

For comparison, on an arithmetic progression in the prime field use the norm of the extension denominator. In the [current basis](../../bench/akita-opening-chain/research/qwen-fold/range.metal) with the square of the generator equal to two this norm is x²−2y². Advance by the constant second difference 2h². With a fixed low weight advance the weighted conjugate by the constant first difference as well. Use one batch inverse over the norms and the same live support as the polynomial calculation.

[F2056–F2065](../Akita/DualEvaluation.lean) and the [axiom checks](../../bench/akita-opening-chain/results/dual-evaluation/axioms.log) cover the linear functionals, recurrence, leaf, coefficient span, transposed split and direct recurrences. Count the setup, additions, inverses and products separately. Saving products while adding enough memory traffic or additions could lose time.
