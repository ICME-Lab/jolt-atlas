---
id: I0391
from: [I0001, I0010, I0170, I0242, I0298, I0312, I0382, I0383, I0385, I0386, I0387, I0390, O0131, F0534, F0945, F1605, F2091, F2207, F2616, F2617, F2635, F2640, F2642, E02760, E02761]
keywords: [Frobenius, inner product argument, constant coefficient, adjacent folds, signed response, negacyclic, adjoint, recursive compression]
---

# Can a short twist reduce to another instance of the same dot product?

The [one-symbol comparison](../observations/O0131-twisted-prices.md) loses at large channel widths. The number of positions in the ring limits the number of blocks per short symbol. Consider a sequence of small reductions. Compare the [recursive inner-product argument](https://web.stanford.edu/~buenz/pubs/bulletproofs.pdf#page=12), the [trace pairing of Akita §2.5](https://opencryptology.org/2026/1983/text) and the [dual reading used for RoPE](I0242-rotated-read.md).

## Pair the short weight response with a dense query

Fix W and X in the negacyclic ring with constant coefficient ct. Write d=D+1, wᵢ and xᵢ for the d blocks of each vector and σ for the signed permutation of [I0383](I0383-twisted-channels.md). Reduce the scalar v=ct(Σᵢ ⟨wᵢ,xᵢ⟩). The brackets use ordinary ring products without reversal. The following steps use fresh independent challenges.

1. Fix 2d−1 lag words q with ct(qᴅ)=v. Where the full middle word is already prescribed, use it.
2. Draw a short c for the weights and an unrestricted a for the mask. Set

       z = Σᵢ σⁱ(c wᵢ),      y = Σᵢ σⁱ(a xᵢ)
       v′ = ct(σᴰ(a) Σₗ σˡ(c) qₗ).

3. The new claim is ct(⟨z,y⟩)=v′. Repartition z,y according to the next axis or check them at the terminal.

For honest lags this follows from [F2651–F2652](../Akita/TwistPairing.lean). Inside the functional apply σ^(D−i) to the entire product z·σⁱ(a xᵢ). Then σᴰ(a) factors out and the other terms give the twisted read of F2617. The dense multiplier never acts on the low-bit source. There is no reciprocal and no need for a ring inverse of a random word. A new step requires a full ring mask even if the original one used scalar coefficients.

## Fixed sources and conditional error

A wrong scalar forces a wrong middle word. For a fixed lag error, price the short-challenge failure using [I0385](I0385-short-kernel-grid.md). On every other c the discrepancy is a nonzero ring element. The signed shifts of its constant coefficient recover every coordinate. An independent uniform a therefore loses at most 1/|F| over the coefficient field F. This remains true for a nonzero zero divisor. F2653–F2655 verify the scalar implication, second draw and addition of the two losses. A uniform word can be obtained by choosing σᴰ(a) directly in the signed reverse power basis and undoing its permutation.

For F extending the prime field, extend the signed permutation by fixing the coefficients of F. This is generally different from a p-th power on F. Keep c and all W on the base side. The short challenge only multiplies the error by base words. A nonzero component of the middle error in any fixed base-field basis of F therefore supplies the original base lag experiment. Use a fresh dense mask over F for the last scalar test. Recursive error, registration and the binding of a nonpublic X need their own justification.

The terminal response from the known model can be computed without trusting any intermediate. Each extra level still raises the energy and may change the required short-kernel bound. [Cyclo](https://research.aalto.fi/fi/publications/cyclo-lightweight-lattice-based-folding-viapartial-range-checks/) addresses additive growth with a different accumulator design. No norm refresh is assumed here. Compare ordinary independent selectors and powers at the same loss before choosing a schedule.

See [F2651–F2655](../Akita/TwistPairing.lean) and [axiom inspection](../../bench/akita-opening-chain/results/twist-pairing/axioms.log).
