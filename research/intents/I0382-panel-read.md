---
id: I0382
from: [I0170, I0211, I0212, I0222, I0239, I0266, I0298, I0380, I0381, F0029, F0943, F0946, F0947, F2603, F2604, F2606, F2607, F2608, F2610, O0036, O0120, E02727, E02732, E02733]
keywords: [rank-one projection, tensor product, Freivalds, extension field, adjoint, late reading, independent masks]
---

# How little of the terminal tile must be computed?

Use the [independent masks from the Q10 normalization argument](I0170-reciprocals.md) after binding the [two responses](I0380-panel-product.md). Take a field embedding of the coefficient field K into a mask field F of order q. Draw independent uniform u and v on the row and token lanes. Write u(x) and v(y) for dot products with the embedded coefficient vectors in the [two bases](I0381-panel-tensor.md).

## Exact terminal

Let w be the weight response, y the input and output response, a the original row challenges, e the row basis, and h the channel count. The rank-one reading of the tensor equation is

    Σₖ u(wₖ) v(y.inputₖ) = Σᵢ Σₗ u(aᵢ eₗ) v(y.outputᵢₗ).

Multiplication by aᵢ is public. In a power basis its adjoint on u is a sum of signed shifts, using exactly the support of aᵢ. Both sides now require only ordinary scalar readings of the digit-composed responses and a single dot product. After the responses are bound, a fixed false tensor equation survives with probability at most 2/q by [F0946](../Akita/Reciprocals.lean). The proof needs independent masks. F0947 shows why setting them equal can hide an entire antisymmetric discrepancy.

This does not assume every branch is exact. For a fraction p of outer transcripts passing the exact equations, when all other tests are exact and only the tensor check is replaced, total acceptance is at most p+(1−p)2/q. A bound for dishonest commitment openings, sampling and noninteractive transformations must be added separately. If the two responses are allowed to change after seeing the masks, the fixed-residual argument no longer applies.

## Work on one dense projection

For divisible n rows, m tokens and widths s,t, computing the tensor product side directly requires hst base-field products. The separated side takes h(s+t+1) scalar multiplications with masks or projected values, generally over an extension. The output side costs n(t+1) plus producing the public weights. With the [Q10 gate and up dimensions](../../bench/akita-opening-chain/results/orbit-prices/inputs.csv) n=6144, h=m=1024, s=t=128, those three counts are 16,777,216, 263,168 and 792,576. Only the last two are required by the separated equation. The full tensor method also has its own output cost.

The decoded responses comprise 1,048,576 coefficients in this example. The original sources total 13,631,488. These counts describe a hypothetical layout. They do not show that the Akita planner selects it or that the proof is cheaper than the existing shared opening. A remaining opportunity is to absorb the new readings into the next proof of the folded digits.

See [F2611–F2615](../Akita/PanelRead.lean) and [axiom inspection](../../bench/akita-opening-chain/results/panel-read/axioms.log).
