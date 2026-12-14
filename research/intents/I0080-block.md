---
id: I0080
from: [I0006, I0007, I0029, I0030, I0052, I0058, I0078, I0079, F0069, F0165, F0168]
keywords: [Qwen3, tiled matrix products, attention, grouped-query attention, Akita opening, RoPE]
---

# Can seven matrices and attention reduce to one weight point and one digit point?

See the [first-layer experimental conditions](../../specs/akita-qwen-fold.md). When only the last position is output, compute two Q tiles for that position and K,V for the R distinct IDs in the entire prefix. Publishing K,Q for normalization and positional rotation means only their four low digits are needed. V retains the quotient and remainder in 10 digits. The required (14R+8)·1,024 cells amount to 1,413,120 cells at R=98, fitting in 2²¹.

## Shared rows and distinct reads

Register square tiles of side 1,024 in the order Q×2, K, V, O×2, gate×3, up×3, down×3, zero. Use the low 7 variables of row coordinate r for channels within a head. Write W(t,i,j) for the weight at tile t, row i and column j. Multiply each input by the coefficient for its matrix output and, for K,V only, also contract at the ID point. Given the resulting X(t,j), check the product Σₜⱼ (Σᵢ eq(r,i) W(t,i,j)) X(t,j). Since O and down split their inputs, tiles contributing to the same output share a coefficient. Sum the products before rounding once. See [distributivity and a counterexample for the wrong order](../Akita/Tiled.lean).

Compute scores using K rotated at each position. Within each head, sum the exponential weights on V by ID. Mix the reads from two Q heads into one V head with distinct coefficients before passing them to the six high digits of V. To batch equations with different variables, use 12 coefficients for the matrices, 16 for the numerators and one each for range and width. Overlap the 14 weight rounds with the digit rounds. For terminal digit point u, open the weights in the order u[0..10], r, u[10..14].

## Costs and limitations

See [measured communication](../../bench/akita-opening-chain/results/qwen3-fold/summary.csv). At R=98 the digit commitment takes 256 bytes, the reduction 3,056 and the opening 71,661, totaling 74,973 bytes. Adding 245,760 bytes of auxiliary values for rounded Q,K, integer AV numerators, O, gate, up and down brings the total to 320,733 bytes. The final output takes another 4,096. All verification material occupies 688,704 bytes. The verifier computes 2,097,152 QK products, normalization, positional rotation, lookups and residuals. Auxiliary widths are experimental settings.

We changed a low bit of an auxiliary value at each of seven sites separately, drew fresh challenges and regenerated the reduction with the correct weights and digits. All seven cases failed at the terminal check even when downstream inputs were identical. A reduction against a general malicious prover remains necessary. A proof for all layers cannot simply chain 28 of these final-position computations because subsequent layers also use past states.
