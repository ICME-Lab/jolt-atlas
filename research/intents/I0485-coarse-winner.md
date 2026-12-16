---
id: I0485
from: [I0001, I0085, I0127, I0131, I0133, I0204, I0257, I0281, I0305, I0405, I0478, O0059, O0121, E03441, E03442]
keywords: [greedy decoding, vocabulary projection, signed gap, row norm, coarse input, exact winner, tie break, sparse correction]
---

# Can an inexact projection certify every winner of the original model?

The [Q10 head](I0085-greedy.md) can need [29 bits for an ordinary gap](../observations/O0121-head-images.md). The [representative cover](I0204-folded-cover.md) transfers such tests between positions. Instead use a coarse input for each position, including an isolated one. Preserve the exact original logits at the proposed winner and at every exception. The coarse input is merely a certificate. It has no numerical role in the inference rule.

For a normalized y, let aᵢ=Wᵢ·y and w be the proposed winner. For the first maximum after Q10 rounding use

    Tᵢ = 1024 floor((a_w+512)/1024) + 511 − 1024 [i<w].

For unrounded integer logits use Tᵢ=a_w−[i<w]. Check a_w directly. Choose s>0, any integer u and e≥0 with ‖y−su‖²≤s²e². Use registered upper bounds Rᵢ²≥‖Wᵢ‖² with Rᵢ≥0. Check

    0 ≤ floor(Tᵢ/s) − e Rᵢ − Wᵢ·u < 65536

on ordinary entries. A nonnegative value proves aᵢ≤Tᵢ by Cauchy. A high overflow needs a different encoding but poses no risk of a wrong maximum if proved nonnegative. An underflow can require the exact comparison. Always permit the original direct proof. This question concerns the cost of establishing these claims, including the model products for the exceptional pairs. No restriction on the honest prompt is introduced.

## What the witness would contain

F3301 gives the scalar implication. F3302 lifts the integer squared error when a 1024-wide auxiliary input has signed 12-bit coordinates, 1≤s≤2048 and |yⱼ|≤505680. This requires an authenticated bound on u. A signed range table for u costs one test per input coordinate. Authenticate e and the threshold, including the sign of e, and check the error inequality on the lifted integer. For the [registered Q10 head](../observations/O0121-head-images.md) s, e and Rᵢ each fit 12 unsigned bits on the proposed grid. Compute the two threshold quotients from the exact winner in wider arithmetic.

Let Lᵢ be any cap no larger than floor(Tᵢ/s)−eRᵢ. Use the virtual word

    rᵢ = Lᵢ − Wᵢ·u − aᵢ′

with a public displacement aᵢ′, zero off a list fixed before the range proof. Apply the same 16-bit test everywhere. Enforce one value per index, a valid sign and magnitude, and |Lᵢ|, |aᵢ′|≤2³². Use one positive displacement for a high overflow when it suffices. For negative displacements check the exact inequality on the original score. F3303 lifts the field identity. F3304 and F3305 combine the two signs and recover the original smallest-ID choice, using the exact winning score and correct strict prefix. A common Lᵢ also works across multiple positions when every individual upper bound holds. E03449 and E03450 propose a tighter directional cap.

## Sparse read order

At the [measured exception count](../observations/O0197-coarse-winner.md), check a list of exact edges, containing every negative displacement, using two range words per exact gap or explicit signed scores. Check every claimed winner as well. Sample edge weights after fixing the list, inputs, scores and words. Reduce the weighted products over edge and channel indices. The two terminal values are views of W and y at the same channel point. Each has row weights given by summing the edge-point coefficients at repeated indices.

F3306 folds either view with another row read at a distinct channel point. Combine the W side with the [row-first embedding](I0099-row-first.md) after binding both claims. At the vocabulary row point, the two weights on each tile become channel coefficients. Batch the ordinary dense projection only after the row proof has fixed its terminal claims. Send the y side into the [state reduction](I0204-folded-cover.md). This is an algebraic option. Further work includes binding these terminal values to the particular Akita proofs, sizing touched blocks, accounting for the extra W and y contractions, and charging the ordinary range tree and tail proof.

See [CoarseWinner](../Akita/CoarseWinner.lean) and [axioms](../../bench/akita-opening-chain/results/coarse-winner/axioms.log).
