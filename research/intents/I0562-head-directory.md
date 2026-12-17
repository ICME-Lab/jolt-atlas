---
id: I0562
from: [I0001, I0419, I0425, I0457, I0474, I0523, I0537, I0543, I0545, I0558, I0559, I0561, F2810, F2811, F2880, F3122, F3250, F3251, O0189, O0235, O0258, O0260, E02898, E03944, E03945]
keywords: [Qwen3-0.6B, shaped divisor, head projection, directory, Gram matrix, integer lift, floor square root, rotation]
---

# Do registered Q/K heads stay inside the shaped divisor directory?

The [provisional chain](I0559-connected-claim.md) uses a floor square root times 128 followed by an upward shift on the [I0419 grid](I0419-root-grid.md) at z≥65536. The specified high branch in that earlier argument would switch to a direct divisor at z>2147450881. The [actual evaluator](../../bench/akita-opening-chain/research/grid-aligned/aligned.py) shapes every z≥65536. Assess whether any legitimate direction can exceed that upper endpoint before reusing the proof.

For one head form G=WWᵀ with all folded [projection shifts](I0523-folded-prefix.md) restored to integer W. The earlier [FFN square bound](I0457-ffn-gram.md) with unit weights and the [head Gram argument](I0474-raw-head.md) bound the squared operator norm by the minimum of ceil√ΣG² and maxᵢ Σⱼ|Gᵢⱼ|. Use ‖H‖≤L. With C one such squared bound and Y=RN(WH/65536), take U=ceil(√(L²C)/65536)+6. Then z≤128 floor√(32U²+4295). All scalar comparisons can be done before the request.

Check each 128-channel block and gain, not just the mean head. Retain small-z direct handling and all lift conditions. An actual failure of a sufficient bound needs a more precise argument or an explicit compatible fallback.

## Two range memberships for the energy

Take S=‖Y‖², h=floor√(32S+4295) and z=128h. For each root bin [l,r) of [I0419](I0419-root-grid.md), register the half-open endpoints

    λ = max(0,floor((l²−4295+31)/32))
    μ = floor((r²−4295+31)/32).

For the interior l≥512. Here r≤2²⁴ and r−l≤512, so D=μ−λ≤2²⁹. Discard empty bins. For 65≤h<512 take the direct divisor z and bin [h,h+1). Its energy width is at most 32. Require exactly 0≤x=S−λ<D. Two classes suffice.

- For D<65536 use x and D−1−x as two virtual 16-bit residuals.
- Otherwise take C=min(65536,floor((D−65536)/4095)) and T=D−65536−4095C. Require (u,v) in [0,4096)×{0,1} and x−Cu−Tv in [0,65536). [The translated intervals](I0545-direction-cover.md) cover all and only the desired values. The two limbs of the pair are used in one tuple lookup but remain two distinct operands. No downstream arithmetic may depend on their choice in an overlap.

The shift-seven control in I0419 uses six 16-bit checks on the two unscaled square distances. The transferred interval needs two per head row. A directory row must bind the case, divisor data, λ and the complementary limit or C,T. Reading more columns and multiplying by witness values changes the reduction. Include the direct branch's different output residuals, all 128 signed numerator and division checks, shared labels, lookup weights, openings and type selection. This only addresses the energy and the upper cutoff. The maximum-address bound in attention is a different question.

[F3785–F3794](../Akita/HeadDirectory.lean) and the [axiom audit](../../bench/akita-opening-chain/results/head-directory/axioms.log) compose the registered Gram-square bound with the Q10 round and directory, give the residue reduction and prove both integer and field implications for the two bin sizes.

[O0262](../observations/O0262-head-directory.md) clears the high branch on all three registrations and checks the complete 180,416-row directory, including the true direct branch. The old coordinate bounds exceeded the directory on 111 heads per grid.
