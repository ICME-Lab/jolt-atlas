---
id: I0436
from: [I0001, I0150, I0180, I0216, I0286, I0289, I0327, I0426, I0432, I0434, I0435, F0058, F0666, F1039, F1041, F1044, F1048, F2006, F2893, F2898, F2957, F2959, F2962, F2965, E03029, E03030, E03031, E03032, E03033, E03034]
keywords: [virtual remainder, threshold slack, fixed mass, signed digits, predecessor, missing address, projected lookup, Akita]
---

# Can one early polynomial also eliminate the mass advice?

Use [I0435](I0435-common-mass.md) at R=2²⁰ and K=1. Keep Q,K,V, the output projection matrix and the final projected output public for this stage. Compare the [public residual approach](I0434-sink-proof.md) only after accounting for the changed arithmetic and output boundary. The target here is one early signed Akita polynomial, one late histogram and a proof checking every output word. It would still need separate model linkage.

## Integer lift

For one head and query let gⱼ=c−sⱼ, eⱼ=e(gⱼ) and fⱼ=f(gⱼ), the predecessor label with the sentinel at zero. Write Z=Σ eⱼ and Y=Σ fⱼ. Keep only c as two signed 16-bit components defining one field element. Binding does not certify an extracted coefficient's range. Instead, require each true field gap in [0,2¹⁷) and use the score-spread argument of [I0435](I0435-common-mass.md). This gives an integer shift and all its true addresses.

Check both virtual words d=R−Z and b=Y−R−1 in [0,65536). The [integer table](../../bench/akita-opening-chain/results/common-layout/steps.csv) satisfies 1911(f−e−1)≤e at every address for g26. Hence d+b≤n+547 with n live keys. The 1024-key limit is 1571, and the maximum at 4096 is 4643. F2966 proves this sufficiency and F2967 lifts the inequalities when the row sums lie in [0,2³³]. A public check on the table and n gives these bounds independently of the claimed shifts once gap membership holds.

Write N for the unrounded numerator after the Q12 projection and o for its signed integer output. Only the high half h of the 32-bit remainder has to be bound. Define

    l = N + 2³¹ − 2³² o − 65536 h.

The other two virtual range inputs are h and l. F2968 verifies the rounded output from those two tests and the [proved limits](I0435-common-mass.md). A grand product can check all the words against one public histogram fixed with the early commitment. Sum counts over the exact active list and deterministic padding. Compare at two independent shifts and include both tree reductions. Reject zero factors. A histogram supplied as 65536 unsigned 32-bit counts costs 262144 bytes. A private version would need further proof.

## The terminal asks for both exponent columns

Use one paired range domain per layer, with (l,h) as children. Use (d,b) for a separate row domain, padded with zero leaves at absent heads. The ranges are exact even on zero and at the largest valid remainder. For any low-axis coordinate t the projection contribution is

    (1−t)(N + 2³¹ − 2³² o) + (t − 65536(1−t)) h.

For each layer's output direction first contract the output matrix into the requested value direction. Call the resulting projected key value vⱼ and use V for the same projection on the diagonal. For this head the projected numerator is R V + Σ eⱼ(vⱼ−V). This identity uses the diagonal correction directly and holds without disclosing d. The auxiliary slack contribution at weight w and coordinate a is

    w((1−a)R − a(R+1)) + Σⱼ (−w(1−a)eⱼ + wa fⱼ).

F2969–F2970 derive both formulas without division. Each layer can have its own point, and combining layer and slack claims requires fresh coefficients once the endpoints are fixed. Let T be the resulting combined terminal after subtracting the public terms. Let H denote the linear form on the early upper words with the displayed high coefficients. The remaining obligation is the single diagonal sum

    T − H = Σ (W₀ e + W₁ f).

Here W₀ includes the row-weighted centered value and the negative slack weight. W₁ is the positive slack weight, identical for all keys in that row. The shift c also appears in the terminal of the fraction tree for each gap block. Use the [interval contractions](I0433-sink-slots.md) to read the public scores and values. Recover the implied read of c from that terminal. After all endpoints are bound, combine their claims on the early source with H by a fresh random projection and a linear sumcheck. Each high-word layer has a separable coefficient. The row coefficients for c require only prefix sums and the diagonal transfers, so their evaluation need not enumerate all pairs.

## Omit the separate unit direction

The [existing paired-slack argument](I0180-slack-weights.md) used cancellation of the value difference when the address variables equal one half. Here use only the predecessor direction. All shifts and hence all offending addresses must already be fixed before the final row challenges. For a single missing gap, take its fiber with repeated occurrences. The sum of the 19-bit equality polynomials of the corresponding rows at the all-half point is the fiber size times 2⁻¹⁹. F2971–F2972 give nonvanishing for positive cardinality below the characteristic and loss ≤19/q on uniform independent row coins in a field of order q. Budget the possible zero side coordinate and outer coefficient separately. This assumes fresh random coordinates across the full last level. Deterministic sibling selection would require another analysis.

Before drawing s, bind the two cross totals A=Σ W₀ f and B=Σ W₁ e. Use the [reverse fold](I0426-unit-columns.md) W₀+sW₁ and a single late histogram C. Test

    Σₓ Cₓ (s e(x)+f(x)) = A + s(T−H) + s² B.

A wrong diagonal sum cannot disappear except at up to two roots. For a missing key whose predecessor sum survived, F2973 bounds cancellation with the already fixed W₀ by the same conservative 2/q. Then sample two poles after the commitment to C, use the same weighted occurrences and charge the conditional discrepancy cost of [I0286](I0286-affine-lookup.md). The prover can reveal a scalar claim for H before s and authenticate it jointly with the shift reads. No observed small histogram coefficient can substitute for this order of binding. This is a conditional algebraic argument. The risk of the surrounding reductions, computational assumptions and Fiat–Shamir conversion are separate.

## Layout

F2974 counts one upper word per layer, output and position and two signed words per head and position for c. Reserve 28 planes for the upper words and one plane for 512×1024 shift pairs. This fits one 25-variable source at T=1024. The 28 output trees and the one padded slack tree together need 59768832 range leaves, compared with 2²⁶ in a single enclosing tree. A 20-variable signed polynomial holds the eight limbs per gap of the late table using the fixed coordinates of [I0434](I0434-sink-proof.md). Test the actual joint schedule and the separate cost of the high-word reduction.

[Lean identities](../Akita/VirtualMass.lean) and [axiom inspection](../../bench/akita-opening-chain/results/virtual-mass/axioms.log) cover the local implications and the fixed-fiber argument.
