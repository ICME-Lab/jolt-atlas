---
id: I0672
from: [I0001, I0057, I0129, I0435, I0481, I0658, I0661, I0665, I0666, I0667, I0669, F0059, F0060, F2959, F2962, F3287, F3288, F4523, F4559, F4566, F4582, O0358, E00054, E00055, E04753, E04755]
keywords: [integer attention, delayed rounding, per-term floor, shared carry, dyadic probe, low-bit signature, zero-sum projection]
---

# Which columns can share the entire difference between two rounding rules?

[Micic's integer inference study](https://huggingface.co/blog/nmicic/int-llm-exact-inference) reports a [separate comparison of attention rounding](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/RESULTS.md). An optimized engine can match its specified integer arithmetic exactly. Moving a floor after the sum can change that arithmetic. Our [earlier design](I0435-common-mass.md) preferred one rounding, with a possible [further delay through the next projection](I0481-virtual-value.md).

For a weighted value column w, an integer row x and divisor D>0 consider the gap

    C(w,x) = floor(Σᵢ xᵢwᵢ/D) − Σᵢ floor(xᵢwᵢ/D).

Two columns with equal gaps need only one shared correction to preserve the original floor semantics. A projection whose coefficients sum to zero within that group can avoid that correction altogether. If a nonlinearity consumes the two vectors separately, equality of the gaps alone does not ensure equal outputs.

For D=2ᵇ, do tests on just two live coordinates with two power-of-two weights classify equality for every signed row? Compare the bit recovery idea behind [F0059](../Akita/Parity.lean) and the [finite forward tests](I0667-finite-moves.md). The carry itself need not have low difference degree. Include signed values, a column with a single nonzero residue, and rows whose total must be fixed.

## Result

[F4603–F4607](../Akita/CarryProbes.lean) analyze the two-coordinate probes. If an integer has nonzero remainder modulo D=2ᵇ, repeated doubling gives a last nonzero remainder D/2 before shift b. For each pair of live coefficients, the last row and column with a carry in the b by b probe table identify these pivots. Against the pivot the carry is the top bit of the other remainder. All those bits reconstruct both residues. If one of the pair is zero modulo D the table is identically zero.

[F4608–F4615](../Akita/SharedCarry.lean) give the column classification. Two columns have the same gap on every nonnegative row of mass at most D iff

- they have identical residues in every coordinate, or
- each column separately has at most one nonzero residue.

Thus this same classification decides equality for all signed rows. The positive direction needs only D>0. For total mass fixed to M≥D a shared coordinate with value zero modulo D can absorb spare mass and the test stays exact. Without this extra condition, at D=M=4 the columns (1,1) and (3,3) give identical gaps on all allowed rows even though the mass-two input (1,1) separates them.

The gap equals floor(Σᵢ((xᵢwᵢ) mod D)/D). At a projection with coefficients pⱼ the total gap of a class is therefore one representative gap times Σⱼpⱼ within the class. When that sum vanishes one can change where the floor is evaluated without changing the projected result. For a general projection an authenticated correction is needed. If a value column is derived from hidden inputs, its residues must be proved or guaranteed by the registered map. Agreement of static model coefficients alone need not survive an intervening rounding.

This classifies identical corrections. It does not exclude other linear dependencies between distinct corrections. Changing the chosen arithmetic across the entire system remains a separate quality decision.
