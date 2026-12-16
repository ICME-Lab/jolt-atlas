---
id: I0418
from: [I0184, I0242, I0406, I0411, I0412, I0413, F1108, F2742, O0137, O0142, E02846, E02885, E02893, E02895, E02896]
keywords: [rotary embedding, attention score, causal Gram matrix, determinant, joint quantization, activation calibration, constant shift]
---

# Can a shared phase table be ranked by its entire causal score operator?

A [smaller product error](../observations/O0137-grid-phase.md) failed to predict [lower logit KL](../observations/O0142-grid-attention.md). The phase and the learned gains enter the score twice. A query gain matters through its interactions with key gains. A reciprocal scaling of the two sides can preserve the exact product despite large individual errors. Related constructions include [OmniQuant](https://arxiv.org/pdf/2308.13137#page=6) and [paired channels in QServe](https://arxiv.org/html/2405.04532v1#S4.SS2). Apply such scaling after the input-dependent normalization in this setting.

## The complete triangle in linear time per frequency

For an array R with two columns x and y, let cᵢⱼ=xᵢxⱼ+yᵢyⱼ and sᵢⱼ=yᵢxⱼ−xᵢyⱼ. No unit norm is assumed. Write a,b for query gains and u,v for key gains. By F2794 the coefficient matrix for normalized inputs before the last two integer rounds is

    [  au cᵢⱼ    av sᵢⱼ ]
    [ −bu sᵢⱼ    bv cᵢⱼ ].

The [worst-case score bound](I0184-score-bounds.md) studies its operator norm. For average coefficient error sum the squared Frobenius differences over i≥j. Given R and another phase T, put H=RᵀT. The two cross sums are

    C(R,T) = Σ_{i≥j} cᵢⱼ(R)cᵢⱼ(T)
           = (‖H‖²_F + Σᵢ ‖Rᵢ‖² ‖Tᵢ‖²)/2,
    S(R,T) = Σ_{i≥j} sᵢⱼ(R)sᵢⱼ(T) = det H.

The products of the two skew kernels are symmetric and vanish on the diagonal. Each of the other products has a double-counted diagonal in the sum of upper and lower triangles. F2795–F2797 prove the contractions. With shared phases only the gain products vary by layer. For an exact product d and a candidate D in common physical units the squared loss is d²C(R,R)−2dD C(R,T)+D²C(T,T) on a diagonal cell, and likewise with S otherwise.

For a fixed opposite gain vector and phase table each gain has cost A z²−2Bz+constant with A≥0. When A>0 round B/A and constrain to the box. If A=0 the affected score atoms vanish, giving B=0. Try reciprocal scales and alternate these conditional fits. Keep earlier choices on ties. Such a search can get stuck. An exact minimum of the [one-sided rank-one fit](I0412-product-grid.md) does not extend to this distinct loss without an argument. Count final-division shift widths after the changed representation.

## Removing assumptions about the inputs

F2798 works with any keys and query. Stack the actual and candidate key at each visible position and put the negative candidate query after the reference query. Then the dot product is exactly the score error, including final rounding if the realized values include it. For row query z and stacked keys kⱼ,

    Σⱼ wⱼ (zᵀkⱼ)² = zᵀ(Σⱼ wⱼ kⱼ kⱼᵀ)z.

For row-independent column weights update the Gram matrix once per position. Track also Σ wⱼ kⱼ and Σ wⱼ. A constant error within a row disappears on subtracting the maximum or in real Softmax. F2799 removes its weighted mean term, for nonnegative weights with positive sum. Arbitrary Softmax weights depend on the row and need their own computation. A full stacked Gram includes cross-frequency effects, which would vanish only under suitable moment assumptions.

[Proofs](../Akita/PhaseGram.lean) and [axiom checks](../../bench/akita-opening-chain/results/phase-gram/axioms.log) concern deterministic identities. They do not imply any ordering by next-token loss or task accuracy. On architectures with partial rotary embedding treat unrotated coordinates separately. A different sparse attention mask also changes the contraction and needs an explicit argument.
