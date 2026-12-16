---
id: I0483
from: [I0399, I0400, I0417, I0424, I0467, I0472, I0473, I0475, I0482, F2674, F2695, F2863, F2864, F2865, F2866, F2867, F2868, F2869, F2870, F2871, F2872, F2873, F3258, F3293, F3294, F3295, F3296, O0196, E03429, E03430, E03438]
keywords: [Gated DeltaNet, weak quotient, causal induction, first disagreement, scaled innovation, energy bound, clock, history window, Akita]
---

# Does the weak quotient argument permit feedback through an entire request?

The [constant prime](I0482-prime-innovation.md) depends on an upper bound on the current numerator. An unverified previous quotient might not even be an integer. Using it to obtain that bound would be circular. Separate the two inductions.

## Bound the mathematical execution

Consider a single value channel. Use D=2147483893 and Mᵢ=2²³ sᵢ with 257≤sᵢ≤511. Work in refined units, with gain g. Denote the effective gate by b here, meaning 2²³ times the gate code divided by D. Put a equal to the clock ratio. With full prefix x, deletion r at the current time and scaled keys and queries k,q of norm at most one, define exact numerator integers

    mᵢ = Mᵢ (g vᵢ − kᵢᵀ(aᵢxᵢ−rᵢ₊₁))
    uᵢ = D floor((mᵢ+1073741946)/D)/Mᵢ
    xᵢ₊₁ = aᵢxᵢ + kᵢ bᵢ uᵢ
    lᵢ = Mᵢ qᵢᵀ(xᵢ₊₁−rᵢ₊₁).

F3295 explains the integer implementation of these inputs by summing live contributions. At a nonempty cutoff the deleted terms come from an earlier completed prefix at its original clock multiplied by its clock ratio to the current one. At an empty deletion the factor is zero. The full x does not appear in the proof packet.

Start x,r and the exposure S at zero. Use |v|≤4096, g≥1, 0≤b≤1 and Sᵢ₊₁=aᵢ²Sᵢ+bᵢ. Require g²(1+aᵢ²Sᵢ)≤2²⁰ and g²Sᵢ≤2²⁰. For each attenuation factor in [0,1] and T tokens, Tg²≤2²⁰ suffices since Sᵢ≤i. The more general [band condition](I0417-delta-innovation.md) can be useful for long histories.

Use the [comparison invariant](I0424-window-envelope.md) with allowance A=4800000·257/(512s). F2871–F2873 give the required bounds on A and on a deleted earlier prefix. With no exponent jump the same old writes are deleted and their scale simply decays. At a jump the previous allowance times a is at most half the next allowance. F3297 gives the innovation error at most 1/2 since M≥D. F3298 propagates the unexpired comparison using exactly this real-valued error and F3299 proves

    |mᵢ|, |lᵢ| ≤ 6400000·2³².

These conclusions assume the genuine algebraic trajectory and the stated deletion and exposure properties. They require no inequality on proposed proof outputs.

## Then recover the reported rows

Index the proof stages in dependency order, with all U orbits for a time preceding the Y orbits that use them. Each earlier decoded value enters through its entire recombination v+65536t. In the field recurrence, equality with the mathematical prefix specializes the next numerator to the corresponding true m or l. This is required only under equality on all preceding stages. Biases and residual tests must already be tied to the same row. Even a purported suffix with large field representatives cannot affect this implication.

F3300 uses the current orbit of an embedded short product and F3293–F3294, then inducts to equality of every recombined code in the base field. The true integer representative is the one in the mathematical execution. A full protocol must establish the implication from the actual reduction, the input and metadata checks, and the existence and alignment of all root certificates using the [checkpoint argument](I0473-weak-checkpoint.md). F3300 is conditional on these algebraic hypotheses. It gives no transcript security bound.

See [ScaledWindow](../Akita/ScaledWindow.lean) and the [axiom checks](../../bench/akita-opening-chain/results/scaled-window/axioms.log). Test any alternative source width against the assumed correction and short-product budgets.
