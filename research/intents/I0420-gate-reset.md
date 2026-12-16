---
id: I0420
from: [I0001, I0392, I0396, I0397, I0398, I0399, I0400, I0401, I0406, I0417, F2694, F2695, F2787, F2789, O0132, O0134, O0141, E02903, E02904, E02905, E02906, E02907, E02909, E02910, E02913, E02914]
keywords: [Qwen4-35B-A3B, Gated DeltaNet, gate projection, certified reset, state error, Q10, RMSNorm, recurrence, Akita]
---

# When can an entire recurrent head be evaluated without history?

Use both the learned coefficients and the integer arithmetic. Large decay logits alone would be an unreliable reason to skip a recurrent operation. The candidate [clock](I0399-delta-clock.md) explicitly expires writes more than W=12 exponents behind. Seek an exact certificate for all tokens, and independently bound the perturbation caused by this single change to the real recurrence.

## Constant test on the input coefficients

In [the Qwen4 mixer](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1364-L1385) there are four streams of 2048 components. Each has a [group RMS norm](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L71-L89), gain 1+w and a bounded gate. Before the projection let x be the normalized direction, with Σx²≤2048. In exact real arithmetic, for a fixed row a of the log-decay projection, check each stream once at registration

    144·2048 Σᵢ (aᵢ(1+wᵢ))² ≤ 1.

F2813 and F2814 give |p|≤1/12 for the projected mean of the four streams even when the mixing gates depend on all streams. F2813 also applies to a single stream with the stated energy bound. Adjust that bound for a different width.

The log-decay magnitude in [the reference](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L505-L507) is z=exp(A) log(1+exp(p+d)) with A=A_log and d=dt_bias. The write strength β comes from a different projection. Sufficient tests are

    A≥4.59 and d−1/12≥−1.342,   or   A≥4.3 and d−1/12≥0.

F2815–F2818 show z≥32 log(2), hence the incoming multiplier is at most 2⁻³². The argument uses rational inequalities, including exp(4.59)≥97 and log(1.26)≥0.23. It uses no empirical distribution of p.

## The exact integer specialization

For a separate sufficient test, all directly rounded Q10 coefficients of a can be zero. This is equivalent to −1≤2048aᵢ<1 with ties up. The dot product is then zero on every integer input. Bind the original constants, rounding procedure and gate rule to the registration. One possible clock rounds F·z/log(2) to integer ticks at any positive integer F. A public table or a saturated increment must be verified to imply the same expiration. Merely exceeding the threshold on sampled real inputs is insufficient.

F2819 and F2823 give a jump of at least 13 exponents whatever the preceding remainder. With W=12 no earlier write is live. In [the innovation policy](I0417-delta-innovation.md) the exact computation reduces to

    Uₜ = gVₜ,
    Yₜ = RN((Qₜᵀ Kₜ) bₜ gVₜ / (JL²)).

F2822 factors the read. The common Dₜ cancels before division. With L=128, J=256 and g=2ʲ, 0≤j≤10, the remaining shift is 22−j. There is one same-position dot product and one multiplier shared over the value channels. The history, log gate, clock, past state reads and rounded innovation relation can disappear from that head when nothing else consumes them. Keep β=b/J, normalized Q and K, V, the final rounding and all output operations. A paired value head can still need the shared Q/K and a full history. An incoming cache must obey the same lifecycle and a skipped state must have no independent output claim. This calculation does not drop the local causal convolution.

## Isolation of real state error

Take the original real inputs, clock rate z at every step, same keys and drives, ‖k‖≤1 and β in [0,1]. For one value channel the reset write has norm at most V when the absolute input value is bounded by V. Differences under the same drive are nonexpansive by F2695. F2820–F2821 bound the state error at every step from zero by V/(2³²−1). In particular the bound is independent of context length. This comparison removes the entire incoming contribution from the real head. The integer computation has other sources of error.

For the [scaled query](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L376-L380) of norm at most 1/√128, F2824 gives the same bound on the norm of the 128-vector read. For two read vectors x,y with RMS denominators A,B and the same ε>0, F2825 uses

    ‖x−y‖²−AB‖x/A−y/B‖² = n(A−B)²(1+ε/(AB)).

Thus normalization amplifies by at most 1/√(AB)≤1/√ε. The [configured sigmoid and ε=10⁻⁶](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) and the [actual order of operations](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L101-L109) give at most 1000 times the maximum absolute output gain for a fixed gate, by F2826. A SiLU output gate needs a separate bound. Nothing here bounds later projections, a different generated token or differences from BF16 operation rounding.

[Lean](../Akita/GateReset.lean) and [axiom checks](../../bench/akita-opening-chain/results/gate-reset/axioms.log) separate the algebraic and analytic steps from reading and interpreting the checkpoint. The gains, shapes, input-energy invariant, table correctness and typed relations must be verified for any concrete registration.
