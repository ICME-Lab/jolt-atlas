---
id: I0650
from: [I0001, I0432, I0530, I0583, I0617, I0646, I0648, O0323, O0325, O0351, E04639]
keywords: [Qwen3-4B-Instruct-2507, QKV, power of two, Cauchy bound, high word, packed column, energy, half-up rounding]
---

# Can all three attention projections fit a single word after one rounding?

Use the [4B replay](../observations/O0351-integer-four.md) as an exact control. Split a signed high digit at B=65536. Count the affected output columns over time and price the [old column selection](I0617-selected-channels.md) before considering a change to inference. Compare to an integer predictor K=⌊(W+B/2)/B⌋ at registration. Recoding Y to Z=Y−KH preserves the original remainder if the weight is recoded to W−BK. Charge the separate linear term and check the resulting high digits. Also measure the span over time. A history-dependent center must itself be bound, range checked and included in the logical read.

For a second family change the integer function. Keep k=1024, energy at most J=2686977279 and the input H. For each folded real weight row w pick the smallest e≥0 such that

    W = floor(w·2^(16−e) + 1/2)
    −32768 ≤ Wᵢ < 32768
    J Σ Wᵢ² < (B·32768−B/2)².

Use Z=⌊(WH+B/2)/B⌋ in the trace, Y=2^e Z for all consumers. The projection address stays the ordinary remainder and W needs no restored input shifts. The strict bound implies |Z|≤32767 under either sign. Test per-row and common per-128-output head variants before using held errors. In each head choose the maximum required exponent. Recheck the conditions at that power.

The cost of e depends on where the multiplication can move. With a single factor per head the squared norm multiplies by one constant after summation, and V can apply the factor after mixing. With channel factors the energy sum acquires diagonal coefficients. Check the actual degree and model-point compatibility before assuming equal proof costs. Include rounding drift, signed rotations, gap and Gate tails and the full tied logits. Neither variant changes the response length or the policy being checked.
