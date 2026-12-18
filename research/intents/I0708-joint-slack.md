---
id: I0708
from: [I0001, I0525, I0620, I0703, I0704, I0705, I0706, F1749, F4228, F4234, F4755, F5117, F5129, F5141, F5150, F5154, F5159, F5164, F5165, F5166, E05022, E05023, E05024, E05036]
keywords: [joint slack, adjacent maxima, diagonal strip, affine decoder, shared function, range words, normalization]
---

# Can both score signs share three ordinary words?

[The four-word construction](I0706-pooled-guard.md) represents the two nonnegative slacks e=−G(h,d) and g=G(k,d−1)−1 independently. Revisit [the score window](I0525-score-window.md) and [the cost of hidden moments](I0620-direction-slack.md). If h and k are both the canonical nearest choices, the two maxima should confine e+g to a narrow interval even though the individual values vary widely. Requiring these choices only for completeness could simplify the verifier.

Seek a three-word decoder whose entire image is safe for [F5165](../Akita/CeilingPacket.lean), covers the canonical region including both ends, and uses as few fixed functions of a word as possible. Identify precisely which lower bounds need full coverage of a region, which use actual rows, and which depend on a particular dictionary.

## Coverage

For h and k maximizing the scores at d and d−1, their two supporting lines give

    D(h) ≤ 1+e+g ≤ D(k),   D(z)=8192²+‖z‖².

[The two chords](../Akita/JointWindow.lean) give 133953643≤e+g≤134482844 throughout 109222≤d≤3340646626. Here the upper slack estimate of [F5154](../Akita/CeilingEnergy.lean) is used on h. For k, its positive score is at most 268431361, so ‖k‖²−‖k‖₁≤8192²+2457. Applying the integer chord at 256 bounds ‖k‖₁ by 262660.

A coarse word s encodes 0≤m≤3620 and −8≤t≤8. The other words v,w are independent lows.

    s = 32768+17(m−1810)+15t
    A = 36992m+65280 max(t,0)
    B = 36992(3620−m)+65280 max(−t,0)
    e = A+v
    g = B+w

The key is A−B=4352(s−32768). Store just A(s). Recover t from the centered residue of 8(s−32768) modulo 17. Assign unused addresses the positive part of the difference for A and its negative part in magnitude for B. [F5185–F5187](../Akita/SlantWord.lean) show safety everywhere.

If e≤g, choose m=⌊e/36992⌋, v=e−36992m and t≤0. The residual for g lies between 5612 and 571804. The eight overlapping steps of size 65280 with a 65536-wide low reach through 587775. [F5188–F5189](../Akita/SlantCover.lean) apply [F1749](../Akita/IntervalStride.lean) and reflect the construction when e>g.

## Projected outputs

[F5190–F5192](../Akita/JointPacket.lean) preserve the outputs of the full field checks under the original setup and optimum hypotheses. The new verifier never needs a nearest test for k. An old packet may need a different predecessor to obtain the three-word representation. The sharp guarantee of [I0707](I0707-ceiling-loss.md) still applies, including its equality examples.

There are three rather than four word positions for the score signs, plus one fixed function call per row. The coordinate positions stay at 3072 and the group guard still costs two words per group. This counts arithmetic range positions only. It does not establish a reduction in prover time, proof bytes or verifier work. Distinguish any lower bound for an independent pair decoder from a bound for protocols changing the representation or the score equations.
