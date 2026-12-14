---
id: I0188
from: [I0001, I0103, I0150, I0157, I0159, I0168, I0170, I0174, I0183, F0406, F0784, F0794, F0905, F0906, F0910, F0912, F0917, F1093, F1101, O0021, O0031, O0033, O0039, O0044]
keywords: [sparse high words, tiled layout, tensor permutation, time axis, channel axis, bitmap, Akita, residual differences, sumcheck, HiCOO]
---

# Can a time and channel permutation recover unused high-word slots?

[O0031](../observations/O0031-channel-slots.md) has 1,040,486 high words in 12,758 time vectors of length 1,024 on p1001. A single large activation anywhere in the sequence keeps that entire channel alive. [HiCOO](https://sc18.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap511.html) groups sparse tensors into blocks. [ALTO](https://arxiv.org/abs/2102.10245) encodes tensor coordinates into one adaptive linear order. Here the two axes each carry an algebraic linear form. The same physical representation also has to supply the [high difference test](I0168-channel-slots.md), the [scale words](I0170-reciprocals.md) and any [high slacks](I0183-slack-carries.md).

Let a plane have T positions and C channels, both powers of two. Choose q = 2ᵏ ≤ min(T,C), with L = T/q. The cell t = aL+b, c = dq+e occupies slot s = dq+a and lane i = eL+b. Each possible slot holds T words. The directory still has C bits. All k values are chosen before the first challenge. An occupied plane can specify its k in four bits. Use the same k for every neighboring residual input so the physical differences remain pointwise. Keep all forbidden entries and the reserved planes separate. No correctness condition requires an optimal k.

For one original term with coefficient B(t)A(c), a terminal lane point has low weights u(b) and high weights v(e). The coefficient at the physical slot s is

    (Σ_b u(b) B(aL+b)) (Σ_e v(e) A(dq+e)).

A verifier can evaluate the two factors independently. A prover can first contract the high words with the channel weights for each b, then switch to a contraction with u when the b coordinates have been drawn. The switch is at a different round for each k. The common slot draw still has to follow the lane reduction. Calculate the cost of forming these contractions, including any loss of reuse across planes that share B.

Check the occupancy and the number of extra difference slots against the eight archived high lists. Count inverse coordinates and compare fixed and adaptive choices. Consider retaining the current catalogs to handle larger supports separately from changing the catalog width for a smaller live allocation. A compact layout with higher verifier work is a different tradeoff from the [public matrix change](../observations/O0044-verifier-peaks.md).

F1164–F1169 prove the coordinate inverse and both projections. [O0046](../observations/O0046-slot-axes.md) measures when a permutation alone changes occupancy. See [the formal statements](../Akita/SlotAxes.lean) and [the axiom audit](../../bench/akita-opening-chain/results/slot-axes/axioms.log).
