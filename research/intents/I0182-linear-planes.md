---
id: I0182
from: [I0001, I0099, I0117, I0119, I0150, I0156, I0159, I0160, I0165, I0168, I0171, I0174, I0175, I0178, I0180, I0181, F0534, F0734, F0784, F0785, F0787, F0788, F0853, F0976, O0023, O0042]
keywords: [Akita, terminal evaluation, linear form, sumcheck, attention, Qwen3-0.6B, scale read, multilinear packing]
---

# Can the two existing packing coordinates also verify the linear part of the attention terminal?

[O0042](../observations/O0042-qa-terminal.md) identifies a linear suffix of every array of planes. [FlashProve BATT](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/iop/batt.h#L9-L56) contracts linear claims over shared rows. [Jolt's batching discussion](https://jolt.a16zcrypto.com/how/optimizations/batched-openings.html) distinguishes the native grouped Akita opening from earlier sumcheck reductions. [I0159](I0159-quotient-reads.md) used two projections to save work, explicitly retaining the terminal values. [I0181](I0181-chunked-residues.md) moves a linear table read through a high axis. Can we do the same here without changing any catalog or trusting those earlier projections?

## Keep the original nonlinear input

Send the 24 low Q/K values per layer used by [the normalization proof](I0165-norm-rows.md). Keep their squares and delayed scale reads intact. For every other plane write its full value as v + h, where h is already bound by the high correction protocol. Move the known a h into the original equation. Include the coefficients of the signed quotient planes and all the rotation terms. The missing scalar is then L = Σ a v. Send L before the two high draws. The scale target can still be false and must still be checked.

## Bind the other planes at the same point

All boundaries are multiples of four. Keep the existing Akita polynomial order. With a two-bit address b within a group j, prove

    L = Σⱼ Σ_b aⱼ(b) vⱼ(b).

Run two rounds of the ordinary quadratic sumcheck on b. Each round includes all linear groups, with no extra per-group mixing. At the new high point u send one vⱼ(u) for each such group and finish against the public aⱼ(u). Project the 24 supplied low values of each layer at the same u and insert the six resulting claims at the original locations. The opening point has the identical shape as before. The k-th high coin must be fresh after the k-th message. Do not accept a point or projected scalar chosen by the prover.

For a false raw tuple fixed before both challenges one group has nonzero Boolean discrepancy. Use F0976 on its high coordinates. If the tuple is true but L is false, charge the two adaptive quadratic rounds. Keep the authentication of terminal evaluations and the rest of the instance outside this comparison. Check a wrong early scalar, a wrong raw row, projected values and proof encodings, and cross-check old and new terminal arithmetic on full requests.

At the largest height predict 672 raw values, one L, four round elements and 1,120 linear values. The previous message has 5,152 elements. The arithmetic difference is 53,680 bytes. Measure the size of the randomized Akita proof separately. Account for verifier work and actual public fields even if the final read needs no extra point.

## Conditional result

[LinearPlanes.lean](../Akita/LinearPlanes.lean) derives the ordered projection and the two degree-two messages. F1087 gives 4/q for either kind of false claim, assuming genuine terminal values and two ideal uniform draws. If a raw tuple is false at the start, that event alone costs at most 2/q. Otherwise the two adaptive rounds for a false scalar cost at most 4/q. F1088 exhibits why fixing the raw entries before the high coordinates matters. F1089 predicts differences of 33,520, 37,552 and 53,680 arithmetic bytes. See [the checked axioms](../../bench/akita-opening-chain/results/linear-planes/axioms.log).
