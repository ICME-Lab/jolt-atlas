---
id: I0415
from: [I0001, I0267, I0392, I0396, I0397, I0398, I0399, I0400, I0401, I0406, F1737, F2674, F2681, F2684, F2687, F2689, F2690, F2691, F2692, F2693, O0132, O0134, E02812, E02867, E02868, E02869, E02870, E02872, E02873, E02874]
keywords: [Gated DeltaNet, residual feedback, signed carry, quantization, exponent clock, weak gate, recurrence, Akita]
---

# Can the two range words for a rounded update also preserve a lost write?

[Preserving Updates](https://arxiv.org/html/2610.15709v1) discusses coherent errors in recurrent storage, and [LeapQuant](https://arxiv.org/html/2609.38166v1) uses windowed quantization and compensator tokens. There is related work on [sigma-delta quantization](https://math.umd.edu/~jjb/icassp.pdf) and [error feedback](https://proceedings.mlr.press/v97/karimireddy19a). Apply the idea to the scalar drive of each rank-one write in the [integer clock](I0399-delta-clock.md). This avoids rounding the whole state or representing a full residual matrix at every step.

Take the example [clock and lift](I0400-delta-lift.md) with key radius L=128, gate denominator 256, exponent window W=12, mantissa 32≤s≤64, T≤2²⁰, |V|≤4096, and normalized key and query norms at most one. These are proposed arithmetic assumptions for a shared operator of [the hybrid models](I0392-qwen-targets.md). Their feasibility and quality on those checkpoints are open.

## What the prover already has in a particular layout

For each integer numerator N and rounded quotient U with ties upward, let E=N−DU. Use B=32768 for the update divisor D=2³⁴s and B=2048 for the read divisor 2²⁶s. For both, D=16B²s. Carry out three typed lookups

    −8s ≤ h < 8s,    0 ≤ a < B,    0 ≤ E−B²h−Ba < B.

[F2762–F2763](../Akita/ClockCarry.lean) give exactly −D≤2E<D and a common dictionary of 25344 pairs (s,h) plus 32768 and 2048 unsigned digits. There are 60160 records before padding. Store h and a early for each channel, and form the last key virtually. As in I0400 require the independent signed quotient and source bounds. The presented digits imply a centered integer remainder congruent to the actual field expression. The independent quotient cap remains necessary. A different certificate with fewer early words needs its own comparison.

## Adding a predecessor

Initially use zero. Change just the next update numerator to include the previous feedback, define E from that changed numerator and keep the ordinary output query. For the update set H=B²h+Ba. The discarded fraction (E−H)/D lies in [0,2⁻²⁴). On a clock exponent jump j in [0,12] add H/2ʲ, otherwise zero. If the physical decay from the preceding write is α, this adds exactly α H/D_old to the new real-valued drive. Even a large jump requires no matrix multiplication. Every retained division is integral.

An alternative transports the sign of the last correction using the sign of the inner product of the old and new keys, choosing positive on a tie. Use the midpoint H+B/2 here, making both signs strictly interior. The discarded absolute fraction is at most 2⁻²⁵. A sign test takes one authenticated dot product per head, a Boolean and a reused 15-bit test. The bound on the integer dot product follows by Cauchy–Schwarz. Price that work separately. Sign alignment alone need not make the keys similar.

The two words used for feedback are linear in the early sources. F2770 shifts the projected read onto the predecessor with the successor coefficient. Use J=2^(12−j) or zero for an expired transition. For the floor version the term is 8J(32768h+a). The signed midpoint adds 4J inside the sign. A private transition coefficient still has to be tied to the true exponent increment, sign and fixed predecessor. All row and digit data must precede the relevant challenges. Bind a continuation across requests, including the two carry words and the previous key where needed.

## Keeping the earlier lift

The added drive w always satisfies −1/2≤w<1/2. At zero gate U remains zero. For β≥1/256 let m be the directional read from the full prefix, r the omitted part. The prefix induction in I0400 gives |r|≤1536. With |V|≤4096 the new |U+βm| is at most 5632β+1. Since β²≤β and 1≤256β,

    (5632β+1)² ≤ (5632²+11264+256)β ≤ 5760²β.

Consequently the causal lift, signed 24-bit quotient cap and induction budget for the 64-bit prime remain valid. F2769 proves this for any supplied w in the indicated interval. A proof of the new inference function must enforce its actual predecessor rule in addition to the bound.

[F2762–F2772](../Akita/ClockCarry.lean) and [axioms](../../bench/akita-opening-chain/results/clock-carry/axioms.log) check these arithmetic statements. The effect on quantization error depends on key geometry. Repeated small updates and direction changes are competing cases. The rule does not imply preservation of the model's reasoning.
