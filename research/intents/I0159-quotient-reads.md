---
id: I0159
from: [I0001, I0103, I0117, I0149, I0150, I0153, I0158, F0406, F0407, F0409, F0414, F0783, O0017, O0022]
keywords: [causal attention, quotient planes, batched openings, BATT, sumcheck, plane projection, delayed modular reduction, small values]
---

# Can two fixed reads replace all quotient planes inside the attention sumcheck?

[O0022](../observations/O0022-key-fold.md) measured about 12 seconds for the read reduction at 1,024 positions. The signed quotient planes participate only in the centered gap equation and the denominator of the weighted lookup. There is no square, high correction, normalization or rotary term on these planes. The raw query and key planes have different constraints.

## Existing reductions

[FlashProve BATT](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/iop/batt.h#L52-L56) uses row contractions for separate column points. Its weight claims, masks and output reduction have their own protocol. [Jolt's batched openings](https://jolt.a16zcrypto.com/how/optimizations/batched-openings.html) keep the ordered evaluations at the Akita boundary. [The small-value method](https://eprint.iacr.org/2025/1117) motivates keeping the source signed until the last read. The low-digit [projection in I0117](I0117-low-projection.md) already proves the needed affine commutation. Reuse all existing challenges, messages and proofs. The question is how long the short source suffices without a folded extension table per plane.

## Inside a layer

Let xᵢ(c) be signed quotient plane i at the channel and time index c. [The two reads](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) have coefficients uᵢ a(c) and vᵢ b(c), where the plane weights contain their independent transcript challenges. All are fixed before the common-point reduction. Put U(c)=Σᵢ uᵢ xᵢ(c) and V(c)=Σᵢ vᵢ xᵢ(c). For any prefix of bound coordinates, including a trial value for the current round, linearity gives

    Σᵢ xᵢ(c) (uᵢ a(c) + vᵢ b(c)) = U(c) a(c) + V(c) b(c).

Bind the two projected tables and the two existing coefficient vectors through the time and channel rounds. This changes the number of table pairs processed from P(N−1) to 2(N−1) per layer for P=T/16 planes and N=128T cells per plane. It does not shorten the communication. No part of this argument applies to the energy term x² on other planes.

## Return to individual values

The projections have a kernel. For example the four short words (4,−2,−2,1) give zero at both (2/3,1/3) and (1/3,2/3) over the rationals. No verifier may accept just the two projected values in place of its other claims. After all coordinates are known, use the equality vector of the terminal point to evaluate every original plane again in its old position. The words also remain available for the Akita opening.

Use [the signed reduction](../Akita/KeyFold.lean) per coordinate on both passes. With 64-bit canonical weights, signed 16-bit words and up to 131,072 summands, even the full read has magnitude below 2⁹⁶. At height 1,024 the two projected tables per layer occupy 117,440,512 bytes over 28 layers. The old layout retained 469,762,048 bytes for the first extension tables after three bindings. Charge both complete scans, the late equality vector, projection workspace and the coexistence of all other tables. Measure the whole process separately from these counts.

[QuotientReads.lean](../Akita/QuotientReads.lean) gives the low-bit evaluation order, prefix and terminal identities, counterexample and integer bounds. Compare actual sumcheck messages including at 0 and 1, individual terminal claims and all published files with [the implementation before this change](../observations/O0022-key-fold.md).

## Result

F0784–F0791 justify the contraction, revisit, limits and cost counts. [O0023](../observations/O0023-quotient-reads.md) records the comparison for all eight cases, with the largest gain on the full-height instances. The quotient planes are only one contribution to the last read. [I0160](I0160-channel-cut.md) asks whether to change the other linear terms at a different point.
