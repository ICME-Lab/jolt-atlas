---
id: I0516
from: [I0001, I0050, I0075, I0076, I0147, I0161, I0168, I0189, I0190, I0192, I0461, I0471, I0472, I0473, I0475, I0491, I0492, I0501, I0504, I0505, I0507, I0509, I0513, I0515, F0047, F0152, F0156, F3240, F3242, F3244, F3245, F3248, F3249, F3390, F3404, F3405, F3406, F3407, F3408, F3409, F3410, F3424, F3468, F3469, O0031, O0216, O0217, O0223, O0226, E03349, E03539, E03630, E03631, E03632, E03633, E03634]
keywords: [centered filter, half sign, time lanes, parity, energy, implicit high range, weak opening, signed representative, channel slots]
---

# Can the filter absorb every high-word range check?

The [channel commitment](I0168-channel-slots.md) checks each high word and an overlapping family of differences separately. The [previous filter](I0504-block-filter.md) still assumed bounded high words. Instead bind each full matrix R=L+65536H over the base field with the same public scatter throughout. Use signed low sources and sparse time vectors for the high corrections. All checks and every subsequent operation using these values must refer to R. The encoding need not be unique. A split-dependent activation or a proof that uses L instead of R breaks this argument.

## Center arbitrary signed values

For m lanes j, give each source row i a fresh b-bit symbol with bits fᵢᵤ. Bind one pⱼ per lane before drawing the symbols. Use pⱼ equal to the parity of the sum of that column for honest inputs. Check the integer responses |Zᵤⱼ|≤K=2²⁶−1 through the field identity

    2 Zᵤⱼ = Σᵢ (2 fᵢᵤ−1) Rᵢⱼ − pⱼ.

In odd characteristic the right side divided by two is the old subset sum minus a single offset (ΣRᵢⱼ+pⱼ)/2 fixed before the bits. A sign per row may also be fixed before the bits and folded into R. In the two-answer subtraction, the offset cancels and the difference is a unit on at least one slot. Even an arbitrary prebound p gives the [original representative guarantee](I0504-block-filter.md), with conditional bad-source probability at most 2⁻ᵇ. At b=128 and m=128 the [late join](I0507-channel-join.md) still adds 8/Q at extension cardinality Q under its hypotheses. Other failures and interactions with the opening require separate analysis.

At a fixed lane point contract the parity to p, the answers to Zᵤ and the sources to Rᵢ. Write W=Σwᵤ for the sum of the fresh slot weights. Check

    2 Σᵤ wᵤ Zᵤ + Wp = Σᵢ (2 Σᵤ wᵤ fᵢᵤ − W) Rᵢ.

The correction requires a common subtraction from each row weight. Use the final bucket of the first chunk for the total needed in each lane. If time is the low axis, each X lane contains entire channel vectors. Then ΣRᵢⱼ mod 2 equals ΣRᵢⱼ² mod 2, giving the bit from prebound row energies without another message. This uses their honest values only for completeness. Any public zero padding needs the same binding as the real sites. A zeroed initial run must have an independent check or be supplied by [an authenticated computation](I0515-prefix-energy.md).

## Costs and failure handling

For fixed integer inputs, let Vⱼ=ΣRᵢⱼ². By [F0047](../Akita/Signs.lean), the union bound for an honest overflow is

    min(1, 2b Σⱼ exp(−(2K+1)²/(2Vⱼ))).

Zero columns can be omitted. This uses |pⱼ|≤1 and |Z|≥K+1. It applies to independent uniform bits per row, sharing them across lanes. For the uncentered signed subset control one can condition on all subset bits and use threshold K+1 with the full energy as a conservative bound. In the independent sign experiment its unconditional variance is Vⱼ/2. The centered version has variance Vⱼ/4. Keep an exact fallback for honest overflow. Repeated attempts require a separate accounting. A deterministic seeded test does not sample the whole ideal experiment.

The [energy lift](I0505-energy-guard.md) now uses 2K<2²⁷ on X directly. Apply the same loose bound to Y for the [guarded quotient](I0508-guarded-update.md). An alternative at q=65437 uses a weak certificate on Y. Align L and H on complete coefficient words with the same short multiplier α. By [F3242](../Akita/PackedDivision.lean), the recomposed short product bound becomes B=65537·1108343775. The inequality 102·2⁴⁰+65437 B<P still holds. Thus given the verified numerator and residual one obtains integer divisibility with no separate preliminary filter on Y. Each unused coefficient, padding constraint, common multiplier and checkpoint hypothesis must be established for the chosen physical opening. Recombining arbitrary independent weak certificates is insufficient.

[F3470–F3475](../Akita/CenteredLanes.lean) check parity, response existence, extraction, counting, projection and the wider weak-product allowance. [Axiom results](../../bench/akita-opening-chain/results/centered-lanes/axioms.log). Inspect the [time and channel comparison](../observations/O0227-centered-lanes.md). Time lanes require putting time bits first in the join or another authenticated change of point. The arithmetic tests include neither cost.

On [complete committed rows](../observations/O0232-centered-normalization.md), a stage permutation suffices in the measured cases. All high words can be tested implicitly as part of the recomposed value for this normalization relation. A later consumer of a canonical split needs a separate argument.
