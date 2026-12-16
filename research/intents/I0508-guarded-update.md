---
id: I0508
from: [I0001, I0147, I0161, I0468, I0471, I0478, I0479, I0480, I0481, I0492, I0501, I0503, I0504, I0505, I0507, F3197, F3275, F3277, F3338, F3392, F3406, F3410, F3414, F3424, O0195, O0215, O0216, O0217, E03577, E03578, E03584, E03586, E03587]
keywords: [guarded update, virtual V/O, arbitrary denominator, state bound, energy, integer lift, residual stream, normalization]
---

# Does the last virtual projection need an independent divisibility test?

At D=2⁴⁰ the [ordered filter](I0503-ordered-filter.md) uses a cap that depends on the worst registered direction and allowed change of the public high part. It can work even if the next state has no independent bound. Reconsider the case where several consecutive normalizations already require energies on every state.

## Recover the states before proving the update

Fix signed physical sources for X and X′ and the normalized Y in the same application checkpoint. Apply the [block experiment](I0504-block-filter.md) once at K=62947326 to their low parts. Outside its error event every coordinate admits magnitude ≤125894652. With |H|≤127 for each high correction in units of 65536, the recomposed integers have magnitude below 2²⁷. The bound is available before proving any of the calculations between these states. Require that every source really was fixed before support. See the [delayed application join](I0507-channel-join.md).

Lift the two full energies already checked by the original rules, then apply the [sparse guard](I0505-energy-guard.md) to the edge. It certifies |X|,|X′|≤2²³ and |X′−X|≤2²³−1. Use authentic incoming states, normalization, model and attention weights to derive a true numerator N at each output and a cap C. Verify a genuine remainder 0≤r<D, for example via the [guarded pair](I0480-guarded-pair.md), and the field equation

    N + floor(D/2) − r = D (X′−X) mod P.

By [F3426–F3428](../Akita/GuardedUpdate.lean) the integer step follows when C+floor(D/2)+D(2²³−1)<P. The cap may vary by layer and channel. The [largest registered bound](../observations/O0215-ordered-filter.md) of 7043664809836937216 leaves a margin of 2179707776773652421. Both proofs use the same remainder, numerator and denominator as before. Here the added application check for divisibility is unnecessary. This implication needs the original public or otherwise certified energies, high guards, selected signed endpoints and previous computations. A modular square alone gives no such result.

## Also recover the normalizer's Y

For 1≤q≤2²⁴ the preliminary |Y|<2²⁷ already suffices when |N|≤q(32·196608+48). By F3429, an ordinary remainder and the modular relation force Y=floor((N+floor(q/2))/q). This includes powers of two and precisely chosen denominators for different rows. The bound on N is independent of Y. It can follow from an input error budget as in [I0501](I0501-norm-history.md). If the numerator uses the physical split, still certify its canonical form before relying on it. A projection that selects an arbitrary representation of a state cannot decide a model branch.

[Checked dependencies](../../bench/akita-opening-chain/results/guarded-update/axioms.log) cover the arithmetic implications. A full argument also requires the transcript order, filter and subsequent checks under the same binding. An exact fallback on a failed short response covers the same fixed request. Compare multiple widths on the [identical isolated outputs](../observations/O0219-guarded-update.md).
