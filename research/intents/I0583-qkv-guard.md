---
id: I0583
from: [I0001, I0053, I0078, I0119, I0145, I0147, I0148, I0154, I0196, I0272, I0324, I0338, I0437, I0443, I0456, I0523, I0559, I0561, I0562, I0575, I0577, I0578, I0580, I0581, I0582, F0058, F0160, F0431, F3018, F3020, F3023, F3880, F3882, F3883, F3885, F3886, F3889, F3890, F3893, O0276, O0279, O0281, E04078, E04087, E04093, E04098, E04099, E04101, E04102]
keywords: [QKV rounding, shared alphabet, causal gap, unit guard, signed lift, column shifts, diagonal gain, cubic channel, common model point, Akita]
---

# Can the three raw attention projections use the same dictionary and model point?

The [connected statement](I0559-connected-claim.md) still has to establish every rounded Q,K,V before any head operation. The [shared rows](I0582-complement-rows.md) cover Gate, Up, Down, O and vocabulary. Extend that interface to all 737 main model tiles. The questions of binding the normalized H, the rounded Y and the head operations remain independent.

## Reuse the same admissible keys

For a layer, position and output index write A=Σⱼ HⱼWⱼ with the [restored logical weights](I0523-folded-prefix.md). The Q10 output is Y=floor((A+32768)/65536). Use the ordinary attention alphabet of width N=m·65536 where m is one or two. Form the virtual address

    g=m(A+32768−65536Y).

Give these positions the same type as undisplaced gaps in the [joint lookup](I0580-joint-column.md) and unit weight. At any g the ordinary label f(g)+z e(g) contributes no z². Retain its lower coefficients, including those at zero. The integer meaning of the address need not be specified outside the dictionary for an invalid witness. Membership and the unit guard enforce the constraint for any values of the labels. A wrong address cannot be hidden by a normal occurrence colliding with it except under the stated column and pole error bounds. All occurrence counts must stay below the characteristic. A separate two-pole product on small remainders can compete with these extra fraction leaves.

Assume the actual registered direction and norm constraints imply |A|≤2⁴⁴, and derive an independent bound |Y|≤2⁴⁶ for each possible witness. With these hypotheses the address equals an integer in [0,N) if and only if Y is correct, including ties of either sign. A legal key at m=2 must then be even. The [h10 envelopes](../../bench/akita-opening-chain/results/folded-prefix/weights.csv) on the pinned checkpoint are much tighter. The honest rounded maximum does not bound an adversarial Y. Without a lift, Y=(1−p)/2 passes at A=0. Include actual extracted bounds or an independent proof.

## Reach the model terminal

Put every complete 1024-row stripe of each Q,K,V tile at the same low coordinates as a hidden stripe, with the shared descent challenges of I0582. The type is public, the weight is constant, and the address has one projection through A and one direct read of the corresponding Y. Its time direction p includes all chunk multipliers. At this point h is the earlier common row direction. For a short stored matrix Mᵢⱼ and a public input diagonal Dⱼ with Wᵢⱼ=MᵢⱼDⱼ, the matrix part is

    m Σᵢ hᵢ Σⱼ Mᵢⱼ Dⱼ (Σₜ pₜ Hₜⱼ).

Account separately for 32768m times the sum of the active weights and for −65536m times the projected Y. Add the matrix part to the linear Gate family. There is no new projected right operand, even when the Q tile count differs from the KV count. Charge 28×4096 new live occurrences per input position. A common tile arrangement permits sharing a direction, while different chunk coefficients can force distinct time contractions. The address families may also use a lookup tree separate from the gaps.

## Keep one channel evaluation on H

After the model row r is drawn let Uⱼ=Σₜ pₜHₜⱼ and Rⱼ=Σᵢ rᵢMᵢⱼ. One can first form DⱼUⱼ and use an ordinary quadratic. That leaves the H query with direction qⱼDⱼ at the channel point q. Even a single shifted column can make this distinct from H(q). Another exact choice restores W fully and charges signed corrections to the original matrix values before opening them.

Alternatively sum DⱼUⱼRⱼ with the cubic message of [I0581](I0581-tile-stars.md). Fold the three factors separately. The terminal is D(q)U(q)R(q), with a public D(q), the original H query and the short matrix read. It costs at most one extra extension element and one additional possible root in each of ten common channel rounds. When D=1+Δ, only lines with a changing adjustment need the cubic coefficient. Interpolation can spread a sparse adjustment. Include all folds and the extra products. A public diagonal with zeros is valid. A nonseparable cell-dependent scale generally needs additional rounds or another representation.

Every matrix and all shifts must be fixed at registration and linked to the declared model. At each repeated layer and head the earlier Y and H readings still have to refer to their exact positions and committed sources. Head gains, phases, RMS and raw token choices are outside this reduction.

[F3897–F3903](../Akita/QKVGuard.lean) and the [axiom audit](../../bench/akita-opening-chain/results/qkv-guard/axioms.log) check honest scaled membership, its converse, the unbounded alias, the neutral member, the endpoint transpose, the ambiguity and the constant-line simplification.

The [original code audit](../observations/O0282-qkv-guard.md) finds 29762 shifted columns, including one for Gate. These scales are sparse enough to matter for exact 16-bit storage. The 12-bit QKV case changes tens of millions of entries if it relies on new input shifts. Compare arithmetic changes at an actual Akita schedule boundary and keep the original logical values as the reference.
