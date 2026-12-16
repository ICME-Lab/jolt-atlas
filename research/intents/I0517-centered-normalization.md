---
id: I0517
from: [I0001, I0147, I0168, I0192, I0216, I0432, I0505, I0507, I0508, I0509, I0513, I0515, I0516, F1588, F3197, F3410, F3424, F3429, F3471, F3473, F3474, O0223, O0226, O0227, E03639, E03640, E03641]
keywords: [complete normalization, Akita, signed source, time permutation, centered projection, XOR, high scatter, integer lift, RMSNorm]
---

# Can one physical permutation put the expensive first position back into the proof?

The [prefix analysis](I0515-prefix-energy.md) suggested handling a short initial orbit separately. Its first energy lands at the same time address in every stage. The [centered experiment](I0516-centered-lanes.md) needs small energy per lane for reliable honest completion. Redistribute time addresses across stages while retaining a regular opening. Test the [isolated comparison](../../specs/akita-centered-normalization.md) before assuming any model-wide gain.

## Keep whole histories

Use 57 stages s from 0, channels j from 0 to 1023, T the next power of two for the input count with minimum 64. Store chronological position t at τ=t XOR s. Apply the same map to S, X, Y, displacements, auxiliaries and any occupied high time vector. A chronological weighted read now needs the public weight evaluated at τ XOR s. For multilinear equality weights this complements the point coordinates where the bit of s is set. Adjacent stages may require different weights. An independent check of updates and the cost of translating their reads remain open.

The first m=min(256,T) physical residues give the lanes. A support symbol belongs to (s, X or Y, channel, floor(τ/m)). The same symbol acts on all lanes of that row. Bind a parity bit per lane before sampling all symbols. Bind the bounded responses before the product and time challenges. Fold them at the first log₂(m) time challenges and use independent fresh weights per bit. By [F3474](../Akita/CenteredLanes.lean) this gives a public coefficient per source row times a common lane vector. Use the [late join](I0507-channel-join.md) at that point, after the low time rounds and before reducing the remaining axes. A nonzero error over the lanes survives evaluation except with probability at most log₂(m)/Q and a surviving vector fails the fresh linear test except with probability at most 1/Q for independent uniform draws in a field of size Q. Count the other combinations too. The underlying 128-bit representative argument requires a fixed source before drawing the binary matrix. These interactive statements leave the hash transform, opening and composition as separate obligations.

## Integer boundary

Use a signed source L and, for each occupied (s, role, j), a packed high vector H. Bind the bitmap in the statement. Every read refers to R=L+65536H with zero correction outside the bitmap. The direct control checks signed lows and shifted H in [1,255] using two products. The centered arm instead gives |R|<2²⁷ outside its bad event. Either permits [F3410](../Akita/EnergyGuard.lean) to recover S=ΣX² in integers from its field equation, since 0≤S≤2⁵⁶. Shifted padding must have S=0, forcing all its X to vanish.

In the original rule set d=4S+4295, h=floor(√d), a=floor((2³¹+h)/(2h)), M=Xag. Since 2|X|≤h and ah≤(2³¹+h)/2 with h≤2³⁰, |g|≤196608 suffices for |M|≤2⁴⁸. Test two labels in [0,65536) for an auxiliary A and output Y.

    U=A+32768
    V=256(M−2²⁴Y−256A)

The loose Y bound makes the second equation small enough to lift. These labels imply 0≤M+2²³−2²⁴Y<2²⁴. Conversely use A=floor((M+2²³−2²⁴Y)/256)−32768. A signed storage format alone does not enforce either interval.

The third arm uses [the nonadjacent and ceiling switch](I0513-bounded-scale.md). The 19 signed digit columns and the gain column are shared across time. Use q=65536 when 25S≤(96·65536)². Otherwise use [the ceiling denominator](I0509-reverse-scale.md). Bind a packed index per site for wide rows before any pole and enforce its public maximum. The single label plus its displacement recovers a true remainder. [F3429](../Akita/GuardedUpdate.lean) gives the correct quotient under the corresponding numerator bound. Either rule forces a zero normalized output for the shifted padding. The direct fallback for the third arm can use one dummy zero label to keep whole slots.

## Join all the claims

At two independent poles verify each product against its prebound histogram, then take the implied label read. Mix it with independently weighted row energies and the direct preliminary bound check when present. Add the centered test at the lane point when selected. The result is a sum over Boolean addresses of

    λ(s,τ)X² + P(s,j,τ)X + Q(s,j,τ)Y + Acoef(s,j,τ)A.

The direct control also has linear high reads. One subtracts the high correction to read the low limbs. The other checks the high product. Contract each into a length-T vector before folding time, retaining its time weight. Sumcheck in τ with degree three, then in j with degree two because λ has no channel dependence. Evaluate P,Q,Acoef at the terminal from separable row and channel factors. Bind each extra high value before eliminating its term. Freshly combine the resulting stage values and high reads. Scatter the public coefficients back to the corresponding packed columns and rebase by a quadratic channel sumcheck. The low, auxiliary and high commitments then share one point.

Every fallback and preliminary interval check must refer to the same committed rows and arithmetic. The independent reader verifies the relation for its input commitment. Proving that the input comes from other parts of inference is outside this experiment.

[F3476–F3480](../Akita/CenteredNorm.lean) cover the time permutation, transport through the scatter, old numerator cap and two-label lift. The [axiom check](../../bench/akita-opening-chain/results/centered-normalization/axioms.log) covers the stated conditional identities.


The [replay](../observations/O0230-lane-permutation.md) supports the 256 cap on these complete histories. The first positions can remain in the same projected check as the suffix. A public template chosen independently of the realized support matrix also eliminates any need to try multiple layouts after seeing challenges.

The [native rotation](../observations/O0232-centered-normalization.md) favors the centered branch for author time at identical outputs and favors the direct branch for reader time and bytes. The single-label arm decreases author time further at fixed old inputs. Its new arithmetic still needs independent task evidence. Reuse the exact reader when testing the first time folds.

[Contracting the first time rounds](../observations/O0233-lane-gram.md) speeds up all three writers while keeping the reader fixed. On p1001 their respective times fall to 6.589, 4.772 and 3.430 seconds. The single arm changes the numerical procedure.
