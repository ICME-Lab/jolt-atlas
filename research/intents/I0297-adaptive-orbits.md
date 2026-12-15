---
id: I0297
from: [I0001, I0010, I0013, I0018, I0038, I0053, I0057, I0112, I0114, I0230, I0231, I0234, I0265, I0266, I0273, I0296, F0005, F0047, F0375, F1576, F2075, O0113, O0115, E02415, E02416]
keywords: [signed digits, sparse exceptions, low-bit weights, top-k energy, subring orbits, Akita, short projection, balanced radix]
---

# Can a weight distribution decide where the signed representation ends?

In [the ring test](I0296-orbit-projection.md) a fresh short projection of the registered weights may still exceed a signed input digit. Splitting every weight to the lowest allowed width is expensive. An alternative can use different depths for each orbit. The relevant population is all the weights contributing to a single orbit of outputs under the sparse shifts. Start from the integer actually used for inference, after every specified gain and rounding.

## An exact representation

For a centered odd radix 2b+1, write

    u = floor((w+b)/(2b+1)),      d = w−(2b+1)u,       |d|≤b.

Repeat on u only when necessary. After a product P of any such radices write c=(P−1)/2. The remaining upper word is exactly floor((w+c)/P), including for negative weights. Its squared magnitude is at most w²/(c+1)². This is sharp at w=c+1. It gives two ways to stop.

- Prove shortness from the largest possible magnitude and number of selected terms.
- Test the remaining signed energy at registration. With all output orbits disjoint, the number failing a whole-orbit energy budget V is at most floor(Σw²/((c+1)²(V+1))). The same bound applies to a test that always accepts when total energy is at most V. A bound from this formula can exceed the number of orbits and need not predict the observed rate.

In one plane mix n blocks with 31 distinct signed shifts per block. At a particular output each shift reads a distinct coefficient within its block. For any selected subset S and any threshold t use

    Σ_{i∈S} uᵢ² ≤ |S|t + Σᵢ max(uᵢ²−t,0).

A separate t per block permits summing the largest 31 squares in each block. The cheaper t=0 uses all the energy, while t=b² suffices when every magnitude is at most b. All these tests apply before the supports and signs are drawn. A source-dependent decision is only valid on the registered integer data and on the stated alignment.

## Why the layout matters

A table multiplied by a mask d in ordinary coefficient coordinates commutes with a signed permutation precisely when d agrees at both ends of every permutation edge. In particular, shifting by one place negacyclically connects the whole orbit. Dropping some isolated coordinates and then shifting the packed list as if it were the original ring is generally invalid.

Instead, fix a placement for each retained complete orbit, an integer recomposition scale and the order of coefficients. Each digit plane can have its own list. An orbit can receive several digits. Place the same list in all n input blocks. Expand by adding the scaled orbits at the fixed destinations. This expansion is linear over the shift ring, so expansion and any further common linear read commute with the projected sum. Authenticate the placement, scaling, signed representation, physical ring positions and all omitted values as part of registration. Entries absent from a particular block in a retained orbit still cost zeros unless another valid representation is used.

## Shortness of the projected digit

Take V=4571136 and at most 2³¹ projected coefficients. Condition on the supports and fix all source digits before the independently uniform signs. A wrap only changes the sign of the corresponding coefficient. The [sign cube bound](../Akita/Signs.lean) for any such collection gives

    Pr[any absolute value ≥ 32768] ≤ 2 · 2³¹ · exp(−32768²/(2V)) ≤ 2⁻¹³⁶.

There is no independence requirement across the tested outputs. A repeated sign inside one sum requires first adding its weights and bounding the resulting energy. The bound excludes −32768 as well. For a fixed original tensor use the event also in reasoning about binding. A proof for a generally short source can be inapplicable when the intended source is large. Retain the draw on any fallback or separately account for resampling.

| Mixed blocks | Sufficient b | Example radix | Digits for signed 13 bits |
|---|---:|---:|---:|
| 1024 | 10 | 21 | 3 |
| 4096 | 5 | 11 | 4 |
| 5120 | 5 | 11 | 4 |
| 8192 | 4 | 9 | 5 |
| 16384 | 3 | 7 | 5 |

These are feasible illustrations under the envelope. The selected subring size, source class, single-digit geometry, selector generation, linear image alignment and actual outer compression still need justification. The [formal checks F2076–F2085](../Akita/AdaptiveOrbits.lean) and [axiom results](../../bench/akita-opening-chain/results/adaptive-orbits/axioms.log) cover the identities, energy and conditional tail. They do not establish an efficient way to authenticate the projected images or the security of a new PCS.
