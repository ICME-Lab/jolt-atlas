---
id: I0522
from: [I0001, I0268, I0432, I0446, I0447, I0448, I0520, I0521, F1749, F3039, F3055, F3502, F3504, F3505, O0234, E03666, E03668, E03669, E03670, E03673, E03676]
keywords: [dyadic ladder, signed division, overlapping stride, mixed radix, integer normalization, candidate count, radial error]
---

# Can deterministic divisor selection take only two score evaluations?

The [discrete radius](I0521-discrete-radius.md) permits arbitrary shared denominators. A dense search would penalize both generating the witness and producing outputs for quality tests. Use one ladder for fine relative accuracy, predictable digit cost and a short decision.

## Bands and exact intervals

Let B=65536. Start at B. For each m=2ᵏ, k=1,…,32, use

    q=m−1,     c₀=ceil((mB/2−B)/q)+1,
    d=B+qc,    c₀≤c≤B.

The previous band ends at mB/2. It can be just one unit below the first value of an untrimmed band. For example at m=8, 4B+1=B+7·28087. Trimming gives q≤d−a<2q at every immediate predecessor a and keeps the endpoint mB. For mB/2<t≤mB choose c=max(c₀,ceil((t−B)/q)). Then a<t≤d. At a band boundary choose the lower band for the exact shared endpoint. The inequalities for a band assume its correct m. Check its power, bounds and the initial and terminal endpoints as part of the reader.

One range [0,m) and one range [0,B) suffice since

    RN(x/d)=h    iff    x+floor(d/2)−dh=cu+l,  0≤u<m,  0≤l<B.

When k>16 split u into one ordinary low word plus a typed (k−16)-bit high part. The interval argument needs the integer u and exact range membership on each part. There is no implicit bound on field advice. See [F3509–F3512](../Akita/RadiusLadder.lean).

## Bracket

Write Z=‖X‖²+E. Snap the least t with t²(R²+256)≥Z to the ladder as b. At positive predecessor a, the lower inequality a²(R²+256)<Z implies L(a)>0. At the next allowed d above b the separation satisfies d≤131072(d−b). For R≥8192 this gives

    b²(R²+256)<d²R².

Thus L(d)≤0 even before paying any residual squared loss. Test b once and proceed to d only when strictly necessary. With b=B there is no lower inequality to check. With b at the maximum a failed score is a domain failure. The [replay](../observations/O0234-discrete-radius.md) checks both bracketing scales and their adjacency for its actual inputs. [F3513–F3514](../Akita/RadiusLadder.lean) prove the internal case.

## Direction accuracy

For a selected d with predecessor a, 16384(d−a)<a. Put r=√Z/d. Applying [F3515](../Akita/RadiusLadder.lean) gives |r−R|≤R/16384. The stabilizer gives ‖X/√Z‖≤1 for E≥0. The nearest residual has norm at most 16d. Apply F3516 with x=X/√Z, t=R/16384 and the returned code as h. Thus

    ‖H/R−X/√Z‖ ≤ 16/R+1/16384.

At R=32768 this is about 0.00054932. The proof takes a unit ball so the missing stabilizer coordinate need not be rounded. The estimate applies to the same X. Changes in skip history, folded gains, register precision, nonlinear maps and response quality are separate. The [axiom check](../../bench/akita-opening-chain/results/radius-ladder/axioms.log) covers the stated lemmas.
