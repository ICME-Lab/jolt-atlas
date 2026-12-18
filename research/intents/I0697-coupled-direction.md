---
id: I0697
from: [I0001, I0071, I0268, I0548, I0657, I0658, I0661, I0684, I0690, I0695, I0696, F1749, F3687, F3693, F4524, F4824, F4891, F4894, F4912, F4920, O0367, O0368, E04918, E04919, E04922, E04923, E04924, E04925, E04926, E04927]
keywords: [integer normalization, digital straight line, shared residue, joint encoding, overlapping strides, signed half tie, virtual low, Akita]
---

# Can the residual supply the direction's low bits?

The [short representative](I0696-short-representative.md) includes a factor b in the residual alphabet. Yet Y=bX−ah determines h modulo b when a and b are coprime. Represent the [integer strip](https://www.dgtal.org/doc/2.2/moduleArithDSSReco.html) by digits in two coordinates. Look for a fixed table of bits, flags and short words with public row coefficients. Can the [earlier scale band](I0695-shift-cell.md) be covered by three 16-bit addresses, including all signed endpoints and the unit coefficient on X? Price the outputs separately.

A stride s in the residual may have any displacement δ in the direction with s+aδ divisible by b. The corresponding source displacement is (s+aδ)/b. A free step (b,a) in (h,X) can then translate a decoded pair to every needed direction in the class. The [overlap rule](I0690-bounded-digits.md) controls the residual axis. The direction variation over those digits will determine the remaining address budget.

## One progression for all the strict cells

Let S=Σh², P=ΣXh, A=2²⁶, N=2P and D=A+S. The integer rule rounds DX/N to nearest with ties upward and requires these same moments. Use length 1024, a positive scale N/D in [720995226,805224406) and independently known |X|≤2⁶². Set H=8208. Choose a reduced a/b with b in [1,16417] and (2H+1)|E|<D where E=bN−aD. Pick v such that b divides 1+av. These are public functions of the two totals. For example, scan b in increasing order with a the nearest numerator. A common factor would also give an earlier passing b. [F4957–F4958](../Akita/StripOrder.lean) prove existence.

Write f=⌊(a−1)/2⌋. Cover [−f,f] with integer ordinates y and let d denote a matching displacement satisfying d≡v(y+f) modulo b. If all d lie in [L,U] and

    bK ≥ 2H+1+U−L,

one common translation z₀ covers every compatible h in [−H,H] using h=z₀+d+bk, 0≤k<K. Take the greatest z₀≤b−1−H−U congruent to −vf. [F4921–F4927](../Akita/StripStep.lean) prove the progression statement.

## Two spare codes suffice

Only even a can have extra endpoints. Copy the lowest and highest high codes, changing Y to y+e by e=−1 or +1 and allowing a new translation zₑ. At a true new endpoint the other positive strides have to be at their respective extremes, so the displacement is fixed there. Place the translated progression in the required congruence class with the following first or last term.

| E | Lower copy | Upper copy |
|---|---|---|
| Negative | First at least 1 | Last at most −1 |
| Zero | First at least −H | Disabled |
| Positive | Last at most 0 | First at least 0 |

Choose the closest such term to the specified cut. Disabled codes duplicate ordinary ones. Away from the extreme the residual is strictly inside the cell, so no sign constraint is needed there. More generally different descriptions of the same extreme need only agree on d. See [F4928–F4931](../Akita/StripEnds.lean) and [F4932–F4936](../Akita/StripFrame.lean).

## A uniform three-word layout

Let m be the least integer at least 2 with B=2ᵐ≥b. Use K=2^(18−m), Q=8190·65536, W=B+(Q−1)b and s=2f+1−W. With δ(t) the centered remainder of vt modulo b, put

    0≤r<B, 0≤j<Q, t∈{0,1}
    y = r + bj + st − f
    d = Σᵢ bitᵢ(r) δ(2ⁱ) + t δ(s)
    h = zₑ + d + bk
    X = (y+e+ah)/b.

The scale band gives 0<s≤W and b≤B, so the shifted intervals overlap and both extremes are pinned. If uᵢ=|δ(2ⁱ)|, then 2uᵢ+uᵢ₊₁≤b. Hence 3Σuᵢ≤mb+u₀−uₘ. Including the final stride gives U−L≤6b for m≤15. This leaves enough room even if b is just above a power of two. [F4937–F4941](../Akita/StripBits.lean) and [F4942–F4946](../Akita/StripGrid.lean) give the bounds.

Use three untagged 16-bit keys u,w,l. Write u=⌊r/4⌋+2^(m−2)k and w=(r mod 4)+4t+8g. For g<8190 take j=65536g+l. Codes 8190 and 8191 use high indices 0 and 8189, with the two copy switches above. [F4947–F4951](../Akita/StripAddress.lean) check both arbitrary addresses and all required copies. [F4952–F4956](../Akita/StripPair.lean) show that X₀ at l=0 is an integer. Thus the last range can read X−X₀ virtually.

## Why the first bound suffices

Use the same public intervals as [I0696](I0696-short-representative.md), namely |S−A|≤262656 and 0<P≤2⁴⁴·262656. Check both sums and X=X₀+l modulo 2⁶⁴−59. Arbitrary addresses give |h|≤2bK≤524288, so the raw energy is at most 2⁴⁸ and the first congruence lifts. Now S≤67371520<8209². The signed edges at |h|≤8208 imply |X₀+l|≤2⁴⁴. This lifts X against the wider original bound, before using the dot product. Finally |ΣXh|≤2⁴⁴·262656 and the second sum lifts. Apply the exact signed comparison only at this point.

[F4959–F4961](../Akita/StripOrder.lean) and [F4962–F4966](../Akita/StripPacket.lean) establish equivalence with the entire directory relation of I0695. The argument permits any fixed valid plan and no public list of exceptions.

## Cost left to pay

The keys have 48 bits versus 47 plus a directory for the earlier presentation. Only the two upper words need be early, assuming a suitable authenticated virtual query. Once both addresses are fixed, h and X₀ are affine combinations of at most thirteen low bits from u, three low bits and two equality flags from w, and the two addresses. Subtract these low bits to recover k and the high code by public scaling. All divisions by b can use one public inverse after the integer identity above. The two public totals still cost 20 and 63 bits before joint coding. Authentication of returns, the two moment projections, any upstream source obligation and a fast reader for public parameters remain separate costs.

[O0369](../observations/O0369-coupled-direction.md) checks the distribution of the address costs and grouped returns. The comparison cap might be reduced by the same signed total used to define the scale. This could make one of the upper words smaller. No claim of throughput, security level or inference quality follows from this arithmetic result.
