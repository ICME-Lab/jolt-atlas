---
id: I0695
from: [I0268, I0493, I0509, I0538, I0657, I0684, I0691, I0692, I0693, I0694, F1749, F1751, F3039, F3432, F3612, F4837, F4848, F4854, F4859, F4872, F4873, E04889, E04890, E04899, E04900]
keywords: [signed half tie, exact normalization, translated interval, high digit, virtual low, public directory, integer lift]
---

# Can every rounding cell keep an ordinary low key?

Use the [centered ratio](I0693-centered-ratio.md) with X=ch+Bu+l and |2(p−cq)|≤q. Identify a large ordinary high interval needing no further comparison. On other positions try disclosing h and u to translate the low interval by a public amount. Accept all canonical witnesses, including dense signed ties. Account for the wider range of accepted low words in both modular lifts and the bound on the exact ratio.

## A translate that works at both ends

Fix a signed low interval [−V,V) of length L=2V. With a=2((p−cq)h−qBu) and d=2q the exact half-up test on X=ch+Bu+l is

    a−p ≤ d l < a+p.

Put m=ceil((a−p)/d) and z=ceil((a+p)/d). If qL≤p then z−m≥L. Choose the new start s=max(m,min(−V,z−L)). The translated interval [s,s+L) lies entirely in the cell and contains every accepted member of the original low interval. When the intersection is nonempty, |s+V|<L. Check this displacement at the reader. Any accepted l then satisfies |l|<3V, even if it falls outside the original alphabet. [F4875–F4880](../Akita/ShiftCell.lean) prove the interval statement independently of the source. The width can be a power of two even when the exact cell width is variable.

At |h|≤H and u in [−U,U) the original low test alone suffices if

    4(BU+V)+2H+1 < 2c.

This follows by applying the interior lemma to the doubled source and center. Outside the ordinary range require |u|≤K, bind h,u to public values and compute the translated start. The virtual key X−ch−Bu−s has unit coefficient on X in both routes. [F4881–F4885](../Akita/RatioKeys.lean) give both implications. No shifted word is used to justify the smaller margin. [F4886–F4887](../Akita/RatioReader.lean) use the radius 3V throughout the separate input lift and the guard for the rational equality.

## An exact arithmetic packet

For n=1024, A=2²⁶ and an independent |Xᵢ|≤2⁶², [F4888–F4891](../Akita/RatioBand.lean) give an equivalence. There is an accepted packet for h exactly when h is the canonical code at a scale in [720995226,805224406). The modulus is 2⁶⁴−59. Use K=32774, B between 11000 and 12284 and U=V=32768. The author takes B nearest to p/(2Kq) and c nearest to p/q. The reader tests the band, q, the center distance and |c−2BK|≤K. Its remaining equations are the input representation, the short moment and the cross multiplication for p/q, all modulo the given modulus.

| Word | Honest magnitude at most | Reader interval |
|---|---:|---|
| h | 8192 | [−16384,16384) |
| t | 4096 | [−8192,8192) |
| Ordinary u | 32768 | [−32768,32768) |
| Exceptional u | 32774 | [−32774,−32769] or [32768,32774] |
| l | 32767 | A translated interval of length 65536 |

The reader uses W=262656 and g=452. The worst denominator bound is 2A+W. The larger direction and moment alphabets pay for both asymmetric endpoints. In particular +8192 is a legal honest direction and needs a larger signed range than 14 bits.

## Public information and limits

One possible directory sends an 11-bit count k, either sorted 10-bit positions or a bitmap as determined by the count, and 15 bits for each disclosed h plus 4 bits for the exceptional u. Check that all positions are distinct, all codes valid and the remaining high words ordinary. This costs 11+min(10k,1024)+19k bits before padding. At k=1024 this version sends a redundant bitmap, which may be omitted when the count already implies the entire set. The [synthetic checks](../observations/O0367-shift-cell.md) include both k=0 and k=1024. In particular the strict pairs of I0694 reach the dense case.

The arithmetic equivalence assumes authenticated residues and intervals. Charge binding to public words, reading the scales and the moment, range checks, the projections and the chronological source separately. No proof of the full cryptographic protocol or runtime follows. A general protocol also needs other bands and a zero-row convention. An exact integer scale may permit dispensing with the directory entirely.
