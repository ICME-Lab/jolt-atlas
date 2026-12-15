---
id: I0319
from: [I0266, I0312, I0317, I0318, F2254, F2255, F2260, F2268, E02512, E02514, E02516]
keywords: [Walsh transform, dyadic division, short digits, systematic code, lattice rounding, parity, Smith normal form, padding]
---

# Can short integer words survive an orthogonal transform without fractions?

Dividing an arbitrary integer Walsh transform by a power of two in an odd field can turn even very small values into large centered residues. For b=2^m entries and d=2^h, instead encode into the integer lattice L(m,h)={v ∈ ℤ^b ∣ d divides Hv componentwise}. Only the registered weights need this representation. The application projection is still checked on arbitrary potential errors over the field.

## Systematic encoding and converse

Number coordinates by subsets of an m-set. Use every index with cardinality at least h as a free slot. Give those slots arbitrary integers and set targets for other slots to zero. Round the target vector into L(m,h) with error zero on the free slots and error at most 2^(h−j−1) at a slot of cardinality j<h.

One construction works entirely by splitting in halves. A vector (x,y) belongs to L(m+1,h+1) exactly when y belongs to L(m,h) and x+y belongs to L(m,h+1). Round the upper-bit-one half y first. Round the sum of this new y and the original target for x next. Subtract the same y when recovering x, so that the two errors do not accumulate. For a single coordinate round to a nearest multiple.

An equivalent procedure uses the subset incidence matrix Z with Zᵢⱼ=1 when j⊆i. Expanding the sign over the common bits gives H=Z diag((−2)^|j|) Zᵀ. Since Z is unit triangular, round each additional coordinate in descending order of cardinality to cancel the sum of its strict supersets modulo 2^(h−j). Compare [Lemma 5 and Remark 4 on Sylvester Smith factors](https://documents.uow.edu.au/~jennie/WEBPDF/2010_06.pdf#page=9).

The half recursion also proves that even entries on the free slots imply that the entire vector is even. Two admissible vectors whose free parities agree have identical full parity vectors. Consequently even an arbitrary decoder of the parities cannot recover more independent bits than there are free slots. A systematic encoder carrying arbitrary signed digits meets the bound. The converse leaves room for restrictions on the source or a decoder using higher bits.

## One numerical case

For m=7 and h=3 the free slots number 99. The other slots consist of one correction bounded by 4, seven bounded by 2 and 21 bounded by 1. Their total squared magnitude is at most 65. For inputs bounded by c the whole block has energy at most 99c²+65. Its transform divided by eight has energy at most twice this and magnitude at most floor((99c+39)/8). The [two-population estimate](I0318-orbit-moments.md) can use these bounds directly.

The decoded model ignores the 29 auxiliary positions, but the [pre-draw readings](I0312-shared-fibers.md) must still bind them. The same division in the field acts on the readings. Equivalently multiply the entire projected check by d, testing the integer code (dI,H) with repeated rows. Since d is nonzero over the specified fields, scaling the direct rows preserves [weighted distance](I0317-walsh-distance.md). The energy multiplier of five direct and three divided shifts is 11 relative to the padded original. Unnormalized copies had multiplier 389 relative to their original. Compare the same number of decoded digits, including any last incomplete block.

[Theorems F2269–F2276](../Akita/WalshPadding.lean) and [axiom checks](../../bench/akita-opening-chain/results/walsh-padding/axioms.log) cover the rounding, systematic coordinates, parity capacity and count. This does not justify dropping the padding from the check or dividing the outer Akita commitment.
