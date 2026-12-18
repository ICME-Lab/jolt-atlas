---
id: I0773
from: [I0711, I0753, I0754, I0756, I0761, I0771, F5642, F5645, F5647, F5743, F5746, F5747, F5750, O0414, E05465, E05466, E05468]
keywords: [head ownership, three-way equality, midpoint, sparse correction, diagonal mirror, anchor default, two columns]
---

# Can two columns also share the same address domain?

The [two-type construction](I0771-two-columns.md) doubles both dictionaries. Instead give each chunk a fixed owner head p and a fixed type. A public partition can specify the counts for each combination of type, head and binary size. Price this metadata. It can reveal information and it cannot change after the first challenge. Use unreversed local time in both address dictionaries.

## Choose labels for arbitrary records

Keep one query table (B, J X) and one key table (ΔV, ΔY), where the differences subtract the first key of the head. Extend both tables by zero outside the valid domain. Let q be the query address, k the key, g and h their heads. For a current record with weight 2d use it only on g=h=p with valid addresses. For a correction record t keep it whenever the query is valid and g=p. A missing or wrong-head key then means key zero in g. Its two difference columns vanish. A within-head future key still receives the ordinary dense check.

This convention defines the same two fixed base-field matrices for every use. All genuine gaps and the labels after eliminating the anchor still need the [aligned test](../Akita/AlignedLabels.lean). It suffices for the current and correction terms of [F5743](../Akita/AnchorOrigin.lean) to use the following lists.

* A current primary reads (q,k) with diagonal multipliers 2d and 2dr.
* A correction primary reads (q,k) with multipliers zero and 2st. A second read (q,q) uses t and zero. The latter recovers the exact diagonal difference Vdiag−Vₐ without a second address word.
* The remaining correction uses the query column J X and the owner-dependent scalar t(2s−r)Yₐ(p). Include it directly in the query price and discharge its weighted value after the query draw. It has no private key.

## Match three heads

For a binary code a(g) use query weights with exponents 2a(g), key weights with exponents 1−a(h), and a known record multiplier with exponents 1−a(p). At exponent two in every coordinate the equation 2a(g)=a(h)+a(p) selects exactly g=h=p. For the diagonal read h=g, and for the owner-only correction replace h by p. Both then require g=p. Even at a zero challenge there is no division.

Generate honest records on matching heads only. A trial that compares the entire polynomial against a single central monomial relies on this honest property. Broadcasting the owner term to all heads gives the right middle coefficient but also unwanted coefficients on a valid instance. Use a fixed owner or separately bind those coefficients.

The mirror adds a key-table use per correction. The typed and mirrored designs have different diagonal weights. Carry each through the general [two-axis transfer](../Akita/AxisTransfer.lean) and charge all auxiliary contractions. The head-count schedule and the extra key reads must earn their cost relative to two independent typed address spaces.

## A sufficient comparison before padding

[HeadMidpoint](../Akita/HeadMidpoint.lean) gives the honest and sound coefficient tests, with conditional numerator 2n+2z for n binary coordinates and weight spread z. [MirrorPrice](../Akita/MirrorPrice.lean) gives the two diagonal prices and the scalar offset. These checks exclude unmatched heads from the selected coefficient. A wrong key still maps to the anchor for the correction as specified above.

For a row with h units missing, place one pivot among its h+1 correction slots. Count the pivot once and each other slot twice. Their sum is 2h+1. Group these slots by binary chunks and designate one chunk to contain the pivot. Its diagonal value is shared. Multiply it by twice the chunk length minus one, and the other chunks' values by twice their lengths. Only the repeated diagonal read collapses this way. Retain each required primary read, the owner price and the binding of the pivot to its primary.

With R rows, one common dictionary per axis saves 2R entries compared with two copies of each dictionary. The number of extra mirror reads is at most R+Σh/2, by [CorrectionChunk](../Akita/CorrectionChunk.lean). Thus mean h below two suffices to win this comparison. On the four sets of 144 final queries in O0414 the charges are 167, 168, 174 and 162 reads against 288 saved entries. The ungrouped charges are 271, 266, 291 and 271. This comparison omits padding, the owner partition and query and key opening costs. It gives no ranking of proof time.
