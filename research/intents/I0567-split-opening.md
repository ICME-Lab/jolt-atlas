---
id: I0567
from: [I0001, I0099, I0103, I0114, I0229, I0233, I0265, I0559, I0565, I0566, F0252, F0288, F0289, F0292, F0384, F0385, F0387, F0390, F0391, F0393, F3822, O0085, O0266, E03978, E03989, E03990, E03991, E03992]
keywords: [Akita, coefficient packing, signed digit, sparse Fold, H100, subring, two digit planes, row-first, vocabulary]
---

# Can both large root operations consume the application layout directly?

The [public readout](I0565-vocabulary-proof.md) ends in one point per signed column. Earlier [alignment](I0103-aligned.md) and the [full model trial](I0233-model-opening.md) reordered axes before registration. Here the model is already registered in natural channel order, with 1024 coefficients per ring, 512 positions, two blocks per column and two balanced radix-128 digits. The [device comparison](I0566-cuda-readout.md) still used the standard CPU operations for the whole opening. Seek a reduction with the same statement, schedule, proof bytes and reader.

## The one extra retained bit

Let b be the top row bit, i the other nine, j the retained channel axes and k the low channel bits chosen by Akita's packing. In the last stage of the five-bit shared projection compute both halves

    L(b,j,k) = Σᵢ p(i) W(b,i,j,k).

Use the last row challenge t to form mix(t,L(0,j,k),L(1,j,k)) for the ordinary channel reduction. Retain L. When that reduction gives the channel point, sum L over k using the packing weights. This gives precisely the two blocks of packing partials at j. No inverse of t or 1−t, permutation, basis change, extra opening or second field pass through W. The ordinary mixed output alone generally cannot recover both halves. Inspect the complete point, layout, source order, basis and both extension coordinates on every call. Count the extra traffic and storage in the timing.

## Same rotation for two different planes

For coefficient x set high = floor((x+64)/128) and low = x−128 high. Read both from the original i16. Fill the first 1024 words of a shared window with low + 65536 high, and the next 1024 with their negatives. A signed rotation by r uses the index (i + 2048 − r − 1024 neg) mod 2048. Include every term at its actual signed multiplicity. Bound the sum for every prefix by the total absolute challenge mass of the batch. For mass ≤511, the low digit sum has magnitude ≤32704, high ≤8176, and signed 32 bits suffice. Recover the two centered sums before adding across batches. This [pair addition](I0114-packed-response.md) uses the two digits of one coefficient in place of adjacent octal coefficients. It does not rely on the small observed escape count.

Require an independent test against the original partials and the sparse Fold at actual native challenges, including all retries. A schedule or support outside the checked bounds must use a different implementation. Count setup and cold commitment separately. Compare paired original, retained-partials and accelerated Fold on the same H100 before attributing savings. Keep the recursive prover, verification and every original trace requirement.

[F3823–F3829](../Akita/SplitOpening.lean) and the [axiom audit](../../bench/akita-opening-chain/results/split-opening/axioms.log) check the split, lost coordinate, two-plane identity, negacyclic signs and accumulation bounds. The actual dispatch, support and linkage to the native opening still need testing.

[O0269](../observations/O0269-split-opening.md) found byte-identical packets and median paired speedups of 1.75–2.06 on the H100. At 512 targets the two callbacks together cost about 8–11 ms. The rest of the opening still costs about 1.29 s. Investigate that work and the application transfers before further tuning the two short operations. A wider model or a different native schedule needs a fresh check of alignment, digit shapes, retries and the carry bound.
